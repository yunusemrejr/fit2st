//! Trains the model, scores it on the hold-out rows, writes the code and proves
//! that the code gives the same numbers as the evaluator.

use std::path::Path;

use serde::Serialize;

use crate::cli::{Dialect, ModelChoice};
use crate::data::{Dataset, Kind};
use crate::emit;
use crate::ffi::{self, Diagnostic, Model, TrainError, TrainOptions};
use crate::program::{self, real, Input, Task};
use crate::stcheck::Block;
use crate::verify::{self, Comparison};

/// Most tree nodes in a block, over all its classes. About two lines of code each.
pub const MAX_NODES: usize = 1000;
/// Longest Structured Text file the tool will write.
pub const MAX_LINES: usize = 3000;
/// Rows in the test vector file.
pub const VECTORS: usize = 50;
/// Rows quoted in the header of the code files.
const HEADER_VECTORS: usize = 10;
const REPEATS: usize = 5;
pub const TOOL: &str = "Yunus Emre Vurgun & Fable 5.2";

pub struct Settings {
    pub choice: ModelChoice,
    pub ridge: f64,
    pub name: Option<String>,
    pub dialect: Dialect,
    pub file_name: String,
    pub sha256: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct RowCounts {
    pub read: usize,
    pub used: usize,
    pub dropped: usize,
    pub train: usize,
    pub holdout: usize,
}

#[derive(Serialize, Clone, Debug)]
pub struct InputInfo {
    pub name: String,
    pub ident: String,
    pub min: f32,
    pub max: f32,
    /// Increase of the hold-out error when this input is shuffled.
    pub importance: f64,
    pub holdout_outside: usize,
}

#[derive(Serialize, Clone, Debug)]
pub struct SkippedColumn {
    pub name: String,
    pub reason: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct CandidateInfo {
    pub class: Option<String>,
    pub model: &'static str,
    pub status: &'static str,
    pub score: Option<f64>,
    pub std_error: Option<f64>,
}

#[derive(Serialize, Clone, Debug)]
pub struct ModelInfo {
    pub kind: String,
    pub requested: &'static str,
    pub nodes: usize,
    pub class_models: Vec<String>,
    pub why: String,
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Score {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rmse: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mae: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_r2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_rmse: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_median: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_p90: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_accuracy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_class: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct Equivalence {
    pub dialect: &'static str,
    #[serde(flatten)]
    pub comparison: Comparison,
    pub in_range_agrees: bool,
}

/// What the report draws; not part of the JSON.
#[derive(Clone, Debug, Default)]
pub struct Detail {
    pub actual: Vec<f64>,
    pub predicted: Vec<f64>,
    pub confusion: Vec<Vec<usize>>,
    pub st_text: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct Analysis {
    pub tool: &'static str,
    pub version: &'static str,
    pub file: String,
    pub sha256: String,
    pub task: &'static str,
    pub target: String,
    pub classes: Vec<String>,
    pub rows: RowCounts,
    pub inputs: Vec<InputInfo>,
    pub columns_not_used: Vec<SkippedColumn>,
    pub model: ModelInfo,
    pub candidates: Vec<CandidateInfo>,
    pub score: Score,
    pub beats_baseline: bool,
    pub holdout_outside_range: usize,
    pub equivalence: Equivalence,
    pub block_name: String,
    pub files: Vec<String>,
    pub notes: Vec<String>,
    pub verdict: String,
    #[serde(skip)]
    pub detail: Detail,
}

/// Everything that is written next to the input.
pub struct Exports {
    pub files: Vec<(String, String)>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

const RESERVED: [&str; 62] = [
    "IF",
    "THEN",
    "ELSE",
    "ELSIF",
    "END_IF",
    "AND",
    "OR",
    "XOR",
    "NOT",
    "MOD",
    "TRUE",
    "FALSE",
    "REAL",
    "INT",
    "BOOL",
    "VAR",
    "VAR_INPUT",
    "VAR_OUTPUT",
    "VAR_TEMP",
    "END_VAR",
    "BEGIN",
    "FUNCTION",
    "FUNCTION_BLOCK",
    "END_FUNCTION_BLOCK",
    "PROGRAM",
    "CASE",
    "OF",
    "FOR",
    "WHILE",
    "REPEAT",
    "UNTIL",
    "DO",
    "EXIT",
    "RETURN",
    "TO",
    "BY",
    "ARRAY",
    "STRUCT",
    "TYPE",
    "TIME",
    "DATE",
    "DINT",
    "LINT",
    "SINT",
    "UINT",
    "UDINT",
    "LREAL",
    "BYTE",
    "WORD",
    "DWORD",
    "STRING",
    "EXP",
    "LN",
    "LOG",
    "SIN",
    "COS",
    "TAN",
    "SQRT",
    "ABS",
    "MIN",
    "MAX",
    "VERSION",
];
const OWN_NAMES: [&str; 5] = ["LEAF", "BEST", "CLASS", "SCORE", "INRANGE"];

/// A name every IEC 61131-3 compiler accepts: ASCII letters, digits and single
/// underscores, starting with a letter, at most 32 characters.
pub fn identifier(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        let c = if c.is_ascii_alphanumeric() { c } else { '_' };
        if c == '_' && (out.is_empty() || out.ends_with('_')) {
            continue;
        }
        out.push(c);
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        out = "In".to_string();
    }
    if !out.starts_with(|c: char| c.is_ascii_alphabetic()) {
        out = format!("In_{out}");
    }
    out.truncate(32);
    while out.ends_with('_') {
        out.pop();
    }
    out
}

fn taken(name: &str, used: &[String]) -> bool {
    let upper = name.to_uppercase();
    RESERVED.contains(&upper.as_str())
        || OWN_NAMES.contains(&upper.as_str())
        || matches!(upper.as_str(), "H" | "E")
        || (upper.len() == 2 && upper.starts_with('S') && upper.as_bytes()[1].is_ascii_digit())
        || used.iter().any(|u| u.eq_ignore_ascii_case(name))
}

fn unique_identifiers(names: &[String], reserved: &[String]) -> Vec<String> {
    let mut used: Vec<String> = reserved.to_vec();
    let mut out = Vec::new();
    for n in names {
        let base = identifier(n);
        let mut candidate = base.clone();
        let mut k = 1;
        while taken(&candidate, &used) {
            k += 1;
            candidate = if k == 2 && RESERVED.contains(&base.to_uppercase().as_str()) {
                format!("{base}_In")
            } else {
                format!("{base}_{k}")
            };
        }
        used.push(candidate.clone());
        out.push(candidate);
    }
    out
}

/// Validates a block name given with `--name`.
pub fn check_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 40
        && name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !name.contains("__")
        && !name.ends_with('_')
        && !RESERVED.contains(&name.to_uppercase().as_str());
    if ok {
        Ok(())
    } else {
        Err(format!(
            "\"{name}\" cannot be a block name; expected letters, digits and single underscores, starting with a letter, at most 40 characters"
        ))
    }
}

fn describe(diagnostics: &[Diagnostic], names: &[String]) -> Vec<String> {
    let n = |i: usize| names.get(i).map_or("?", String::as_str);
    diagnostics
        .iter()
        .map(|d| match d {
            Diagnostic::Constant { column } => {
                format!("The input \"{}\" never changes in the training rows, so it carries no information.", n(*column))
            }
            Diagnostic::Duplicate { column, of, .. } => format!(
                "The inputs \"{}\" and \"{}\" are copies of each other (one is the other times a number plus a number); the model cannot tell them apart.",
                n(*of),
                n(*column)
            ),
            Diagnostic::Dependent { column, mostly, r2 } => format!(
                "The input \"{}\" can be computed from the other inputs (mostly from \"{}\", R2 {:.6}); the model cannot separate their effects.",
                n(*column),
                n(*mostly),
                r2
            ),
            Diagnostic::TooFewRows { rows } => {
                format!("There are {rows} training rows for {} inputs; a straight-line model has no unique answer.", names.len())
            }
        })
        .collect()
}

/// One row through the evaluator: the value (regression output, or the score
/// of the winning class), the class index and the range flag.
#[derive(Clone, Copy, Debug)]
struct Row {
    value: f32,
    class: usize,
    in_range: bool,
}

fn run_row(models: &[Model], x: &[f32]) -> Result<Row, String> {
    if models.len() == 1 {
        let (value, in_range) = ffi::evaluate(&models[0], x)?;
        return Ok(Row {
            value,
            class: usize::from(value >= 0.0),
            in_range,
        });
    }
    let (mut best, mut class, mut in_range) = (f32::MIN, 0usize, true);
    for (c, m) in models.iter().enumerate() {
        let (score, r) = ffi::evaluate(m, x)?;
        in_range &= r;
        if c == 0 || score > best {
            best = score;
            class = c;
        }
    }
    Ok(Row {
        value: best,
        class,
        in_range,
    })
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| *v as f32).collect()
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn status_name(status: i32) -> &'static str {
    match status {
        ffi::CAND_SCORED => "scored",
        ffi::CAND_SINGULAR => "unavailable, inputs are not independent",
        ffi::CAND_FAILED => "unavailable, a number left the REAL range",
        ffi::CAND_NOT_RUN => "not run",
        ffi::CAND_TOO_LARGE => "too large for the size limit",
        _ => "unknown",
    }
}

fn choice_code(choice: ModelChoice) -> i32 {
    match choice {
        ModelChoice::Auto => 0,
        ModelChoice::Linear => ffi::LINEAR,
        ModelChoice::Tree => ffi::TREE,
        ModelChoice::Boost => ffi::BOOST,
        ModelChoice::Mlp => ffi::MLP,
    }
}

fn choice_name(choice: ModelChoice) -> &'static str {
    match choice {
        ModelChoice::Auto => "auto",
        ModelChoice::Linear => "linear",
        ModelChoice::Tree => "tree",
        ModelChoice::Boost => "boost",
        ModelChoice::Mlp => "mlp",
    }
}

/// A model type in plain words, for what people read.
pub fn kind_words(kind: &str) -> &str {
    match kind {
        "linear" => "linear model",
        "tree" => "decision tree",
        "boost" => "boosted trees",
        "mlp" => "small neural network",
        other => other,
    }
}

/// Why the automatic choice settled on this model, from its own scores.
fn why(candidates: &[CandidateInfo], chosen: &str) -> String {
    let scored: Vec<&CandidateInfo> = candidates.iter().filter(|c| c.score.is_some()).collect();
    let Some(best) = scored.iter().max_by(|a, b| {
        a.score
            .partial_cmp(&b.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) else {
        return "No model type could be scored.".to_string();
    };
    if best.model == chosen {
        format!(
            "The {} had the best validation score ({:.3}).",
            kind_words(chosen),
            best.score.unwrap_or(0.0)
        )
    } else {
        format!(
            "The {} scored best ({:.3}), but the {} is simpler and within one standard error of it.",
            kind_words(best.model),
            best.score.unwrap_or(0.0),
            kind_words(chosen)
        )
    }
}

fn header_text(
    s: &Settings,
    a: &Analysis,
    vectors: &[(Vec<f32>, Row)],
    classes: &[String],
) -> String {
    let mut h = String::new();
    h.push_str(&format!(
        "{}  (written by fit2st {}, {TOOL})\n",
        a.block_name,
        env!("CARGO_PKG_VERSION")
    ));
    if classes.is_empty() {
        h.push_str(&format!(
            "Estimates \"{}\" from {} inputs.\n",
            a.target,
            a.inputs.len()
        ));
    } else {
        h.push_str(&format!(
            "Chooses the class of \"{}\" from {} inputs. Class numbers: ",
            a.target,
            a.inputs.len()
        ));
        h.push_str(
            &classes
                .iter()
                .enumerate()
                .map(|(i, c)| format!("{i} = {c}"))
                .collect::<Vec<_>>()
                .join(", "),
        );
        h.push('\n');
    }
    h.push_str(&format!(
        "Model: {}. Trained on {} rows of {} (SHA-256 {}).\n",
        a.model.kind, a.rows.train, s.file_name, s.sha256
    ));
    match (a.score.r2, a.score.accuracy) {
        (Some(r2), _) => h.push_str(&format!(
            "Hold-out ({} later rows): R2 {r2:.3}, RMSE {:.4}; guessing the average gives RMSE {:.4}.\n",
            a.rows.holdout,
            a.score.rmse.unwrap_or(f64::NAN),
            a.score.baseline_rmse.unwrap_or(f64::NAN)
        )),
        (_, Some(acc)) => h.push_str(&format!(
            "Hold-out ({} later rows): {:.1} percent correct; always guessing the most common class gives {:.1} percent.\n",
            a.rows.holdout,
            acc * 100.0,
            a.score.baseline_accuracy.unwrap_or(f64::NAN) * 100.0
        )),
        _ => {}
    }
    h.push_str("Inputs (trained range):\n");
    for i in &a.inputs {
        h.push_str(&format!(
            "  {}  {} to {}\n",
            i.ident,
            real(i.min),
            real(i.max)
        ));
    }
    h.push_str(
        "InRange is FALSE when any input is outside its trained range. The code does not clamp:\n",
    );
    h.push_str("the output is still computed, but do not trust it while InRange is FALSE.\n");
    h.push_str(
        "Review and test this code before it controls anything. Not for safety functions.\n",
    );
    h.push_str("Test vectors (inputs, then expected output in single precision):\n");
    for (k, (x, row)) in vectors.iter().take(HEADER_VECTORS).enumerate() {
        let inputs: Vec<String> = x.iter().map(|v| real(*v)).collect();
        let out = if classes.is_empty() {
            real(row.value)
        } else {
            format!("Class {} Score {}", row.class, real(row.value))
        };
        h.push_str(&format!(
            "  {:>2}: {} -> {}\n",
            k + 1,
            inputs.join(", "),
            out
        ));
    }
    h.push_str(&format!(
        "All {VECTORS} vectors are in {}.testvectors.csv.\n",
        a.block_name
    ));
    h
}

fn vectors_csv(a: &Analysis, vectors: &[(Vec<f32>, Row)], classes: bool, out_name: &str) -> String {
    let mut text: Vec<String> = a.inputs.iter().map(|i| i.ident.clone()).collect();
    if classes {
        text.extend(["Class".to_string(), "Score".to_string()]);
    } else {
        text.push(out_name.to_string());
    }
    text.push("InRange".to_string());
    let mut out = text.join(",");
    out.push('\n');
    for (x, row) in vectors {
        let mut cells: Vec<String> = x.iter().map(|v| format!("{v}")).collect();
        if classes {
            cells.push(row.class.to_string());
        }
        cells.push(format!("{}", row.value));
        cells.push(u8::from(row.in_range).to_string());
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

fn model_json(a: &Analysis, models: &[Model]) -> String {
    let list: Vec<serde_json::Value> = models
        .iter()
        .map(|m| {
            serde_json::json!({
                "kind": m.kind_name(),
                "weights": m.weights,
                "bias": m.bias,
                "shrinkage": m.shrinkage,
                "roots": m.roots,
                "nodes": m.nodes.iter().map(|n| serde_json::json!({
                    "feature": n.feature, "left": n.left, "right": n.right,
                    "threshold": n.threshold, "value": n.value})).collect::<Vec<_>>(),
            })
        })
        .collect();
    let value = serde_json::json!({
        "tool": "fit2st",
        "version": env!("CARGO_PKG_VERSION"),
        "credit": TOOL,
        "block": a.block_name,
        "task": a.task,
        "target": a.target,
        "classes": a.classes,
        "source_sha256": a.sha256,
        "inputs": a.inputs.iter().map(|i| serde_json::json!({
            "name": i.name, "identifier": i.ident, "min": i.min, "max": i.max})).collect::<Vec<_>>(),
        "score": a.score,
        "models": list,
    });
    serde_json::to_string_pretty(&value).unwrap_or_default() + "\n"
}

/// Trains, scores, writes the code and checks it. Returns the analysis and the
/// files to write.
pub fn analyze(ds: &Dataset, s: &Settings) -> Result<(Analysis, Exports), String> {
    let p = ds.input_names.len();
    let n = ds.rows_used;
    let n_train = n * 8 / 10;
    let holdout = n - n_train;
    let (x_train, y_train) = (&ds.x[..n_train * p], &ds.y[..n_train]);
    let options = TrainOptions {
        classification: matches!(ds.kind, Kind::Classification(_)),
        model: choice_code(s.choice),
        ridge: s.ridge,
        seed: 1,
        max_nodes: MAX_NODES,
    };
    let fail = |e: TrainError| {
        match e {
        TrainError::Singular(d) => format!(
            "the linear model has no unique answer. {} Use a ridge above 0 (the default is 1) or leave those inputs out with --drop.",
            describe(&d, &ds.input_names).join(" ")
        ),
        TrainError::Failed(text) => format!("training failed: {text}"),
    }
    };
    let mut candidates = Vec::new();
    let mut notes = ds.notes.clone();
    let (models, diagnostics, class_names): (Vec<Model>, Vec<Diagnostic>, Vec<String>) =
        match &ds.kind {
            Kind::Regression => {
                let t = ffi::train(x_train, y_train, n_train, p, &options).map_err(fail)?;
                if let Some(c) = t.candidates {
                    for (k, c) in c.iter().enumerate() {
                        candidates.push(CandidateInfo {
                            class: None,
                            model: ffi::kind_name(k as i32 + 1),
                            status: status_name(c.status),
                            score: c.scored().then_some(c.mean),
                            std_error: c.scored().then_some(c.se),
                        });
                    }
                }
                (vec![t.model], t.conditioning, Vec::new())
            }
            Kind::Classification(labels) if labels.len() == 2 => {
                let t = ffi::train(x_train, y_train, n_train, p, &options).map_err(fail)?;
                if let Some(c) = t.candidates {
                    for (k, c) in c.iter().enumerate() {
                        candidates.push(CandidateInfo {
                            class: None,
                            model: ffi::kind_name(k as i32 + 1),
                            status: status_name(c.status),
                            score: c.scored().then_some(c.mean),
                            std_error: c.scored().then_some(c.se),
                        });
                    }
                }
                (vec![t.model], t.conditioning, labels.clone())
            }
            Kind::Classification(labels) => {
                let t = ffi::train_classes(x_train, y_train, n_train, p, labels.len(), &options)
                    .map_err(fail)?;
                if let Some(all) = t.candidates {
                    for (class, c4) in all.iter().enumerate() {
                        for (k, c) in c4.iter().enumerate() {
                            candidates.push(CandidateInfo {
                                class: Some(labels[class].clone()),
                                model: ffi::kind_name(k as i32 + 1),
                                status: status_name(c.status),
                                score: c.scored().then_some(c.mean),
                                std_error: c.scored().then_some(c.se),
                            });
                        }
                    }
                }
                (t.models, t.conditioning, labels.clone())
            }
        };
    notes.extend(describe(&diagnostics, &ds.input_names));
    for c in candidates
        .iter()
        .filter(|c| !c.status.starts_with("scored"))
    {
        let which = c
            .class
            .as_ref()
            .map_or(String::new(), |l| format!(" for class \"{l}\""));
        notes.push(format!(
            "The {} model{which} was not available: {}.",
            c.model, c.status
        ));
    }

    // Hold-out rows through the evaluator, the code that runs on the device.
    let hold_x = to_f32(&ds.x[n_train * p..]);
    let mut rows = Vec::with_capacity(holdout);
    for r in 0..holdout {
        rows.push(run_row(&models, &hold_x[r * p..(r + 1) * p])?);
    }
    let actual = &ds.y[n_train..];
    let mut score = Score::default();
    let mut detail = Detail::default();
    let classification = !class_names.is_empty();
    let metric = |rows: &[Row]| -> f64 {
        if classification {
            rows.iter()
                .zip(actual)
                .filter(|(r, a)| r.class as f64 != **a)
                .count() as f64
                / holdout as f64
        } else {
            (rows
                .iter()
                .zip(actual)
                .map(|(r, a)| (f64::from(r.value) - a).powi(2))
                .sum::<f64>()
                / holdout as f64)
                .sqrt()
        }
    };
    let base_error = metric(&rows);
    let beats;
    if classification {
        let mut counts = vec![0usize; class_names.len()];
        for v in y_train {
            counts[*v as usize] += 1;
        }
        let majority = counts
            .iter()
            .enumerate()
            .max_by_key(|(i, c)| (**c, std::cmp::Reverse(*i)))
            .map_or(0, |(i, _)| i);
        let accuracy = 1.0 - base_error;
        let base_acc =
            actual.iter().filter(|a| **a == majority as f64).count() as f64 / holdout as f64;
        let mut confusion = vec![vec![0usize; class_names.len()]; class_names.len()];
        for (r, a) in rows.iter().zip(actual) {
            confusion[*a as usize][r.class] += 1;
        }
        beats = accuracy > base_acc;
        score.accuracy = Some(accuracy);
        score.baseline_accuracy = Some(base_acc);
        score.baseline_class = Some(class_names[majority].clone());
        detail.confusion = confusion;
        detail.actual = actual.to_vec();
        detail.predicted = rows.iter().map(|r| r.class as f64).collect();
    } else {
        let mean = y_train.iter().sum::<f64>() / n_train as f64;
        let hold_mean = actual.iter().sum::<f64>() / holdout as f64;
        let sst: f64 = actual.iter().map(|a| (a - hold_mean).powi(2)).sum();
        let sse: f64 = rows
            .iter()
            .zip(actual)
            .map(|(r, a)| (f64::from(r.value) - a).powi(2))
            .sum();
        let sse_base: f64 = actual.iter().map(|a| (a - mean).powi(2)).sum();
        let mut errors: Vec<f64> = rows
            .iter()
            .zip(actual)
            .map(|(r, a)| (f64::from(r.value) - a).abs())
            .collect();
        errors.sort_by(f64::total_cmp);
        score.r2 = Some(if sst > 0.0 { 1.0 - sse / sst } else { f64::NAN });
        score.rmse = Some(base_error);
        score.mae = Some(errors.iter().sum::<f64>() / holdout as f64);
        score.baseline_r2 = Some(if sst > 0.0 {
            1.0 - sse_base / sst
        } else {
            f64::NAN
        });
        score.baseline_rmse = Some((sse_base / holdout as f64).sqrt());
        score.error_median = Some(quantile(&errors, 0.5));
        score.error_p90 = Some(quantile(&errors, 0.9));
        score.error_max = errors.last().copied();
        beats = base_error < score.baseline_rmse.unwrap_or(f64::MAX);
        detail.actual = actual.to_vec();
        detail.predicted = rows.iter().map(|r| f64::from(r.value)).collect();
    }

    // Permutation importance on the hold-out rows, seeded.
    let mut inputs: Vec<InputInfo> = Vec::new();
    let idents = unique_identifiers(&ds.input_names, &[identifier(&ds.target_name)]);
    for j in 0..p {
        let mut rng = Rng(1000 + j as u64);
        let mut total = 0.0;
        for _ in 0..REPEATS {
            let mut order: Vec<usize> = (0..holdout).collect();
            for i in (1..holdout).rev() {
                order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            let mut shuffled = Vec::with_capacity(holdout);
            for r in 0..holdout {
                let mut x = hold_x[r * p..(r + 1) * p].to_vec();
                x[j] = hold_x[order[r] * p + j];
                shuffled.push(run_row(&models, &x)?);
            }
            total += metric(&shuffled) - base_error;
        }
        let outside = (0..holdout).filter(|r| {
            let v = hold_x[r * p + j];
            v < models[0].minimum[j] || v > models[0].maximum[j]
        });
        inputs.push(InputInfo {
            name: ds.input_names[j].clone(),
            ident: idents[j].clone(),
            min: models[0].minimum[j],
            max: models[0].maximum[j],
            importance: total / REPEATS as f64,
            holdout_outside: outside.count(),
        });
    }
    let outside_rows = rows.iter().filter(|r| !r.in_range).count();

    // The code.
    let block_name = match &s.name {
        Some(name) => {
            check_name(name)?;
            name.clone()
        }
        None => {
            let base = identifier(&ds.target_name);
            let mut name = format!("Estimate_{base}");
            name.truncate(40);
            while name.ends_with('_') {
                name.pop();
            }
            name
        }
    };
    let out_name = if classification {
        "Score".to_string()
    } else {
        identifier(&ds.target_name)
    };
    let out_name = if taken(&out_name, &[]) && !classification {
        format!("{out_name}_Out")
    } else {
        out_name
    };
    let task = if classification {
        Task::Classes(class_names.clone())
    } else {
        Task::Regression
    };
    let program_inputs: Vec<Input> = inputs
        .iter()
        .map(|i| Input {
            ident: i.ident.clone(),
            min: i.min,
            max: i.max,
        })
        .collect();
    let program = program::build(&block_name, &out_name, program_inputs, task, &models)?;

    // Test vectors: evenly spaced rows of the hold-out (or of all rows when it is short).
    let all_x = to_f32(&ds.x);
    let (pool_from, pool_len) = if holdout >= VECTORS {
        (n_train, holdout)
    } else {
        (0, n)
    };
    let mut vectors: Vec<(Vec<f32>, Row)> = Vec::with_capacity(VECTORS);
    for k in 0..VECTORS {
        let r = pool_from + k * pool_len / VECTORS;
        let x = all_x[r * p..(r + 1) * p].to_vec();
        let row = run_row(&models, &x)?;
        vectors.push((x, row));
    }

    let kind = if models.len() == 1 {
        models[0].kind_name().to_string()
    } else {
        let mut k: Vec<&str> = models.iter().map(Model::kind_name).collect();
        k.dedup();
        if k.len() == 1 {
            k[0].to_string()
        } else {
            "mixed".to_string()
        }
    };
    let kind_text = kind_words(&kind);
    let nodes: usize = models.iter().map(|m| m.nodes.len()).sum();
    let reason = if s.choice == ModelChoice::Auto {
        if classification && models.len() > 2 {
            "Chosen separately for each class by blocked four-fold validation; the simplest model within one standard error of the best was kept.".to_string()
        } else {
            why(&candidates, &kind)
        }
    } else {
        format!("You asked for the {} model.", choice_name(s.choice))
    };
    let verdict = if classification {
        let acc = score.accuracy.unwrap_or(0.0) * 100.0;
        let base = score.baseline_accuracy.unwrap_or(0.0) * 100.0;
        let label = score.baseline_class.clone().unwrap_or_default();
        if beats {
            format!(
                "The model ({kind_text}) picks the right \"{}\" class for {acc:.1} percent of the {holdout} hold-out rows, against {base:.1} percent for always answering \"{label}\".",
                ds.target_name
            )
        } else {
            format!(
                "The model ({kind_text}) gets {acc:.1} percent of the {holdout} hold-out rows right, no better than the {base:.1} percent of always answering \"{label}\"; do not use it."
            )
        }
    } else {
        let r2 = score.r2.unwrap_or(f64::NAN);
        let rmse = score.rmse.unwrap_or(f64::NAN);
        let base = score.baseline_rmse.unwrap_or(f64::NAN);
        if beats {
            format!(
                "The model ({kind_text}) estimates \"{}\" on the {holdout} hold-out rows with R2 {r2:.2}: a typical error of {rmse:.3}, against {base:.3} for always guessing the training average.",
                ds.target_name
            )
        } else {
            format!(
                "The model ({kind_text}) is no better than always guessing the training average on the {holdout} hold-out rows (error {rmse:.3} against {base:.3}); do not use it."
            )
        }
    };
    let ranked = {
        let mut r = inputs.clone();
        r.sort_by(|a, b| b.importance.total_cmp(&a.importance));
        r
    };
    let mut analysis = Analysis {
        tool: "fit2st",
        version: env!("CARGO_PKG_VERSION"),
        file: s.file_name.clone(),
        sha256: s.sha256.clone(),
        task: if classification {
            "classification"
        } else {
            "regression"
        },
        target: ds.target_name.clone(),
        classes: class_names.clone(),
        rows: RowCounts {
            read: ds.rows_read,
            used: n,
            dropped: ds.rows_read - n,
            train: n_train,
            holdout,
        },
        inputs: ranked,
        columns_not_used: ds
            .skipped
            .iter()
            .map(|(name, reason)| SkippedColumn {
                name: name.clone(),
                reason: reason.clone(),
            })
            .collect(),
        model: ModelInfo {
            kind: kind.clone(),
            requested: choice_name(s.choice),
            nodes,
            class_models: if models.len() > 1 {
                models.iter().map(|m| m.kind_name().to_string()).collect()
            } else {
                Vec::new()
            },
            why: reason,
        },
        candidates,
        score,
        beats_baseline: beats,
        holdout_outside_range: outside_rows,
        equivalence: Equivalence {
            dialect: "",
            comparison: Comparison {
                rows: 0,
                max_abs_difference: 0.0,
                max_relative_difference: 0.0,
                tolerance: verify::TOLERANCE,
                passed: false,
            },
            in_range_agrees: false,
        },
        block_name: block_name.clone(),
        files: Vec::new(),
        notes,
        verdict,
        detail,
    };
    let header = header_text(s, &analysis, &vectors, &class_names);
    let st = emit::structured_text(&program, s.dialect, &header);
    if st.lines().count() > MAX_LINES {
        return Err(format!(
            "the Structured Text would have {} lines, more than the limit of {MAX_LINES}; use --model linear or --model tree, or fewer inputs",
            st.lines().count()
        ));
    }
    let (c_h, c_c) = emit::c_files(&program, &header);

    // The proof: the written text, read back and run on every hold-out row.
    let block = Block::parse(&st)
        .map_err(|e| format!("the written Structured Text could not be read back: {e}"))?;
    let mut expected: Vec<(Vec<f32>, Vec<f64>)> = Vec::with_capacity(holdout);
    for (r, row) in rows.iter().enumerate() {
        let x = hold_x[r * p..(r + 1) * p].to_vec();
        let mut y = Vec::new();
        if classification {
            y.push(row.class as f64);
        }
        y.push(f64::from(row.value));
        y.push(f64::from(u8::from(row.in_range)));
        expected.push((x, y));
    }
    let comparison = verify::compare(&block, &expected)?;
    analysis.equivalence = Equivalence {
        dialect: if s.dialect == Dialect::Scl {
            "scl"
        } else {
            "iec"
        },
        in_range_agrees: comparison.passed,
        comparison,
    };
    if !analysis.equivalence.comparison.passed {
        return Err(format!(
            "the written Structured Text does not reproduce the evaluator (largest relative difference {:.2e}, limit {:.0e}); nothing was written",
            analysis.equivalence.comparison.max_relative_difference,
            verify::TOLERANCE
        ));
    }

    let csv = vectors_csv(&analysis, &vectors, classification, &out_name);
    let json = model_json(&analysis, &models);
    analysis.files = [".st", ".c", ".h", ".model.json", ".testvectors.csv"]
        .iter()
        .map(|e| format!("{block_name}{e}"))
        .collect();
    analysis.detail.st_text = st.clone();
    let files = vec![
        (format!("{block_name}.st"), st),
        (format!("{block_name}.c"), c_c),
        (format!("{block_name}.h"), c_h),
        (format!("{block_name}.model.json"), json),
        (format!("{block_name}.testvectors.csv"), csv),
    ];
    Ok((analysis, Exports { files }))
}

/// Writes the exported files into `dir`.
pub fn write_exports(dir: &Path, exports: &Exports) -> Result<(), String> {
    for (name, text) in &exports.files {
        let path = dir.join(name);
        std::fs::write(&path, text)
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifiers_are_plain_and_safe() {
        assert_eq!(identifier("inlet temp [C]"), "inlet_temp_C");
        assert_eq!(identifier("3rd stage"), "In_3rd_stage");
        assert_eq!(identifier("%%%"), "In");
        assert_eq!(identifier("Größe"), "Gr_e");
        let names: Vec<String> = ["a b", "a_b", "IF", "Score", "x"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let u = unique_identifiers(&names, &[]);
        assert_eq!(u.len(), 5);
        for (i, a) in u.iter().enumerate() {
            assert!(!taken(a, &u[..i]), "{a} clashes");
        }
    }

    #[test]
    fn block_names_are_checked() {
        assert!(check_name("Dryer_Moisture").is_ok());
        assert!(check_name("1abc").is_err());
        assert!(check_name("a__b").is_err());
        assert!(check_name("END_VAR").is_err());
        assert!(check_name("").is_err());
    }
}
