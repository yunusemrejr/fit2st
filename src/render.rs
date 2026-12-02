//! The HTML report, built entirely with `plantbench::report`.
//!
//! The verdict comes first, then the evidence for it (predicted against
//! measured, or the confusion table), which inputs matter, anything the data
//! got wrong, then the error spread, the trained ranges, the models compared,
//! the code itself, the method and the glossary.

use std::path::Path;

use plantbench::report::{
    Bar, BarChart, Block, Cell, Chart, Finding, Histogram, Report, ScatterChart, ScatterGroup,
    Section, Severity, Table,
};
use plantbench::table::format_timestamp;

use crate::analyze::{kind_words, Analysis, MAX_LINES, MAX_NODES, VECTORS};

/// Points drawn in the scatter chart.
const MAX_POINTS: usize = 600;
/// Lines of the block quoted in the report; the whole text is in the exported file.
const CODE_LINES: usize = 40;

pub struct InputInfo {
    pub file_name: String,
    pub sha256_12: String,
}

fn generated_stamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(f64::NAN, |d| d.as_secs_f64());
    // To the minute: the seconds add nothing to a report people read.
    format_timestamp(now).chars().take(16).collect()
}

fn rows_text(a: &Analysis) -> String {
    let r = &a.rows;
    if r.dropped == 0 {
        format!("{} ({} train, {} hold-out)", r.used, r.train, r.holdout)
    } else {
        format!(
            "{} of {} ({} train, {} hold-out)",
            r.used, r.read, r.train, r.holdout
        )
    }
}

fn pct(v: f64) -> String {
    format!("{:.1} percent", v * 100.0)
}

/// `v` with `digits` significant digits, so 0.21190 and 1355.5 both read well.
fn sig(v: f64, digits: i32) -> String {
    if !v.is_finite() {
        return "n/a".to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    if v.abs() < 1e-3 {
        return format!("{v:.*e}", (digits - 1) as usize);
    }
    let magnitude = v.abs().log10().floor() as i32;
    let decimals = (digits - 1 - magnitude).clamp(0, 6) as usize;
    format!("{v:.decimals$}")
}

/// The sentence at the top: what was learned and whether the code can be trusted.
fn verdict(a: &Analysis) -> String {
    let kind = kind_words(&a.model.kind);
    let c = &a.equivalence.comparison;
    let holdout = a.rows.holdout;
    let proof = format!(
        "The written Structured Text reproduces the model to within {} of its value (limit {}), so these numbers hold for the code; it still has to be reviewed and tested before a machine uses it.",
        sig(c.max_relative_difference, 2),
        sig(c.tolerance, 1)
    );
    let s = &a.score;
    let lead = if a.classes.is_empty() {
        let rmse = sig(s.rmse.unwrap_or(f64::NAN), 3);
        let base = sig(s.baseline_rmse.unwrap_or(f64::NAN), 3);
        if a.beats_baseline {
            format!(
                "On {holdout} rows it never saw, the {kind} estimates {} with a typical error of {rmse} (in the unit of that column), against {base} for always guessing the average.",
                a.target
            )
        } else {
            format!("On {holdout} rows it never saw, the {kind} is no better than always guessing the average (error {rmse} against {base}). Do not use this code.")
        }
    } else {
        let acc = s.accuracy.unwrap_or(0.0) * 100.0;
        let base = s.baseline_accuracy.unwrap_or(0.0) * 100.0;
        let label = s.baseline_class.clone().unwrap_or_default();
        if a.beats_baseline {
            format!("On {holdout} rows it never saw, the {kind} names the right class of {} for {acc:.1} percent of them, against {base:.1} percent for always answering \"{label}\".", a.target)
        } else {
            format!("On {holdout} rows it never saw, the {kind} is right for {acc:.1} percent, no better than the {base:.1} percent of always answering \"{label}\". Do not use this code.")
        }
    };
    format!("{lead} {proof}")
}

/// Every k-th point, at most `MAX_POINTS`, always in the original order.
fn thin<T: Copy>(values: &[T]) -> Vec<T> {
    let step = values.len().div_ceil(MAX_POINTS).max(1);
    values.iter().step_by(step).copied().collect()
}

fn error_histogram(a: &Analysis) -> Option<Histogram> {
    let errors: Vec<f64> = a
        .detail
        .predicted
        .iter()
        .zip(&a.detail.actual)
        .map(|(p, t)| p - t)
        .collect();
    let (lo, hi) = errors
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), e| (l.min(*e), h.max(*e)));
    if errors.is_empty() || hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let bins = 24usize;
    let width = (hi - lo) / bins as f64;
    let edges: Vec<f64> = (0..=bins).map(|k| lo + width * k as f64).collect();
    let mut counts = vec![0.0; bins];
    for e in &errors {
        let k = (((e - lo) / width) as usize).min(bins - 1);
        counts[k] += 1.0;
    }
    Some(Histogram {
        title: "Prediction minus measurement on the hold-out rows".to_string(),
        x_label: format!("error in the units of {}", a.target),
        edges,
        counts,
        marks: vec![(0.0, "no error".to_string())],
    })
}

fn confusion_table(a: &Analysis) -> Table {
    let mut headers = vec!["Measured class".to_string()];
    headers.extend(a.classes.iter().map(|c| format!("Predicted {c}")));
    let rows = a
        .detail
        .confusion
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut cells = vec![Cell::Text(a.classes[i].clone())];
            cells.extend(row.iter().map(|n| Cell::Num(*n as f64, 0)));
            cells
        })
        .collect();
    Table { headers, rows }
}

fn evidence_finding(a: &Analysis) -> Finding {
    let severity = if a.beats_baseline {
        Severity::Normal
    } else {
        Severity::Warning
    };
    let holdout = a.rows.holdout;
    let outside = if a.holdout_outside_range == 0 {
        "No hold-out row had an input outside the trained ranges.".to_string()
    } else {
        format!(
            "{} of the {holdout} hold-out rows had an input outside the trained ranges; the block sets InRange to FALSE for such a row and still computes a number.",
            a.holdout_outside_range
        )
    };
    let mut f = Finding {
        severity,
        ..Finding::default()
    };
    if a.classes.is_empty() {
        let s = &a.score;
        let (rmse, base) = (
            s.rmse.unwrap_or(f64::NAN),
            s.baseline_rmse.unwrap_or(f64::NAN),
        );
        f.title = if a.beats_baseline {
            format!(
                "The error is {:.0} percent smaller than that of guessing the average",
                (1.0 - rmse / base) * 100.0
            )
        } else {
            "No better than guessing the average".to_string()
        };
        f.facts = vec![
            ("Hold-out rows".into(), holdout.to_string()),
            (
                "R2 (1 is perfect, 0 is the average)".into(),
                format!("{:.2}", s.r2.unwrap_or(f64::NAN)),
            ),
            ("Typical error (RMSE)".into(), sig(rmse, 3)),
            ("Error of guessing the average".into(), sig(base, 3)),
            (
                "Median absolute error".into(),
                sig(s.error_median.unwrap_or(f64::NAN), 3),
            ),
            (
                "Nine in ten rows within".into(),
                sig(s.error_p90.unwrap_or(f64::NAN), 3),
            ),
            ("Worst row".into(), sig(s.error_max.unwrap_or(f64::NAN), 3)),
        ];
        f.meaning = format!(
            "The last {holdout} of {} rows were kept aside and never used for learning. On them the typical miss is {} in the unit of {}: half of the rows are within {}, nine in ten within {}, the worst is {}. Always answering with the training average would miss by {}. {outside} Each dot below is one hold-out row: across is what was measured, up is what the model said, and a dot on the line is exact. The score is for the exported code, run in single precision as the controller will run it.",
            a.rows.used,
            sig(rmse, 3),
            a.target,
            sig(s.error_median.unwrap_or(f64::NAN), 3),
            sig(s.error_p90.unwrap_or(f64::NAN), 3),
            sig(s.error_max.unwrap_or(f64::NAN), 3),
            sig(base, 3)
        );
        let actual = thin(&a.detail.actual);
        let predicted = thin(&a.detail.predicted);
        f.charts.push(Chart::Scatter(ScatterChart {
            title: format!("{}: predicted against measured, hold-out rows", a.target),
            x_label: format!("measured {}", a.target),
            y_label: format!("predicted {}", a.target),
            x_axis: plantbench::report::XAxis::Number(String::new()),
            groups: vec![ScatterGroup {
                name: "hold-out rows".into(),
                x: actual,
                y: predicted,
                emphasis: Severity::Normal,
            }],
            lines: vec![(1.0, 0.0, "exact".into())],
            levels: Vec::new(),
        }));
    } else {
        let s = &a.score;
        let (acc, base) = (
            s.accuracy.unwrap_or(0.0),
            s.baseline_accuracy.unwrap_or(0.0),
        );
        let label = s.baseline_class.clone().unwrap_or_default();
        f.title = if a.beats_baseline {
            format!(
                "{} right, against {} for always answering \"{label}\"",
                pct(acc),
                pct(base)
            )
        } else {
            "No better than always answering the common class".to_string()
        };
        f.facts = vec![
            ("Hold-out rows".into(), holdout.to_string()),
            ("Right".into(), pct(s.accuracy.unwrap_or(0.0))),
            (
                format!(
                    "Always answering \"{}\"",
                    s.baseline_class.clone().unwrap_or_default()
                ),
                pct(s.baseline_accuracy.unwrap_or(0.0)),
            ),
        ];
        f.meaning = format!(
            "The last {holdout} of {} rows were kept aside and never used for learning; the model got {} of them right. Always answering \"{label}\" would be right {}. In the table below each row is what the row really was and each column is what the model said; the numbers on the diagonal are the rows it got right. {outside}",
            a.rows.used,
            (acc * holdout as f64).round(),
            pct(base)
        );
        f.charts = Vec::new();
    }
    f
}

pub fn write_report(a: &Analysis, info: &InputInfo, out: &Path) -> Result<(), String> {
    let mut report = Report::new("fit2st", env!("CARGO_PKG_VERSION"))
        .title(&format!(
            "{} from {} measurements",
            a.target,
            a.inputs.len()
        ))
        .meta("Input", &info.file_name)
        .meta("SHA-256", &info.sha256_12)
        .meta("Rows", &rows_text(a))
        .meta("Model", kind_words(&a.model.kind))
        .meta("Generated", &generated_stamp())
        .verdict(
            if a.beats_baseline {
                Severity::Normal
            } else {
                Severity::Warning
            },
            &verdict(a),
        );

    let evidence = evidence_finding(a);
    report = report.finding(evidence);

    if !a.inputs.is_empty() {
        let bars: Vec<Bar> = a
            .inputs
            .iter()
            .map(|i| Bar {
                label: i.name.clone(),
                value: i.importance.max(0.0),
                emphasis: Severity::Normal,
            })
            .collect();
        let regression = a.classes.is_empty();
        let unit = if regression {
            "increase of the typical error when the input is shuffled"
        } else {
            "extra share of wrong answers when the input is shuffled"
        };
        let top = &a.inputs[0];
        let least = &a.inputs[a.inputs.len() - 1];
        let (base_error, effect) = if regression {
            let rmse = a.score.rmse.unwrap_or(f64::NAN);
            (
                rmse,
                format!(
                    "raised the typical error by {} (from {} to {})",
                    sig(top.importance, 3),
                    sig(rmse, 3),
                    sig(rmse + top.importance, 3)
                ),
            )
        } else {
            let wrong = 1.0 - a.score.accuracy.unwrap_or(0.0);
            (
                wrong,
                format!(
                    "raised the share of wrong answers by {:.1} percentage points (from {:.1} to {:.1} percent)",
                    top.importance * 100.0,
                    wrong * 100.0,
                    (wrong + top.importance) * 100.0
                ),
            )
        };
        let tail = if a.inputs.len() > 1 && least.importance <= 0.02 * base_error {
            format!(
                "Shuffling {} changed the error by only {}, so the model hardly uses it and it can be left out with --drop {}.",
                least.name,
                sig(least.importance.abs(), 2),
                least.name
            )
        } else {
            "Every input changes the answer noticeably.".to_string()
        };
        report = report.finding(Finding {
            severity: Severity::Normal,
            title: if a.inputs.len() > 1 {
                format!("{} matters most; {} matters least", top.name, least.name)
            } else {
                format!("{} is the only input", top.name)
            },
            facts: a
                .inputs
                .iter()
                .take(3)
                .map(|i| (i.name.clone(), format!("+{}", sig(i.importance, 3))))
                .collect(),
            meaning: format!(
                "Each input in turn was shuffled among the {} hold-out rows, which breaks its link to the answer, and the model was scored again. Shuffling {} {effect}: the model leans on it most. {tail}",
                a.rows.holdout, top.name
            ),
            charts: vec![Chart::Bars(BarChart { title: "How much each input matters".into(), value_label: unit.into(), bars })],
        });
    }

    for note in &a.notes {
        report = report.finding(Finding {
            severity: Severity::Warning,
            title: note.clone(),
            facts: Vec::new(),
            meaning: "Check the table and the column before using the block.".to_string(),
            charts: Vec::new(),
        });
    }
    if !a.columns_not_used.is_empty() {
        let rows = a
            .columns_not_used
            .iter()
            .map(|c| vec![Cell::Text(c.name.clone()), Cell::Text(c.reason.clone())])
            .collect();
        report = report.section(Section {
            title: "Columns not used as inputs".into(),
            blocks: vec![Block::Table(Table {
                headers: vec!["Column".into(), "Why".into()],
                rows,
            })],
        });
    }

    if a.classes.is_empty() {
        let mut blocks = Vec::new();
        if let Some(h) = error_histogram(a) {
            blocks.push(Block::Chart(Chart::Histogram(h)));
            blocks.push(Block::Meaning("A narrow bar centred on zero is a model that rarely misses; a long tail to one side is a model that is biased there.".to_string()));
        }
        report = report.section(Section {
            title: "How big the errors are".into(),
            blocks,
        });
    } else {
        report = report.section(Section {
            title: "What it got right and wrong".into(),
            blocks: vec![Block::Table(confusion_table(a))],
        });
    }

    let renamed = a.inputs.iter().any(|i| i.name != i.ident);
    let mut headers = vec!["Input".to_string()];
    if renamed {
        headers.push("Name in the code".to_string());
    }
    headers.push("Trained range".to_string());
    headers.push("Hold-out rows outside".to_string());
    let ranges = Table {
        headers,
        rows: a
            .inputs
            .iter()
            .map(|i| {
                let mut cells = vec![Cell::Text(i.name.clone())];
                if renamed {
                    cells.push(Cell::Text(i.ident.clone()));
                }
                cells.push(Cell::Text(format!("{} to {}", i.min, i.max)));
                cells.push(Cell::Num(i.holdout_outside as f64, 0));
                cells
            })
            .collect(),
    };
    report = report.section(Section {
        title: "Valid range of each input".into(),
        blocks: vec![
            Block::Table(ranges),
            Block::Text("The block does not clamp an input that is outside its range; it computes the answer anyway and sets the output InRange to FALSE. Clamping would hide a sensor fault behind a plausible number, and a flag lets the program decide what to do. Being inside every range does not prove that this combination of values was seen in training.".to_string()),
        ],
    });

    if !a.candidates.is_empty() {
        let per_class = a.candidates.iter().any(|c| c.class.is_some());
        let all_scored = a.candidates.iter().all(|c| c.status.starts_with("scored"));
        let mut headers = Vec::new();
        if per_class {
            headers.push("Class");
        }
        headers.extend(["Model", "Score", "Std. error"]);
        if !all_scored {
            headers.push("Status");
        }
        let rows = a
            .candidates
            .iter()
            .map(|c| {
                let mut cells = Vec::new();
                if per_class {
                    cells.push(Cell::Text(c.class.clone().unwrap_or_default()));
                }
                cells.push(Cell::Text(
                    match c.model {
                        "mlp" => "neural net",
                        "boost" => "boosted trees",
                        other => other,
                    }
                    .to_string(),
                ));
                cells.push(
                    c.score
                        .map_or_else(|| Cell::Text("-".into()), |s| Cell::Num(s, 3)),
                );
                cells.push(
                    c.std_error
                        .map_or_else(|| Cell::Text("-".into()), |s| Cell::Num(s, 3)),
                );
                if !all_scored {
                    cells.push(Cell::Text(c.status.to_string()));
                }
                cells
            })
            .collect();
        let measure = if a.classes.is_empty() {
            "R2"
        } else {
            "share of right answers"
        };
        report = report.section(Section {
            title: "Model types compared".into(),
            blocks: vec![
                Block::Text(a.model.why.clone()),
                Block::Table(Table {
                    headers: headers.into_iter().map(String::from).collect(),
                    rows,
                }),
                Block::Meaning(format!("Each type was trained on three of four blocks of the {} training rows and scored on the fourth, and the score is the mean {measure} over the four. The standard error says how much the four blocks disagreed. The simplest type within one standard error of the best is kept, because simpler code is easier to read and to trust.", a.rows.train)),
            ],
        });
    }

    let text = &a.detail.st_text;
    let lines: Vec<&str> = text.lines().collect();
    // The quoted part starts at the block itself; the header comment above it
    // (ranges, test vectors) is in the file.
    let start = lines
        .iter()
        .position(|l| l.starts_with("FUNCTION_BLOCK"))
        .unwrap_or(0);
    let end = (start + CODE_LINES).min(lines.len());
    let mut shown = lines[start..end].join("\n");
    if end < lines.len() {
        shown.push_str(&format!(
            "\n(* ... {} more lines in {}.st *)",
            lines.len() - end,
            a.block_name
        ));
    }
    let eq = &a.equivalence;
    report = report.section(Section {
        title: "The code".into(),
        blocks: vec![
            Block::Text(format!(
                "Written next to the table: {}. The block is plain arithmetic and IF statements; its first {} lines are quoted here, the file has {}.",
                a.files.join(", "),
                end - start,
                lines.len()
            )),
            Block::Code(shown),
            Block::Text(format!(
                "Proof: the tool read the written Structured Text back with its own interpreter and ran it on all {} hold-out rows. The largest difference from the evaluator was {} of the value (limit {}), {}. The C was not run for this check, the Structured Text was not run on a real controller and no vendor compiler has seen it. The block is limited to {MAX_NODES} tree nodes and {MAX_LINES} lines so that it stays readable; {VECTORS} test vectors are in the .testvectors.csv file.",
                eq.comparison.rows,
                sig(eq.comparison.max_relative_difference, 2),
                sig(eq.comparison.tolerance, 1),
                if eq.comparison.passed { "within the limit on every row" } else { "NOT within the limit" }
            )),
            Block::Meaning("Before the code goes near a machine, have a qualified engineer read it, load it into the programming tool of your controller or a simulator, feed it the test vectors and compare the answers with the file, then compare its estimates with real measurements taken after the training data. Do not use it for safety functions. Treat every estimate made while InRange is FALSE as unreliable.".to_string()),
        ],
    });

    report = report.section(Section {
        title: "Using the block in your programming tool".into(),
        blocks: vec![
            Block::Text("CODESYS and TwinCAT: 1. Add a new POU of type Function Block, written in Structured Text. 2. Paste the lines from VAR_INPUT to END_VAR into its declaration part and everything after END_VAR, except END_FUNCTION_BLOCK, into its body. 3. Call the block from your program with the inputs connected, and read InRange before you use the estimate.".to_string()),
            Block::Text("Siemens TIA Portal (write the file with --dialect scl): 1. Give the file the extension .scl and add it under External source files in the project tree. 2. Right-click it and choose Generate blocks from source. 3. Call the new block from your program with the inputs connected, and read InRange before you use the estimate.".to_string()),
        ],
    });

    report = report.section(Section {
        title: "Method".into(),
        blocks: vec![Block::Text(format!(
            "The first 80 percent of the rows (by their order in the file) train the model and the last 20 percent score it, so the score is for the future relative to training, not a shuffled average. Rows with a missing input or target are left out ({} of {}). Model types are compared by four-fold validation in blocks of time. Importance is the increase of error when one input is shuffled, averaged over five shuffles with a fixed seed. Everything is deterministic: the same file gives the same block.",
            a.rows.dropped, a.rows.read
        ))],
    });

    report = report
        .glossary("Hold-out", "Rows kept aside, never used for learning, to test the model honestly.")
        .glossary("R2", "How much of the variation in the measurement the model explains; 1 is perfect and 0 is no better than the average.")
        .glossary("RMSE", "Root mean square error: the typical size of a miss, in the units of the target.")
        .glossary("InRange", "A flag the block sets to FALSE when an input is outside the values seen in training.")
        .glossary("Structured Text", "The text language of IEC 61131-3 that PLCs of many makes can run.");

    report
        .write(out)
        .map_err(|e| format!("could not write the report to {}: {e}", out.display()))
}
