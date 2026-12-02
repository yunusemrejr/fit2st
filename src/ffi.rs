//! Safe wrappers around the C evaluator (`core/`) and the C++ trainers (`ml/`).
//! Every `unsafe` block of fit2st lives in this file. The wrappers check
//! lengths before calling, copy the results into owned Rust values and map
//! the integer status codes to `Result`.
//!
//! Contracts: `core/fit2st_core.h` and `ml/fit2st_ml.h`.

use std::ffi::{c_char, CStr};

pub const LINEAR: i32 = 1;
pub const TREE: i32 = 2;
pub const BOOST: i32 = 3;
pub const MLP: i32 = 4;

/// Candidate status of one model type in the automatic choice.
pub const CAND_NOT_RUN: i32 = 0;
pub const CAND_SCORED: i32 = 1;
pub const CAND_SINGULAR: i32 = 2;
pub const CAND_FAILED: i32 = 3;
pub const CAND_TOO_LARGE: i32 = 4;

const ERR_SINGULAR: i32 = -7;
const MAX_CLASSES: usize = 8;
const MAX_DIAGNOSTICS: usize = 8;

/// One node of a tree, in the layout of `fit2st_node`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub feature: i32,
    pub left: i32,
    pub right: i32,
    pub threshold: f32,
    pub value: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CModel {
    kind: i32,
    inputs: usize,
    minimum: *const f32,
    maximum: *const f32,
    weights: *const f32,
    weights_len: usize,
    nodes: *const Node,
    nodes_len: usize,
    roots: *const i32,
    roots_len: usize,
    bias: f32,
    shrinkage: f32,
}

impl CModel {
    fn empty() -> Self {
        CModel {
            kind: 0,
            inputs: 0,
            minimum: std::ptr::null(),
            maximum: std::ptr::null(),
            weights: std::ptr::null(),
            weights_len: 0,
            nodes: std::ptr::null(),
            nodes_len: 0,
            roots: std::ptr::null(),
            roots_len: 0,
            bias: 0.0,
            shrinkage: 0.0,
        }
    }
}

#[repr(C)]
struct COptions {
    classification: i32,
    model: i32,
    ridge: f64,
    seed: u64,
    max_nodes: usize,
}

#[repr(C)]
struct CBuffers {
    minimum: *mut f32,
    maximum: *mut f32,
    inputs_cap: usize,
    weights: *mut f32,
    weights_cap: usize,
    nodes: *mut Node,
    nodes_cap: usize,
    roots: *mut i32,
    roots_cap: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CCandidates {
    status: [i32; 4],
    mean: [f64; 4],
    se: [f64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CDiagnostic {
    kind: i32,
    column: i32,
    other: i32,
    value: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CConditioning {
    count: i32,
    items: [CDiagnostic; MAX_DIAGNOSTICS],
}

#[repr(C)]
struct CResult {
    model: CModel,
    output_is_logit: i32,
    cv_ran: i32,
    cv: CCandidates,
    conditioning: CConditioning,
}

#[repr(C)]
struct CMulticlassOptions {
    classification: i32,
    model: i32,
    ridge: f64,
    seed: u64,
    classes: i32,
    max_nodes: usize,
}

#[repr(C)]
struct CMulticlassResult {
    models: [CModel; MAX_CLASSES],
    output_is_logit: i32,
    cv_ran: i32,
    cv: [CCandidates; MAX_CLASSES],
    conditioning: CConditioning,
}

extern "C" {
    fn fit2st_evaluate(
        model: *const CModel,
        input: *const f32,
        input_len: usize,
        output: *mut f32,
        in_range: *mut i32,
    ) -> i32;
    fn fit2st_ml_default_options(options: *mut COptions) -> i32;
    fn fit2st_ml_capacity(
        inputs: usize,
        weights_cap: *mut usize,
        nodes_cap: *mut usize,
        roots_cap: *mut usize,
    ) -> i32;
    fn fit2st_ml_train(
        x: *const f64,
        y: *const f64,
        rows: usize,
        inputs: usize,
        options: *const COptions,
        buffers: *const CBuffers,
        result: *mut CResult,
    ) -> i32;
    fn fit2st_ml_multiclass_capacity(
        inputs: usize,
        classes: i32,
        weights_cap: *mut usize,
        nodes_cap: *mut usize,
        roots_cap: *mut usize,
    ) -> i32;
    fn fit2st_ml_multiclass_train(
        x: *const f64,
        y: *const f64,
        rows: usize,
        inputs: usize,
        options: *const CMulticlassOptions,
        buffers: *const CBuffers,
        result: *mut CMulticlassResult,
    ) -> i32;
    fn fit2st_ml_status_text(status: i32) -> *const c_char;
}

/// A trained model with owned storage, in the layout the evaluator reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub kind: i32,
    pub minimum: Vec<f32>,
    pub maximum: Vec<f32>,
    pub weights: Vec<f32>,
    pub nodes: Vec<Node>,
    pub roots: Vec<i32>,
    pub bias: f32,
    pub shrinkage: f32,
}

impl Model {
    pub fn inputs(&self) -> usize {
        self.minimum.len()
    }

    fn view(&self) -> CModel {
        CModel {
            kind: self.kind,
            inputs: self.minimum.len(),
            minimum: self.minimum.as_ptr(),
            maximum: self.maximum.as_ptr(),
            weights: self.weights.as_ptr(),
            weights_len: self.weights.len(),
            nodes: self.nodes.as_ptr(),
            nodes_len: self.nodes.len(),
            roots: self.roots.as_ptr(),
            roots_len: self.roots.len(),
            bias: self.bias,
            shrinkage: self.shrinkage,
        }
    }

    /// Short name of the model type.
    pub fn kind_name(&self) -> &'static str {
        kind_name(self.kind)
    }
}

pub fn kind_name(kind: i32) -> &'static str {
    match kind {
        LINEAR => "linear",
        TREE => "tree",
        BOOST => "boost",
        MLP => "mlp",
        _ => "unknown",
    }
}

/// Evaluates the model in single precision exactly as the device does. Returns
/// the output and whether every input is inside the training range.
pub fn evaluate(model: &Model, input: &[f32]) -> Result<(f32, bool), String> {
    if input.len() != model.inputs() || model.maximum.len() != model.inputs() {
        return Err(format!(
            "the model has {} inputs but {} values were given",
            model.inputs(),
            input.len()
        ));
    }
    let view = model.view();
    let mut output = 0.0f32;
    let mut in_range = 0i32;
    // SAFETY: `view` points into `model`, which outlives the call; the input
    // length equals the model's input count, checked above; the two output
    // pointers are valid for one write each.
    let status = unsafe {
        fit2st_evaluate(
            &view,
            input.as_ptr(),
            input.len(),
            &mut output,
            &mut in_range,
        )
    };
    if status != 0 {
        return Err("the evaluator rejected the model or the input (a value is not a finite number, or the model is inconsistent)".to_string());
    }
    Ok((output, in_range != 0))
}

fn status_text(status: i32) -> String {
    // SAFETY: the function returns a pointer to a static NUL-terminated string.
    let text = unsafe { CStr::from_ptr(fit2st_ml_status_text(status)) };
    text.to_string_lossy().into_owned()
}

/// What happened to one model type in the automatic choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub status: i32,
    pub mean: f64,
    pub se: f64,
}

impl Candidate {
    pub fn scored(&self) -> bool {
        self.status == CAND_SCORED || self.status == CAND_TOO_LARGE
    }
}

fn candidates(c: &CCandidates) -> [Candidate; 4] {
    std::array::from_fn(|k| Candidate {
        status: c.status[k],
        mean: c.mean[k],
        se: c.se[k],
    })
}

/// A problem in the input columns found by the trainer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Diagnostic {
    Constant {
        column: usize,
    },
    Duplicate {
        column: usize,
        of: usize,
        correlation: f64,
    },
    Dependent {
        column: usize,
        mostly: usize,
        r2: f64,
    },
    TooFewRows {
        rows: usize,
    },
}

fn conditioning(c: &CConditioning) -> Vec<Diagnostic> {
    let count = usize::try_from(c.count).unwrap_or(0).min(MAX_DIAGNOSTICS);
    c.items[..count]
        .iter()
        .filter_map(|d| {
            let column = usize::try_from(d.column).unwrap_or(0);
            let other = usize::try_from(d.other).unwrap_or(0);
            match d.kind {
                1 => Some(Diagnostic::Constant { column }),
                2 => Some(Diagnostic::Duplicate {
                    column,
                    of: other,
                    correlation: d.value,
                }),
                3 => Some(Diagnostic::Dependent {
                    column,
                    mostly: other,
                    r2: d.value,
                }),
                4 => Some(Diagnostic::TooFewRows {
                    rows: d.value as usize,
                }),
                _ => None,
            }
        })
        .collect()
}

/// Why training did not produce a model.
#[derive(Debug, Clone)]
pub enum TrainError {
    /// The linear fit has no unique answer. Carries the columns to blame.
    Singular(Vec<Diagnostic>),
    /// Any other refusal, with the trainer's own words.
    Failed(String),
}

#[derive(Clone, Copy, Debug)]
pub struct TrainOptions {
    pub classification: bool,
    /// 0 = automatic, otherwise LINEAR..MLP.
    pub model: i32,
    pub ridge: f64,
    pub seed: u64,
    /// Limit on tree nodes (all classes together); 0 = none.
    pub max_nodes: usize,
}

/// A model trained for one target.
pub struct Trained {
    pub model: Model,
    /// Present when the automatic choice ran.
    pub candidates: Option<[Candidate; 4]>,
    pub conditioning: Vec<Diagnostic>,
}

/// One-vs-rest models for two to eight classes.
pub struct TrainedClasses {
    pub models: Vec<Model>,
    /// Per class, present when the automatic choice ran.
    pub candidates: Option<Vec<[Candidate; 4]>>,
    pub conditioning: Vec<Diagnostic>,
}

struct Storage {
    minimum: Vec<f32>,
    maximum: Vec<f32>,
    weights: Vec<f32>,
    nodes: Vec<Node>,
    roots: Vec<i32>,
}

impl Storage {
    fn new(inputs: usize, weights: usize, nodes: usize, roots: usize) -> Self {
        Storage {
            minimum: vec![0.0; inputs],
            maximum: vec![0.0; inputs],
            weights: vec![0.0; weights],
            nodes: vec![
                Node {
                    feature: -1,
                    left: -1,
                    right: -1,
                    threshold: 0.0,
                    value: 0.0
                };
                nodes
            ],
            roots: vec![0; roots],
        }
    }

    fn buffers(&mut self) -> CBuffers {
        CBuffers {
            minimum: self.minimum.as_mut_ptr(),
            maximum: self.maximum.as_mut_ptr(),
            inputs_cap: self.minimum.len(),
            weights: self.weights.as_mut_ptr(),
            weights_cap: self.weights.len(),
            nodes: self.nodes.as_mut_ptr(),
            nodes_cap: self.nodes.len(),
            roots: self.roots.as_mut_ptr(),
            roots_cap: self.roots.len(),
        }
    }
}

fn model_from(
    c: &CModel,
    minimum: &[f32],
    maximum: &[f32],
    s: &Storage,
) -> Result<Model, TrainError> {
    let fits =
        |offset: usize, len: usize, cap: usize| offset.checked_add(len).is_some_and(|e| e <= cap);
    // The trainer points `c` into the caller's buffers; recover the offsets
    // from the pointers and copy the pieces out.
    let offset = |ptr: *const u8, base: *const u8, size: usize| {
        (ptr as usize).wrapping_sub(base as usize) / size
    };
    let w0 = offset(
        c.weights.cast(),
        s.weights.as_ptr().cast(),
        std::mem::size_of::<f32>(),
    );
    let n0 = offset(
        c.nodes.cast(),
        s.nodes.as_ptr().cast(),
        std::mem::size_of::<Node>(),
    );
    let r0 = offset(
        c.roots.cast(),
        s.roots.as_ptr().cast(),
        std::mem::size_of::<i32>(),
    );
    if !fits(w0, c.weights_len, s.weights.len())
        || !fits(n0, c.nodes_len, s.nodes.len())
        || !fits(r0, c.roots_len, s.roots.len())
    {
        return Err(TrainError::Failed(
            "the trainer returned a model outside its buffers".to_string(),
        ));
    }
    Ok(Model {
        kind: c.kind,
        minimum: minimum.to_vec(),
        maximum: maximum.to_vec(),
        weights: s.weights[w0..w0 + c.weights_len].to_vec(),
        nodes: s.nodes[n0..n0 + c.nodes_len].to_vec(),
        roots: s.roots[r0..r0 + c.roots_len].to_vec(),
        bias: c.bias,
        shrinkage: c.shrinkage,
    })
}

fn check_table(x: &[f64], y: &[f64], rows: usize, inputs: usize) -> Result<(), TrainError> {
    if rows == 0 || inputs == 0 || x.len() != rows.saturating_mul(inputs) || y.len() != rows {
        return Err(TrainError::Failed(format!(
            "the table has {} values and {} targets for {rows} rows of {inputs} inputs",
            x.len(),
            y.len()
        )));
    }
    Ok(())
}

/// Trains one model (regression, or binary classification with targets 0 and 1).
pub fn train(
    x: &[f64],
    y: &[f64],
    rows: usize,
    inputs: usize,
    options: &TrainOptions,
) -> Result<Trained, TrainError> {
    check_table(x, y, rows, inputs)?;
    let (mut weights, mut nodes, mut roots) = (0usize, 0usize, 0usize);
    // SAFETY: the three output pointers are valid for one write each.
    let status = unsafe { fit2st_ml_capacity(inputs, &mut weights, &mut nodes, &mut roots) };
    if status != 0 {
        return Err(TrainError::Failed(status_text(status)));
    }
    let mut storage = Storage::new(inputs, weights, nodes, roots);
    let mut raw = COptions {
        classification: 0,
        model: 0,
        ridge: 0.0,
        seed: 0,
        max_nodes: 0,
    };
    // SAFETY: `raw` is a valid options struct.
    unsafe { fit2st_ml_default_options(&mut raw) };
    raw.classification = i32::from(options.classification);
    raw.model = options.model;
    raw.ridge = options.ridge;
    raw.seed = options.seed;
    raw.max_nodes = options.max_nodes;
    let buffers = storage.buffers();
    let mut result = CResult {
        model: CModel::empty(),
        output_is_logit: 0,
        cv_ran: 0,
        cv: CCandidates::default(),
        conditioning: CConditioning::default(),
    };
    // SAFETY: x holds rows * inputs values and y holds rows values (checked by
    // `check_table`); every buffer has the capacity `fit2st_ml_capacity`
    // reported; `result` is valid for writing.
    let status = unsafe {
        fit2st_ml_train(
            x.as_ptr(),
            y.as_ptr(),
            rows,
            inputs,
            &raw,
            &buffers,
            &mut result,
        )
    };
    if status == ERR_SINGULAR {
        return Err(TrainError::Singular(conditioning(&result.conditioning)));
    }
    if status != 0 {
        return Err(TrainError::Failed(status_text(status)));
    }
    let model = model_from(&result.model, &storage.minimum, &storage.maximum, &storage)?;
    Ok(Trained {
        model,
        candidates: (result.cv_ran != 0).then(|| candidates(&result.cv)),
        conditioning: conditioning(&result.conditioning),
    })
}

/// Trains one-vs-rest classifiers. `y` holds class indices 0..classes.
pub fn train_classes(
    x: &[f64],
    y: &[f64],
    rows: usize,
    inputs: usize,
    classes: usize,
    options: &TrainOptions,
) -> Result<TrainedClasses, TrainError> {
    check_table(x, y, rows, inputs)?;
    if !(2..=MAX_CLASSES).contains(&classes) {
        return Err(TrainError::Failed(format!(
            "{classes} classes; expected 2 to {MAX_CLASSES}"
        )));
    }
    let (mut weights, mut nodes, mut roots) = (0usize, 0usize, 0usize);
    // SAFETY: the three output pointers are valid for one write each.
    let status = unsafe {
        fit2st_ml_multiclass_capacity(inputs, classes as i32, &mut weights, &mut nodes, &mut roots)
    };
    if status != 0 {
        return Err(TrainError::Failed(status_text(status)));
    }
    let mut storage = Storage::new(inputs, weights, nodes, roots);
    let raw = CMulticlassOptions {
        classification: 1,
        model: options.model,
        ridge: options.ridge,
        seed: options.seed,
        classes: classes as i32,
        max_nodes: options.max_nodes,
    };
    let buffers = storage.buffers();
    let mut result = CMulticlassResult {
        models: [CModel::empty(); MAX_CLASSES],
        output_is_logit: 0,
        cv_ran: 0,
        cv: [CCandidates::default(); MAX_CLASSES],
        conditioning: CConditioning::default(),
    };
    // SAFETY: as in `train`; the buffers were sized for `classes` classes.
    let status = unsafe {
        fit2st_ml_multiclass_train(
            x.as_ptr(),
            y.as_ptr(),
            rows,
            inputs,
            &raw,
            &buffers,
            &mut result,
        )
    };
    if status == ERR_SINGULAR {
        return Err(TrainError::Singular(conditioning(&result.conditioning)));
    }
    if status != 0 {
        return Err(TrainError::Failed(status_text(status)));
    }
    let mut models = Vec::with_capacity(classes);
    for c in &result.models[..classes] {
        models.push(model_from(c, &storage.minimum, &storage.maximum, &storage)?);
    }
    Ok(TrainedClasses {
        models,
        candidates: (result.cv_ran != 0)
            .then(|| result.cv[..classes].iter().map(candidates).collect()),
        conditioning: conditioning(&result.conditioning),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_data() -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..100).map(|i| f64::from(i) / 10.0).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
        (x, y)
    }

    #[test]
    fn linear_fit_is_evaluated_in_single_precision() {
        let (x, y) = line_data();
        let opts = TrainOptions {
            classification: false,
            model: LINEAR,
            ridge: 0.0,
            seed: 1,
            max_nodes: 0,
        };
        let t = train(&x, &y, 100, 1, &opts).expect("train");
        let (v, in_range) = evaluate(&t.model, &[3.0]).expect("evaluate");
        assert!((v - 7.0).abs() < 1e-3);
        assert!(in_range);
        assert!(!evaluate(&t.model, &[99.0]).expect("evaluate").1);
    }

    #[test]
    fn wrong_lengths_are_refused_before_the_call() {
        let (x, y) = line_data();
        let opts = TrainOptions {
            classification: false,
            model: LINEAR,
            ridge: 1.0,
            seed: 1,
            max_nodes: 0,
        };
        assert!(train(&x, &y[..50], 100, 1, &opts).is_err());
        let t = train(&x, &y, 100, 1, &opts).expect("train");
        assert!(evaluate(&t.model, &[1.0, 2.0]).is_err());
        assert!(evaluate(&t.model, &[f32::NAN]).is_err());
    }

    #[test]
    fn duplicate_columns_are_named_when_ridge_is_zero() {
        let (x1, y) = line_data();
        let x: Vec<f64> = x1.iter().flat_map(|v| [*v, *v]).collect();
        let opts = TrainOptions {
            classification: false,
            model: LINEAR,
            ridge: 0.0,
            seed: 1,
            max_nodes: 0,
        };
        match train(&x, &y, 100, 2, &opts) {
            Err(TrainError::Singular(d)) => {
                assert!(matches!(
                    d[0],
                    Diagnostic::Duplicate {
                        column: 1,
                        of: 0,
                        ..
                    }
                ));
            }
            other => panic!(
                "expected a singular fit, got {:?}",
                other.map(|t| t.model.kind)
            ),
        }
    }
}
