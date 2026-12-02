//! The trained model as a small program: assignments, sums of products and
//! nested comparisons. The Structured Text and C writers both print this one
//! description, so they cannot drift apart.

use crate::ffi::{Model, BOOST, LINEAR, MLP, TREE};

/// Terms added per statement, to keep every printed line short.
const TERMS_PER_LINE: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Var {
    /// The regression result, or the score of a two-class model.
    Out,
    /// The score of one class in a model with more than two classes.
    Class(usize),
    Leaf,
    Hidden,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Set(Var, f32),
    /// `var = var + w1 * x[i1] - w2 * x[i2] ...` in this order.
    AddTerms(Var, Vec<(f32, usize)>),
    /// `var = var + factor * other`
    AddScaled(Var, f32, Var),
    /// `var = var + weight * tanh(Hidden)`
    AddTanh(Var, f32),
    /// `if x[feature] <= threshold { yes } else { no }`
    Split {
        feature: usize,
        threshold: f32,
        yes: Vec<Stmt>,
        no: Vec<Stmt>,
    },
}

/// How the result is read.
#[derive(Clone, Debug, PartialEq)]
pub enum Task {
    Regression,
    /// Class labels in index order; two labels use one score (log-odds).
    Classes(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct Input {
    pub ident: String,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    pub inputs: Vec<Input>,
    pub task: Task,
    /// Name of the regression output.
    pub out_name: String,
    pub body: Vec<Stmt>,
    pub uses_leaf: bool,
    pub uses_tanh: bool,
}

impl Program {
    pub fn classes(&self) -> usize {
        match &self.task {
            Task::Regression => 0,
            Task::Classes(l) => l.len(),
        }
    }
}

fn terms(var: Var, weights: &[f32], out: &mut Vec<Stmt>) {
    let all: Vec<(f32, usize)> = weights
        .iter()
        .enumerate()
        .filter(|(_, w)| **w != 0.0)
        .map(|(i, w)| (*w, i))
        .collect();
    for chunk in all.chunks(TERMS_PER_LINE) {
        out.push(Stmt::AddTerms(var, chunk.to_vec()));
    }
}

fn tree(model: &Model, at: i32, target: Var, out: &mut Vec<Stmt>) -> Result<(), String> {
    let node = usize::try_from(at)
        .ok()
        .and_then(|i| model.nodes.get(i))
        .ok_or_else(|| format!("tree node {at} is outside the model"))?;
    if node.feature < 0 {
        out.push(Stmt::Set(target, node.value));
        return Ok(());
    }
    let feature = usize::try_from(node.feature).map_err(|e| e.to_string())?;
    if feature >= model.inputs() {
        return Err(format!(
            "tree node {at} splits on input {feature}, which does not exist"
        ));
    }
    let (mut yes, mut no) = (Vec::new(), Vec::new());
    tree(model, node.left, target, &mut yes)?;
    tree(model, node.right, target, &mut no)?;
    out.push(Stmt::Split {
        feature,
        threshold: node.threshold,
        yes,
        no,
    });
    Ok(())
}

/// The statements that compute one model's output into `target`.
pub fn model_statements(model: &Model, target: Var) -> Result<Vec<Stmt>, String> {
    let n = model.inputs();
    let mut out = Vec::new();
    match model.kind {
        LINEAR => {
            if model.weights.len() != n + 1 {
                return Err("a linear model needs one weight per input and a bias".to_string());
            }
            out.push(Stmt::Set(target, model.weights[0]));
            terms(target, &model.weights[1..], &mut out);
        }
        TREE => {
            let root = *model.roots.first().ok_or("a tree model needs a root")?;
            tree(model, root, target, &mut out)?;
        }
        BOOST => {
            out.push(Stmt::Set(target, model.bias));
            for root in &model.roots {
                tree(model, *root, Var::Leaf, &mut out)?;
                out.push(Stmt::AddScaled(target, model.shrinkage, Var::Leaf));
            }
        }
        MLP => {
            let base = 8 * (n + 1);
            if model.weights.len() != base + 9 {
                return Err("an MLP model needs 8 hidden units and an output layer".to_string());
            }
            out.push(Stmt::Set(target, model.weights[base]));
            for j in 0..8 {
                let block = &model.weights[j * (n + 1)..(j + 1) * (n + 1)];
                out.push(Stmt::Set(Var::Hidden, block[0]));
                terms(Var::Hidden, &block[1..], &mut out);
                out.push(Stmt::AddTanh(target, model.weights[base + 1 + j]));
            }
        }
        other => return Err(format!("unknown model kind {other}")),
    }
    Ok(out)
}

fn scan(stmts: &[Stmt], leaf: &mut bool, tanh: &mut bool) {
    for s in stmts {
        match s {
            Stmt::Set(Var::Leaf, _) | Stmt::AddScaled(..) => *leaf = true,
            Stmt::AddTanh(..) => *tanh = true,
            Stmt::Split { yes, no, .. } => {
                scan(yes, leaf, tanh);
                scan(no, leaf, tanh);
            }
            _ => {}
        }
    }
}

/// Builds the program for a regression model or for the one-vs-rest models of
/// a classifier (one model for two classes, one per class otherwise).
pub fn build(
    name: &str,
    out_name: &str,
    inputs: Vec<Input>,
    task: Task,
    models: &[Model],
) -> Result<Program, String> {
    let body = match (&task, models.len()) {
        (Task::Regression, 1) => model_statements(&models[0], Var::Out)?,
        (Task::Classes(labels), 1) if labels.len() == 2 => model_statements(&models[0], Var::Out)?,
        (Task::Classes(labels), count) if labels.len() > 2 && labels.len() == count => {
            let mut all = Vec::new();
            for (c, m) in models.iter().enumerate() {
                all.extend(model_statements(m, Var::Class(c))?);
            }
            all
        }
        _ => return Err("the number of models does not match the task".to_string()),
    };
    let (mut uses_leaf, mut uses_tanh) = (false, false);
    scan(&body, &mut uses_leaf, &mut uses_tanh);
    Ok(Program {
        name: name.to_string(),
        inputs,
        task,
        out_name: out_name.to_string(),
        body,
        uses_leaf,
        uses_tanh,
    })
}

/// A real number as text for Structured Text and C: the shortest digits that
/// read back as the same 32-bit value, always with a decimal point.
pub fn real(v: f32) -> String {
    let exp: i32 = format!("{v:e}")
        .split_once('e')
        .and_then(|(_, e)| e.parse().ok())
        .unwrap_or(0);
    if (-5..=7).contains(&exp) {
        let text = format!("{v}");
        return if text.contains('.') {
            text
        } else {
            format!("{text}.0")
        };
    }
    let text = format!("{v:e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let mantissa = if mantissa.contains('.') {
        mantissa.to_string()
    } else {
        format!("{mantissa}.0")
    };
    format!("{mantissa}E{exponent}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_literals_read_back_exactly() {
        for v in [
            0.0f32,
            0.1,
            -0.5,
            1.0,
            123456.0,
            1e-7,
            3.4028235e38,
            -2.5e-9,
            7.0e7,
            16777216.0,
            0.00001,
        ] {
            let text = real(v);
            assert!(text.contains('.'), "{text}");
            assert_eq!(text.parse::<f32>().unwrap(), v, "{text}");
        }
        assert_eq!(real(1.0), "1.0");
        assert_eq!(real(1e-7), "1.0E-7");
    }
}
