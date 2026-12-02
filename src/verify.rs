//! Runs a written Structured Text block on rows with known answers and reports
//! how far apart the two are. Used on every export and by `fit2st verify`.

use serde::Serialize;

use crate::stcheck::Block;

/// Largest relative difference that still counts as the same number: single
/// precision keeps about seven digits.
pub const TOLERANCE: f64 = 1e-5;

#[derive(Clone, Debug, Serialize)]
pub struct Comparison {
    pub rows: usize,
    pub max_abs_difference: f64,
    /// Relative to the larger of the value and the typical size of that output.
    pub max_relative_difference: f64,
    pub tolerance: f64,
    pub passed: bool,
}

/// Rows of inputs and the outputs expected for them.
pub type Vectors = Vec<(Vec<f32>, Vec<f64>)>;

/// Rows of inputs and expected outputs, from the text of a test vector file.
pub fn read_vectors(text: &str, inputs: usize, outputs: usize) -> Result<Vectors, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    lines
        .next()
        .ok_or("the test vector file is empty; expected a header line and rows")?;
    let mut rows = Vec::new();
    for (n, line) in lines.enumerate() {
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        if cells.len() != inputs + outputs {
            return Err(format!(
                "test vector row {} has {} values; expected {inputs} inputs and {outputs} outputs",
                n + 1,
                cells.len()
            ));
        }
        let number = |c: &str| {
            c.parse::<f64>()
                .map_err(|_| format!("test vector row {}: \"{c}\" is not a number", n + 1))
        };
        let x = cells[..inputs]
            .iter()
            .map(|c| number(c).map(|v| v as f32))
            .collect::<Result<Vec<f32>, String>>()?;
        let y = cells[inputs..]
            .iter()
            .map(|c| number(c))
            .collect::<Result<Vec<f64>, String>>()?;
        rows.push((x, y));
    }
    if rows.is_empty() {
        return Err("the test vector file has a header but no rows".to_string());
    }
    Ok(rows)
}

/// Runs the block on every row and compares each output with its expected value.
pub fn compare(block: &Block, rows: &[(Vec<f32>, Vec<f64>)]) -> Result<Comparison, String> {
    let outputs = block.output_count();
    let mut got: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for (x, _) in rows {
        got.push(block.run(x)?.0.into_iter().map(|(_, v)| v).collect());
    }
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for k in 0..outputs {
        let rms = (rows.iter().map(|(_, y)| y[k] * y[k]).sum::<f64>() / rows.len() as f64).sqrt();
        for (g, (_, y)) in got.iter().zip(rows) {
            let diff = (g[k] - y[k]).abs();
            max_abs = max_abs.max(diff);
            max_rel = max_rel.max(diff / y[k].abs().max(rms).max(1e-30));
        }
    }
    Ok(Comparison {
        rows: rows.len(),
        max_abs_difference: max_abs,
        max_relative_difference: max_rel,
        tolerance: TOLERANCE,
        passed: max_rel <= TOLERANCE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_are_read_and_checked_for_shape() {
        let rows = read_vectors("a,b,y\n1,2,3\n4,5,9\n", 2, 1).unwrap();
        assert_eq!(rows.len(), 2);
        assert!(read_vectors("a,b,y\n1,2\n", 2, 1).is_err());
        assert!(read_vectors("a,b,y\n1,x,3\n", 2, 1).is_err());
        assert!(read_vectors("", 2, 1).is_err());
    }
}
