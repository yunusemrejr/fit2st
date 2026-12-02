//! The terminal summary: the verdict first, then the facts that back it.

use crate::analyze::Analysis;

pub fn terminal(a: &Analysis, written_to: &str) -> String {
    let mut out = String::new();
    out.push_str(&format!("{}\n\n", a.verdict));
    out.push_str(&format!(
        "Rows: {} read, {} used ({} to train, {} to check), {} inputs\n",
        a.rows.read,
        a.rows.used,
        a.rows.train,
        a.rows.holdout,
        a.inputs.len()
    ));
    out.push_str(&format!("Model: {}. {}\n", a.model.kind, a.model.why));
    match (a.score.r2, a.score.accuracy) {
        (Some(r2), _) => out.push_str(&format!(
            "Hold-out: R2 {r2:.3}, RMSE {:.4} (guessing the average: {:.4})\n",
            a.score.rmse.unwrap_or(f64::NAN),
            a.score.baseline_rmse.unwrap_or(f64::NAN)
        )),
        (_, Some(acc)) => out.push_str(&format!(
            "Hold-out: {:.1} percent right (always answering the common class: {:.1} percent)\n",
            acc * 100.0,
            a.score.baseline_accuracy.unwrap_or(f64::NAN) * 100.0
        )),
        _ => {}
    }
    out.push_str("Inputs, most important first:\n");
    for i in &a.inputs {
        out.push_str(&format!(
            "  {:<22} {:>9.4}   {} to {}\n",
            i.name, i.importance, i.min, i.max
        ));
    }
    let c = &a.equivalence.comparison;
    out.push_str(&format!(
        "Proof: the written Structured Text ({}) reproduces the evaluator on {} rows, largest relative difference {:.2e} (limit {:.0e}): {}\n",
        a.equivalence.dialect,
        c.rows,
        c.max_relative_difference,
        c.tolerance,
        if c.passed { "pass" } else { "FAIL" }
    ));
    for note in &a.notes {
        out.push_str(&format!("Note: {note}\n"));
    }
    out.push_str(&format!("Files: {}\n", written_to));
    out
}
