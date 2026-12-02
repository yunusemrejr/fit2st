//! Reads the training table: picks the inputs and the target, drops incomplete
//! rows, and decides between estimating a number and choosing a class.

use std::path::Path;

use plantbench::table::{parse_number, parse_timestamp, read_raw, Decimal, RawOptions};

/// Most input columns a block may have, so that the code stays readable.
pub const MAX_INPUTS: usize = 50;
/// Fewest complete rows that allow a split, a validation and a hold-out.
pub const MIN_ROWS: usize = 60;
/// A target with at most this many different values is a class label.
pub const MAX_CLASSES: usize = 8;

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Regression,
    /// Class labels in index order.
    Classification(Vec<String>),
}

pub struct Selection<'a> {
    pub target: &'a str,
    pub inputs: &'a [String],
    pub drop: &'a [String],
}

#[derive(Debug)]
pub struct Dataset {
    pub input_names: Vec<String>,
    pub target_name: String,
    /// Row-major, `rows_used * input_names.len()` values.
    pub x: Vec<f64>,
    /// The target, or the class index as a number.
    pub y: Vec<f64>,
    pub kind: Kind,
    pub rows_read: usize,
    pub rows_used: usize,
    /// Columns that were not used, with the reason.
    pub skipped: Vec<(String, String)>,
    pub notes: Vec<String>,
}

fn is_missing(cell: &str) -> bool {
    matches!(
        cell.trim(),
        "" | "NA" | "N/A" | "na" | "n/a" | "null" | "NULL" | "nan" | "NaN" | "-"
    )
}

struct Column {
    name: String,
    numeric: bool,
    time: bool,
}

fn describe(name: &str, cells: &[&str], comma: bool) -> Column {
    let present: Vec<&str> = cells.iter().copied().filter(|c| !is_missing(c)).collect();
    let numbers = present
        .iter()
        .filter(|c| parse_number(c, comma).is_some())
        .count();
    let numeric = !present.is_empty() && numbers * 10 >= present.len() * 9;
    let lower = name.trim().to_lowercase();
    let named_time = matches!(
        lower.as_str(),
        "time" | "timestamp" | "datetime" | "date" | "zeit" | "datum" | "tarih" | "zaman"
    ) || lower.ends_with("_timestamp");
    let dated = !numeric
        && !present.is_empty()
        && present
            .iter()
            .filter(|c| parse_timestamp(c, true).is_some())
            .count()
            * 10
            >= present.len() * 9;
    Column {
        name: name.trim().to_string(),
        numeric,
        time: dated || named_time,
    }
}

fn find(headers: &[String], wanted: &str) -> Option<usize> {
    let wanted = wanted.trim();
    headers
        .iter()
        .position(|h| h.trim().eq_ignore_ascii_case(wanted))
}

fn list(names: &[String]) -> String {
    let shown: Vec<&str> = names.iter().take(20).map(String::as_str).collect();
    let more = if names.len() > 20 {
        format!(" and {} more", names.len() - 20)
    } else {
        String::new()
    };
    format!("{}{more}", shown.join(", "))
}

/// Reads `path` and builds the training table.
pub fn load(path: &Path, sel: &Selection) -> Result<Dataset, String> {
    let raw = read_raw(path, &RawOptions::default()).map_err(|e| e.to_string())?;
    let comma = matches!(raw.decimal, Decimal::Comma);
    let total = raw.rows.len();
    if total == 0 {
        return Err(format!(
            "{}: the file has a header but no data rows; expected at least {MIN_ROWS}",
            path.display()
        ));
    }
    let columns: Vec<Column> = (0..raw.headers.len())
        .map(|j| {
            let cells: Vec<&str> = raw.rows.iter().map(|r| r[j].as_str()).collect();
            describe(&raw.headers[j], &cells, comma)
        })
        .collect();
    let target_at = find(&raw.headers, sel.target).ok_or_else(|| {
        format!(
            "there is no column named \"{}\"; the columns are: {}",
            sel.target,
            list(&raw.headers)
        )
    })?;

    let mut skipped = Vec::new();
    let mut chosen: Vec<usize> = Vec::new();
    if sel.inputs.is_empty() {
        for (j, c) in columns.iter().enumerate() {
            if j == target_at {
                continue;
            }
            if find(sel.drop, &c.name).is_some() {
                skipped.push((c.name.clone(), "left out with --drop".to_string()));
            } else if c.time {
                skipped.push((c.name.clone(), "a timestamp, not a measurement".to_string()));
            } else if !c.numeric {
                skipped.push((c.name.clone(), "text, not numbers".to_string()));
            } else {
                chosen.push(j);
            }
        }
    } else {
        for name in sel.inputs {
            let j = find(&raw.headers, name).ok_or_else(|| {
                format!(
                    "--inputs names \"{name}\", which is not a column; the columns are: {}",
                    list(&raw.headers)
                )
            })?;
            if j == target_at {
                return Err(format!(
                    "\"{name}\" is the target and cannot also be an input"
                ));
            }
            if !columns[j].numeric {
                return Err(format!(
                    "the input column \"{}\" does not hold numbers",
                    columns[j].name
                ));
            }
            if find(sel.drop, &columns[j].name).is_none() && !chosen.contains(&j) {
                chosen.push(j);
            }
        }
        for (j, c) in columns.iter().enumerate() {
            if j != target_at && !chosen.contains(&j) {
                skipped.push((c.name.clone(), "not named in --inputs".to_string()));
            }
        }
    }
    for name in sel.drop {
        if find(&raw.headers, name).is_none() {
            return Err(format!(
                "--drop names \"{name}\", which is not a column; the columns are: {}",
                list(&raw.headers)
            ));
        }
    }
    if chosen.is_empty() {
        return Err("no numeric input columns are left to learn from".to_string());
    }
    if chosen.len() > MAX_INPUTS {
        return Err(format!(
            "{} input columns; a block with more than {MAX_INPUTS} inputs is not readable. Choose some with --inputs a,b,c",
            chosen.len()
        ));
    }

    // The target: numbers to estimate, or labels to choose among.
    let target_col = &columns[target_at];
    let present: Vec<&str> = raw
        .rows
        .iter()
        .map(|r| r[target_at].as_str())
        .filter(|c| !is_missing(c))
        .collect();
    if present.is_empty() {
        return Err(format!(
            "the target column \"{}\" is empty",
            target_col.name
        ));
    }
    let numeric_target = target_col.numeric;
    let kind_labels: Option<Vec<String>> = if numeric_target {
        let mut values: Vec<f64> = present
            .iter()
            .filter_map(|c| parse_number(c, comma))
            .collect();
        values.sort_by(f64::total_cmp);
        values.dedup();
        (values.len() <= MAX_CLASSES).then(|| values.iter().map(|v| format!("{v}")).collect())
    } else {
        let mut labels: Vec<String> = present.iter().map(|c| c.trim().to_string()).collect();
        labels.sort();
        labels.dedup();
        if labels.len() > MAX_CLASSES {
            return Err(format!(
                "the target column \"{}\" holds text with {} different values; expected a number to estimate, or at most {MAX_CLASSES} classes",
                target_col.name,
                labels.len()
            ));
        }
        Some(labels)
    };

    let mut x = Vec::new();
    let mut y = Vec::new();
    'rows: for row in &raw.rows {
        let cell = row[target_at].as_str();
        if is_missing(cell) {
            continue;
        }
        let label = match &kind_labels {
            Some(labels) if numeric_target => parse_number(cell, comma)
                .and_then(|v| labels.iter().position(|l| *l == format!("{v}")))
                .map(|p| p as f64),
            Some(labels) => labels
                .iter()
                .position(|l| l == cell.trim())
                .map(|p| p as f64),
            None => parse_number(cell, comma),
        };
        let Some(label) = label.filter(|v| v.is_finite()) else {
            continue;
        };
        let mut values = Vec::with_capacity(chosen.len());
        for &j in &chosen {
            match parse_number(&row[j], comma) {
                Some(v) if v.is_finite() && v.abs() <= f64::from(f32::MAX) => values.push(v),
                _ => continue 'rows,
            }
        }
        x.extend(values);
        y.push(label);
    }
    let used = y.len();
    if used < MIN_ROWS {
        return Err(format!(
            "too little data: expected at least {MIN_ROWS} complete rows, found {used} of {total} (rows with a missing value are left out)"
        ));
    }
    let kind = match kind_labels {
        Some(labels) => {
            for (c, label) in labels.iter().enumerate() {
                let count = y.iter().filter(|v| **v == c as f64).count();
                if count < 5 {
                    return Err(format!(
                        "the class \"{label}\" of \"{}\" has {count} complete rows; expected at least 5 for every class",
                        target_col.name
                    ));
                }
            }
            Kind::Classification(labels)
        }
        None => {
            let (lo, hi) = y
                .iter()
                .fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            if lo == hi {
                return Err(format!(
                    "the target \"{}\" has the same value in every row; there is nothing to learn",
                    target_col.name
                ));
            }
            Kind::Regression
        }
    };
    let mut notes: Vec<String> = raw.notes.clone();
    if used < total {
        notes.push(format!(
            "{} of {total} rows have a missing or unreadable value and were left out.",
            total - used
        ));
    }
    Ok(Dataset {
        input_names: chosen.iter().map(|j| columns[*j].name.clone()).collect(),
        target_name: target_col.name.clone(),
        x,
        y,
        kind,
        rows_read: total,
        rows_used: used,
        skipped,
        notes,
    })
}

/// The column names of a table, for a prompt or an error message.
pub fn headers(path: &Path) -> Result<Vec<String>, String> {
    let raw = read_raw(path, &RawOptions::default()).map_err(|e| e.to_string())?;
    Ok(raw.headers.iter().map(|h| h.trim().to_string()).collect())
}
