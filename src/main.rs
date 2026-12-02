//! fit2st: learn a small model from past measurements and write it as
//! IEC 61131-3 Structured Text and C99, with proof that the code gives the
//! same numbers as the evaluator.
//!
//! Yunus Emre Vurgun & Fable 5.2. MIT licence.

mod analyze;
mod cli;
mod data;
mod demo;
mod emit;
mod ffi;
mod program;
mod render;
mod stcheck;
mod summary;
mod verify;

use std::io::{BufRead, ErrorKind, Write};
use std::path::{Path, PathBuf};

use clap::Parser;
use plantbench::launch::{self, LaunchMode};

use cli::Cli;

const SUMMARY: &str = "Learns a formula from past measurements and writes it as Structured Text and C code for a controller.";
const DEMO_TARGET: &str = "moisture_pct";

fn main() {
    std::process::exit(run());
}

enum Target {
    Demo,
    File(PathBuf),
}

fn run() -> i32 {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let guided = args.len() == 1;
    let mut cli = if guided {
        Cli::parse_from(["fit2st"])
    } else {
        match Cli::try_parse_from(&args) {
            Ok(c) => c,
            Err(e) => {
                let code = if e.use_stderr() { 2 } else { 0 };
                let _ = e.print();
                return code;
            }
        }
    };
    if cli.input.as_deref() == Some("verify") {
        return finish(verify_command(&cli.verify_files));
    }
    let target = if guided {
        let intro = launch::about("fit2st", env!("CARGO_PKG_VERSION"), SUMMARY);
        match launch::resolve_input(&args, &intro) {
            LaunchMode::Demo => Target::Demo,
            LaunchMode::Path(p) | LaunchMode::Guided(Some(p)) => {
                match ask_target(&p) {
                    Ok(t) => cli.target = Some(t),
                    Err(e) => {
                        eprintln!("fit2st: {e}");
                        return 2;
                    }
                }
                Target::File(p)
            }
            LaunchMode::Guided(None) => return 0,
            LaunchMode::Error(e) => {
                eprintln!("fit2st: could not read your answer: {e}");
                return 2;
            }
        }
    } else {
        match cli.input.as_deref() {
            Some("demo") => Target::Demo,
            Some(p) => Target::File(PathBuf::from(p)),
            None => {
                eprintln!("fit2st: expected a table to learn from or the word demo; nothing was given. Try: fit2st --help");
                return 2;
            }
        }
    };
    finish(execute(target, &cli))
}

fn finish(result: Result<i32, String>) -> i32 {
    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("fit2st: {message}");
            2
        }
    }
}

/// Asks which column to estimate, listing the columns of the file.
fn ask_target(path: &Path) -> Result<String, String> {
    let names = data::headers(path)?;
    println!("Columns in {}:", path.display());
    for (i, n) in names.iter().enumerate() {
        println!("  {}  {n}", i + 1);
    }
    print!("Which column should be estimated? Type its name or number: ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("could not read your answer: {e}"))?;
    let answer = line.trim();
    if let Ok(n) = answer.parse::<usize>() {
        return names
            .get(n.wrapping_sub(1))
            .cloned()
            .ok_or_else(|| format!("{n} is not a column number; expected 1 to {}", names.len()));
    }
    if answer.is_empty() {
        return Err("no column was chosen".to_string());
    }
    Ok(answer.to_string())
}

fn execute(target: Target, cli: &Cli) -> Result<i32, String> {
    if !cli.ridge.is_finite() || cli.ridge < 0.0 {
        return Err(format!(
            "--ridge {}: expected a number of 0 or more",
            cli.ridge
        ));
    }
    if let Some(name) = &cli.name {
        analyze::check_name(name)?;
    }
    let (path, demo_run) = match target {
        Target::Demo => {
            let dir = std::env::current_dir()
                .map_err(|e| format!("could not find the current folder: {e}"))?;
            let written = demo::write_demo(&dir)?;
            eprintln!("Wrote {}", written.display());
            (written, true)
        }
        Target::File(p) => (p, false),
    };
    let target_name = match (&cli.target, demo_run) {
        (Some(t), _) => t.clone(),
        (None, true) => DEMO_TARGET.to_string(),
        (None, false) => {
            let columns = data::headers(&path)
                .map(|h| h.join(", "))
                .unwrap_or_default();
            return Err(format!(
                "expected --target COLUMN naming what to estimate; nothing was given. The columns are: {columns}"
            ));
        }
    };
    let ds = data::load(
        &path,
        &data::Selection {
            target: &target_name,
            inputs: &cli.inputs,
            drop: &cli.drop,
        },
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let sha256 =
        launch::sha256_hex(&path).map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let file_name = path
        .file_name()
        .map_or_else(|| "input".into(), |n| n.to_string_lossy().into_owned());
    let settings = analyze::Settings {
        choice: cli.model,
        ridge: cli.ridge,
        name: cli.name.clone(),
        dialect: cli.dialect,
        file_name: file_name.clone(),
        sha256: sha256.clone(),
    };
    let (analysis, exports) = analyze::analyze(&ds, &settings)?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    analyze::write_exports(&dir, &exports)?;
    let code = i32::from(!analysis.beats_baseline);
    let info = render::InputInfo {
        file_name,
        sha256_12: sha256.chars().take(12).collect(),
    };
    if cli.json {
        let text = serde_json::to_string_pretty(&analysis)
            .map_err(|e| format!("could not write JSON: {e}"))?;
        emit(&format!("{text}\n"))?;
        if let Some(out) = &cli.out {
            render::write_report(&analysis, &info, out)?;
        }
        return Ok(code);
    }
    let out = cli.out.clone().unwrap_or_else(|| default_out(&path));
    render::write_report(&analysis, &info, &out)?;
    let files: Vec<String> = analysis
        .files
        .iter()
        .map(|f| dir.join(f).display().to_string())
        .collect();
    emit(&summary::terminal(&analysis, &files.join(", ")))?;
    emit(&format!("Report: {}\n", out.display()))?;
    if launch::should_open_browser(cli.no_open) {
        if let Err(e) = launch::open_in_browser(&out) {
            eprintln!("The report was written but could not be opened ({e}); open the file above yourself.");
        }
    }
    Ok(code)
}

/// `fit2st verify Block.st Block.testvectors.csv`.
fn verify_command(files: &[PathBuf]) -> Result<i32, String> {
    let [st, csv] = files else {
        return Err(format!(
            "verify takes the Structured Text file and its test vector file; {} file(s) were given. Try: fit2st verify Block.st Block.testvectors.csv",
            files.len()
        ));
    };
    let text =
        std::fs::read_to_string(st).map_err(|e| format!("could not read {}: {e}", st.display()))?;
    let block = stcheck::Block::parse(&text).map_err(|e| format!("{}: {e}", st.display()))?;
    let vectors = std::fs::read_to_string(csv)
        .map_err(|e| format!("could not read {}: {e}", csv.display()))?;
    let rows = verify::read_vectors(&vectors, block.input_count(), block.output_count())
        .map_err(|e| format!("{}: {e}", csv.display()))?;
    let c = verify::compare(&block, &rows)?;
    emit(&format!(
        "{}: {} vectors, largest relative difference {:.2e}, largest absolute difference {:.2e} (limit {:.0e}): {}\n",
        block.name,
        c.rows,
        c.max_relative_difference,
        c.max_abs_difference,
        c.tolerance,
        if c.passed { "pass" } else { "FAIL" }
    ))?;
    Ok(i32::from(!c.passed))
}

/// Write to standard output. A closed pipe ends the output quietly; any other
/// write error is reported.
fn emit(text: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => {
            Err(format!("could not write to the terminal: {e}"))
        }
        _ => Ok(()),
    }
}

fn default_out(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map_or_else(|| "report".into(), |s| s.to_string_lossy().into_owned());
    input.with_file_name(format!("{stem}.fit2st.html"))
}
