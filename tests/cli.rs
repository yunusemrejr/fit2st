//! End-to-end tests: run the built binary on the demo, on the other model
//! types and dialects, on bad input, and prove that the written C and
//! Structured Text give the evaluator's numbers.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A scratch folder that is removed when the test ends, pass or fail.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

fn scratch(name: &str) -> Scratch {
    let dir = std::env::temp_dir().join(format!("fit2st-test-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch folder");
    Scratch(dir)
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fit2st"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run fit2st")
}

fn json_of(out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is one JSON document ({e}); stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn f(v: &Value) -> f64 {
    v.as_f64().expect("a number")
}

fn demo(dir: &Path) {
    let out = run(dir, &["demo", "--no-open", "--json"]);
    assert!(
        out.status.code().is_some_and(|c| c <= 1),
        "demo ran: {}",
        stderr(&out)
    );
}

fn fit(dir: &Path, args: &[&str]) -> (Output, Value) {
    let mut all = vec!["fit2st-demo.csv", "--json", "--no-open"];
    all.extend_from_slice(args);
    let out = run(dir, &all);
    let j = if out.status.code() == Some(2) {
        Value::Null
    } else {
        json_of(&out)
    };
    (out, j)
}

// ------------------------------------------------------------ C compile proof

fn c_compiler() -> String {
    for name in ["cc", "gcc", "clang"] {
        if Command::new(name).arg("--version").output().is_ok() {
            return name.to_string();
        }
    }
    panic!("no C compiler (cc, gcc or clang) found; the equivalence proof needs one");
}

/// Compiles the written C of block `name` with a small driver that reads
/// input rows from standard input and prints the outputs.
fn compile_c(dir: &Path, name: &str, inputs: usize, classes: bool) -> PathBuf {
    let call = if classes {
        format!("int c; float s; int r; {name}_predict(x, &c, &s, &r); printf(\"%d %.9g %d\\n\", c, (double)s, r);")
    } else {
        format!("float v; int r; {name}_predict(x, &v, &r); printf(\"%.9g %d\\n\", (double)v, r);")
    };
    let driver = format!(
        "#include <stdio.h>\n#include \"{name}.h\"\nint main(void) {{\n  float x[{inputs}];\n  for (;;) {{\n    for (int i = 0; i < {inputs}; i++) if (scanf(\"%f\", &x[i]) != 1) return 0;\n    {call}\n  }}\n}}\n"
    );
    fs::write(dir.join("driver.c"), driver).expect("write driver");
    let exe = dir.join(format!("{name}.exe"));
    let out = Command::new(c_compiler())
        .current_dir(dir)
        .args([
            "-std=c99",
            "-Wall",
            "-Werror",
            "-O1",
            "-ffp-contract=off",
            "-I",
            ".",
        ])
        .arg("driver.c")
        .arg(format!("{name}.c"))
        .arg("-lm")
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run the C compiler");
    assert!(
        out.status.success(),
        "the emitted C compiles without warnings: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

fn run_exe(exe: &Path, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    use std::io::Write;
    let mut child = Command::new(exe)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("start the compiled block");
    let text: String = rows
        .iter()
        .map(|r| {
            r.iter()
                .map(|v| format!("{v}"))
                .collect::<Vec<_>>()
                .join(" ")
                + "\n"
        })
        .collect();
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(text.as_bytes())
        .expect("send rows");
    let out = child.wait_with_output().expect("compiled block ends");
    String::from_utf8(out.stdout)
        .expect("text output")
        .lines()
        .map(|l| {
            l.split_whitespace()
                .map(|c| c.parse::<f64>().expect("a number"))
                .collect()
        })
        .collect()
}

fn read_vectors(path: &Path, inputs: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let text = fs::read_to_string(path).expect("read test vectors");
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for line in text.lines().skip(1) {
        let cells: Vec<f64> = line
            .split(',')
            .map(|c| c.parse().expect("a number"))
            .collect();
        x.push(cells[..inputs].to_vec());
        y.push(cells[inputs..].to_vec());
    }
    (x, y)
}

/// Largest relative difference between the compiled C and the evaluator's
/// numbers in the test vector file; also checks the class and range columns.
fn c_matches_evaluator(dir: &Path, j: &Value) -> f64 {
    let name = j["block_name"].as_str().expect("block name");
    let inputs = j["inputs"].as_array().expect("inputs").len();
    let classes = !j["classes"].as_array().expect("classes").is_empty();
    let exe = compile_c(dir, name, inputs, classes);
    let (x, expected) = read_vectors(&dir.join(format!("{name}.testvectors.csv")), inputs);
    assert_eq!(x.len(), 50, "fifty test vectors");
    let got = run_exe(&exe, &x);
    assert_eq!(got.len(), expected.len());
    let mut worst = 0.0f64;
    for (g, e) in got.iter().zip(&expected) {
        assert_eq!(g.len(), e.len());
        for (k, (a, b)) in g.iter().zip(e).enumerate() {
            let is_flag_or_class = classes && k == 0 || k == g.len() - 1;
            if is_flag_or_class {
                assert_eq!(a, b, "class and range flag agree");
            } else {
                worst = worst.max((a - b).abs() / b.abs().max(1.0));
            }
        }
    }
    worst
}

fn st_verify(dir: &Path, j: &Value) -> Output {
    let name = j["block_name"].as_str().expect("block name");
    run(
        dir,
        &[
            "verify",
            &format!("{name}.st"),
            &format!("{name}.testvectors.csv"),
        ],
    )
}

// ------------------------------------------------------------------ the demo

#[test]
fn demo_finds_the_planted_truth() {
    let dir = scratch("demo");
    let out = run(&dir, &["demo", "--no-open", "--json"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "the model beats the naive guess: {}",
        stderr(&out)
    );
    let j = json_of(&out);
    assert!(dir.join("fit2st-demo.csv").exists());
    assert!(dir.join("fit2st-demo.fit2st.html").exists() || out.status.success());

    assert_eq!(j["task"], "regression");
    assert_eq!(j["target"], "moisture_pct");
    let r2 = f(&j["score"]["r2"]);
    assert!(r2 > 0.9, "R2 {r2} on hold-out data");
    assert!(
        f(&j["score"]["rmse"]) < f(&j["score"]["baseline_rmse"]) / 3.0,
        "far better than the average"
    );
    assert_eq!(j["beats_baseline"], true);

    // The noise column carries nothing and ranks last; the top input is a planted driver.
    let inputs = j["inputs"].as_array().expect("inputs");
    assert_eq!(inputs.len(), 6);
    assert_eq!(inputs[5]["name"], "sensor_noise");
    assert!(
        f(&inputs[5]["importance"]) < 0.01 * f(&inputs[0]["importance"]),
        "{inputs:?}"
    );
    assert!(["outlet_temp_c", "humidity_pct"].contains(&inputs[0]["name"].as_str().unwrap()));

    // The quality column is text and is not an input.
    assert!(j["columns_not_used"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "quality"));
    assert_eq!(j["rows"]["holdout"], 600);
    assert_eq!(
        j["model"]["kind"], "mlp",
        "the nonlinear demo needs the network"
    );

    // Every candidate was scored and named.
    assert_eq!(j["candidates"].as_array().unwrap().len(), 4);
    assert!(j["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .all(|c| c["status"] == "scored"));

    // The proof: Structured Text in the interpreter, the C compiled and run.
    let eq = &j["equivalence"];
    assert_eq!(eq["passed"], true);
    assert_eq!(eq["rows"], 600);
    assert!(f(&eq["max_relative_difference"]) < 1e-5);
    let v = st_verify(&dir, &j);
    assert_eq!(
        v.status.code(),
        Some(0),
        "verify: {}{}",
        String::from_utf8_lossy(&v.stdout),
        stderr(&v)
    );
    let worst = c_matches_evaluator(&dir, &j);
    assert!(
        worst < 1e-5,
        "compiled C differs from the evaluator by {worst}"
    );
}

#[test]
fn out_of_range_input_clears_in_range_in_c_and_in_structured_text() {
    let dir = scratch("range");
    demo(&dir);
    let (_, j) = fit(&dir, &["--target", "moisture_pct", "--model", "linear"]);
    let name = j["block_name"].as_str().unwrap().to_string();
    let n = j["inputs"].as_array().unwrap().len();
    let (x, _) = read_vectors(&dir.join(format!("{name}.testvectors.csv")), n);
    let mut far = x[0].clone();
    far[0] += 1.0e4;
    let exe = compile_c(&dir, &name, n, false);
    let got = run_exe(&exe, &[x[0].clone(), far.clone()]);
    assert_eq!(got[0][1], 1.0, "inside the range");
    assert_eq!(got[1][1], 0.0, "outside the range");
    // The same row through the Structured Text agrees with the C.
    let mut csv = j["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["ident"].as_str().unwrap().to_string())
        .collect::<Vec<_>>()
        .join(",");
    csv.push_str(",out,InRange\n");
    for (row, g) in [(&x[0], &got[0]), (&far, &got[1])] {
        let cells: Vec<String> = row.iter().map(|v| format!("{v}")).collect();
        csv.push_str(&format!("{},{},{}\n", cells.join(","), g[0], g[1]));
    }
    fs::write(dir.join("far.csv"), csv).unwrap();
    let v = run(&dir, &["verify", &format!("{name}.st"), "far.csv"]);
    assert_eq!(
        v.status.code(),
        Some(0),
        "{}{}",
        String::from_utf8_lossy(&v.stdout),
        stderr(&v)
    );
}

#[test]
fn every_model_type_and_dialect_is_equivalent() {
    let dir = scratch("matrix");
    demo(&dir);
    for model in ["linear", "tree", "boost", "mlp"] {
        for dialect in ["iec", "scl"] {
            let (out, j) = fit(
                &dir,
                &[
                    "--target",
                    "moisture_pct",
                    "--model",
                    model,
                    "--dialect",
                    dialect,
                ],
            );
            assert!(
                out.status.code().is_some_and(|c| c <= 1),
                "{model} {dialect}: {}",
                stderr(&out)
            );
            assert_eq!(j["model"]["kind"], model);
            assert_eq!(j["equivalence"]["passed"], true, "{model} {dialect}");
            assert_eq!(j["equivalence"]["dialect"], dialect);
            let v = st_verify(&dir, &j);
            assert_eq!(
                v.status.code(),
                Some(0),
                "{model} {dialect}: {}{}",
                String::from_utf8_lossy(&v.stdout),
                stderr(&v)
            );
            let worst = c_matches_evaluator(&dir, &j);
            assert!(worst < 1e-5, "{model} {dialect}: C differs by {worst}");
            let st =
                fs::read_to_string(dir.join(format!("{}.st", j["block_name"].as_str().unwrap())))
                    .unwrap();
            assert_eq!(
                st.contains("#InRange"),
                dialect == "scl",
                "SCL prefixes locals with #"
            );
            assert!(st.contains("END_FUNCTION_BLOCK"));
            assert!(st.lines().all(|l| l.len() <= 200), "short lines");
        }
    }
}

#[test]
fn classification_of_the_demo_labels_matches_in_c_and_structured_text() {
    let dir = scratch("classes");
    demo(&dir);
    for model in ["auto", "linear", "tree", "boost", "mlp"] {
        let (out, j) = fit(
            &dir,
            &[
                "--target",
                "quality",
                "--drop",
                "moisture_pct",
                "--model",
                model,
            ],
        );
        assert!(
            out.status.code().is_some_and(|c| c <= 1),
            "{model}: {}",
            stderr(&out)
        );
        assert_eq!(j["task"], "classification");
        assert_eq!(j["classes"], serde_json::json!(["ok", "wet"]));
        assert!(
            f(&j["score"]["accuracy"]) > f(&j["score"]["baseline_accuracy"]),
            "{model} beats the common class"
        );
        assert_eq!(j["equivalence"]["passed"], true);
        let v = st_verify(&dir, &j);
        assert_eq!(
            v.status.code(),
            Some(0),
            "{model}: {}",
            String::from_utf8_lossy(&v.stdout)
        );
        assert!(c_matches_evaluator(&dir, &j) < 1e-5);
    }
}

/// Three classes along the first input, with the second input as noise.
fn write_three_classes(dir: &Path) {
    let mut seed = 12345u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f64) / f64::from(1u32 << 31)
    };
    let mut text = String::from("a,b,state\n");
    for _ in 0..600 {
        let (a, b) = (next() * 10.0, next() * 10.0);
        let state = if a < 3.3 {
            "low"
        } else if a < 6.6 {
            "mid"
        } else {
            "high"
        };
        text.push_str(&format!("{a:.3},{b:.3},{state}\n"));
    }
    fs::write(dir.join("three.csv"), text).unwrap();
}

#[test]
fn three_classes_are_learned_and_proved() {
    let dir = scratch("three");
    write_three_classes(&dir);
    for model in ["auto", "tree", "linear"] {
        let out = run(
            &dir,
            &[
                "three.csv",
                "--target",
                "state",
                "--model",
                model,
                "--json",
                "--no-open",
            ],
        );
        assert!(
            out.status.code().is_some_and(|c| c <= 1),
            "{model}: {}",
            stderr(&out)
        );
        let j = json_of(&out);
        assert_eq!(j["classes"], serde_json::json!(["high", "low", "mid"]));
        let acc = f(&j["score"]["accuracy"]);
        if model != "linear" {
            assert!(acc > 0.9, "{model} accuracy {acc}");
        }
        assert!(acc > f(&j["score"]["baseline_accuracy"]));
        assert_eq!(j["equivalence"]["passed"], true);
        assert_eq!(st_verify(&dir, &j).status.code(), Some(0));
        assert!(c_matches_evaluator(&dir, &j) < 1e-5);
    }
}

// -------------------------------------------------------------- the details

#[test]
fn json_is_valid_and_identical_between_runs() {
    let dir = scratch("twice");
    let a = run(&dir, &["demo", "--no-open", "--json"]);
    let b = run(&dir, &["demo", "--no-open", "--json"]);
    assert_eq!(a.status.code(), b.status.code());
    assert!(!a.stdout.is_empty());
    assert_eq!(a.stdout, b.stdout, "byte-identical JSON");
    let j = json_of(&a);
    for key in [
        "tool",
        "version",
        "sha256",
        "rows",
        "inputs",
        "model",
        "score",
        "equivalence",
        "verdict",
        "files",
    ] {
        assert!(j.get(key).is_some(), "{key} present");
    }
}

#[test]
fn version_and_help_are_plain() {
    let dir = scratch("version");
    let v = run(&dir, &["--version"]);
    assert_eq!(v.status.code(), Some(0));
    let text = String::from_utf8_lossy(&v.stdout);
    assert!(
        text.contains("fit2st 0.1.0") && text.contains("Yunus Emre Vurgun & Fable 5.2"),
        "{text}"
    );
    let h = run(&dir, &["--help"]);
    assert_eq!(h.status.code(), Some(0));
    let text = String::from_utf8_lossy(&h.stdout);
    for word in [
        "--target",
        "--dialect",
        "--model",
        "demo",
        "verify",
        "qualified engineer",
        "Exit codes",
    ] {
        assert!(text.contains(word), "help mentions {word}");
    }
}

#[test]
fn bad_input_is_refused_with_a_plain_message() {
    let dir = scratch("bad");
    let write = |name: &str, bytes: &[u8]| fs::write(dir.join(name), bytes).unwrap();
    write("empty.csv", b"");
    write("header.csv", b"a,b,y\n");
    write("one.csv", b"a,b,y\n1,2,3\n");
    write(
        "binary.csv",
        &(0..4000u32)
            .map(|i| (i.wrapping_mul(7919) % 256) as u8)
            .collect::<Vec<u8>>(),
    );
    write("latin.csv", b"a,b,y\n1,2,3\n4,5,\xE9\n");
    let mut many = String::from("a,y\n");
    for i in 0..200 {
        many.push_str(&format!("{i},name{i}\n"));
    }
    write("many.csv", many.as_bytes());
    let mut good = String::from("a,b,y\n");
    for i in 0..100 {
        good.push_str(&format!("{i},{},{}\n", i % 7, i * 2));
    }
    write("good.csv", good.as_bytes());

    for (args, expect) in [
        (vec!["empty.csv", "--target", "y"], ""),
        (vec!["header.csv", "--target", "y"], ""),
        (vec!["one.csv", "--target", "y"], ""),
        (vec!["binary.csv", "--target", "y"], ""),
        (vec!["latin.csv", "--target", "y"], ""),
        (vec!["missing.csv", "--target", "y"], ""),
        (
            vec!["good.csv", "--target", "nothere"],
            "no column named \"nothere\"",
        ),
        (
            vec!["good.csv", "--target", "y", "--inputs", "zzz"],
            "\"zzz\"",
        ),
        (
            vec!["good.csv", "--target", "y", "--drop", "zzz"],
            "\"zzz\"",
        ),
        (vec!["good.csv", "--target", "y", "--ridge=-1"], "--ridge"),
        (
            vec!["good.csv", "--target", "y", "--name", "1bad"],
            "cannot be a block name",
        ),
        (vec!["good.csv"], "--target"),
        (vec!["many.csv", "--target", "y"], "different values"),
    ] {
        let out = run(&dir, &args);
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {err}");
        assert!(
            err.starts_with("fit2st:") || err.contains("error:"),
            "{args:?}: {err}"
        );
        assert!(
            err.contains(expect),
            "{args:?} should mention {expect}: {err}"
        );
        assert!(out.stdout.is_empty(), "nothing on stdout for {args:?}");
    }
    let verify = run(&dir, &["verify", "nothere.st"]);
    assert_eq!(verify.status.code(), Some(2));
    assert!(
        !dir.join("Estimate_y.st").exists(),
        "a refused run writes no code"
    );
}

/// Columns a, b = 2a + 1 (a copy of a), c, and a constant k; y depends on a and c.
fn write_degenerate(dir: &Path) {
    let mut seed = 99u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f64) / f64::from(1u32 << 31) * 10.0
    };
    let mut text = String::from("a,b,c,k,y\n");
    for _ in 0..200 {
        let (a, c) = ((next() * 100.0).round() / 100.0, next());
        text.push_str(&format!(
            "{a:.2},{:.2},{c:.3},5,{:.3}\n",
            2.0 * a + 1.0,
            a + 0.5 * c
        ));
    }
    fs::write(dir.join("degenerate.csv"), text).unwrap();
}

#[test]
fn a_copied_column_is_named_and_does_not_stop_the_other_models() {
    let dir = scratch("degenerate");
    write_degenerate(&dir);
    let out = run(
        &dir,
        &[
            "degenerate.csv",
            "--target",
            "y",
            "--model",
            "linear",
            "--ridge",
            "0",
            "--no-open",
        ],
    );
    assert_eq!(out.status.code(), Some(2));
    let err = stderr(&out);
    assert!(
        err.contains("\"a\"") && err.contains("\"b\"") && err.contains("ridge"),
        "{err}"
    );
    assert!(
        err.contains("\"k\"") || err.contains("never changes"),
        "the constant column is named too: {err}"
    );

    // Automatic choice with ridge 0: the linear candidate is unavailable and named; the rest run.
    let out = run(
        &dir,
        &[
            "degenerate.csv",
            "--target",
            "y",
            "--ridge",
            "0",
            "--json",
            "--no-open",
        ],
    );
    assert!(
        out.status.code().is_some_and(|c| c <= 1),
        "{}",
        stderr(&out)
    );
    let j = json_of(&out);
    let linear = &j["candidates"].as_array().unwrap()[0];
    assert_eq!(linear["model"], "linear");
    assert!(
        linear["status"]
            .as_str()
            .unwrap()
            .starts_with("unavailable"),
        "{linear}"
    );
    assert!(linear["score"].is_null());
    assert_ne!(j["model"]["kind"], "linear");
    assert_eq!(j["equivalence"]["passed"], true);

    // With the default ridge the fit works and the copy is reported as a note.
    let out = run(
        &dir,
        &[
            "degenerate.csv",
            "--target",
            "y",
            "--model",
            "linear",
            "--json",
            "--no-open",
        ],
    );
    assert!(
        out.status.code().is_some_and(|c| c <= 1),
        "{}",
        stderr(&out)
    );
    let notes: String = json_of(&out)["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        notes.contains("\"a\"") && notes.contains("\"b\""),
        "{notes}"
    );
    assert!(notes.contains("never changes"), "{notes}");
}

#[test]
fn files_are_named_after_the_block_and_the_report_is_written() {
    let dir = scratch("files");
    demo(&dir);
    let out = run(
        &dir,
        &[
            "fit2st-demo.csv",
            "--target",
            "moisture_pct",
            "--model",
            "linear",
            "--name",
            "Dryer_Moisture",
            "--no-open",
        ],
    );
    assert!(
        out.status.code().is_some_and(|c| c <= 1),
        "{}",
        stderr(&out)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("Proof:") && text.contains("Report:"),
        "{text}"
    );
    for ext in ["st", "c", "h", "model.json", "testvectors.csv"] {
        assert!(dir.join(format!("Dryer_Moisture.{ext}")).exists(), "{ext}");
    }
    let html = fs::read_to_string(dir.join("fit2st-demo.fit2st.html")).expect("report");
    assert!(
        html.contains("FUNCTION_BLOCK Dryer_Moisture")
            && html.contains("predicted against measured")
    );
}
