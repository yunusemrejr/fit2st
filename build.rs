use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo supplies CARGO_MANIFEST_DIR"),
    );
    let mut include = vec![manifest.join("core"), manifest.join("ml")];
    if let Some(extra) = std::env::var_os("DEP_PLANTBENCH_INCLUDE") {
        include.push(PathBuf::from(extra));
    }

    // The trainers call the evaluator, so their library is linked first.
    let mut ml = cc::Build::new();
    ml.cpp(true)
        .file("ml/fit2st_ml.cpp")
        .warnings(true)
        .extra_warnings(true)
        .std("c++17")
        .flag_if_supported("-ffp-contract=off");
    for dir in &include {
        ml.include(dir);
    }
    ml.compile("fit2st_ml");

    // Single-precision results must be the same on every machine, so the
    // compiler is not allowed to fuse a multiply and an add into one step.
    let mut core = cc::Build::new();
    core.file("core/fit2st_core.c")
        .warnings(true)
        .extra_warnings(true)
        .flag_if_supported("-std=c99")
        .flag_if_supported("-ffp-contract=off");
    for dir in &include {
        core.include(dir);
    }
    core.compile("fit2st_core");

    println!("cargo:rerun-if-changed=core/fit2st_core.c");
    println!("cargo:rerun-if-changed=core/fit2st_core.h");
    println!("cargo:rerun-if-changed=ml/fit2st_ml.cpp");
    println!("cargo:rerun-if-changed=ml/fit2st_ml.h");
}
