//! Command line of fit2st.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// Which model type to train.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ModelChoice {
    /// Try all four and keep the simplest that is nearly as good as the best.
    Auto,
    /// Straight-line formula (ridge linear or logistic regression).
    Linear,
    /// One decision tree of at most six levels.
    Tree,
    /// Up to 60 small decision trees added together.
    Boost,
    /// A small neural network with eight hidden units.
    Mlp,
}

/// The Structured Text flavour to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Dialect {
    /// IEC 61131-3 text for CODESYS, TwinCAT and OpenPLC.
    Iec,
    /// Siemens TIA Portal SCL source.
    Scl,
}

/// Learn a formula from past measurements and write it as controller code.
///
/// The file is a table with one row per past observation: the measurements a
/// controller can read, and one column with the quantity to estimate (the
/// target). fit2st trains a small model on the first 80 percent of the rows,
/// checks it on the last 20 percent, and writes it as Structured Text and C.
#[derive(Parser, Debug)]
#[command(
    name = "fit2st",
    version = concat!(env!("CARGO_PKG_VERSION"), "\nYunus Emre Vurgun & Fable 5.2"),
    after_help = "EXAMPLES:\n  fit2st dryer.csv --target moisture         learn moisture from the other columns\n  fit2st dryer.csv --target quality --drop moisture --model tree\n  fit2st dryer.csv --target moisture --dialect scl --name Dryer_Moisture\n  fit2st demo                                 make a sample file with a known answer and fit it\n  fit2st verify Block.st Block.testvectors.csv   run exported Structured Text against its test vectors\n\nWith no arguments a window prompt asks you to drag a file in.\nExit codes: 0 ran, the model beats the naive guess; 1 ran, it does not; 2 could not run.\nGenerated code must be reviewed and tested by a qualified engineer before it\ncontrols anything. It is not for safety functions."
)]
pub struct Cli {
    /// The table to learn from (CSV), `demo` to write and fit a sample, or
    /// `verify` to check an exported block against its test vectors.
    pub input: Option<String>,

    /// With `verify`: the Structured Text file, then the test vector CSV.
    #[arg(value_name = "FILE")]
    pub verify_files: Vec<PathBuf>,

    /// The column to estimate (required unless the file is the demo).
    #[arg(long, value_name = "COLUMN")]
    pub target: Option<String>,

    /// Use only these columns as inputs, comma separated.
    #[arg(long, value_name = "A,B,C", value_delimiter = ',')]
    pub inputs: Vec<String>,

    /// Leave these columns out of the inputs, comma separated.
    #[arg(long, value_name = "X,Y", value_delimiter = ',')]
    pub drop: Vec<String>,

    /// Model type to train.
    #[arg(long, value_enum, default_value = "auto")]
    pub model: ModelChoice,

    /// Name of the function block and of the exported files.
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,

    /// Structured Text flavour: iec (default) or scl (Siemens TIA Portal).
    #[arg(long, value_enum, default_value = "iec")]
    pub dialect: Dialect,

    /// Penalty of the linear model, 0 or more (default 1). With 0, constant or
    /// duplicate inputs make the linear model unavailable.
    #[arg(long, value_name = "NUMBER", default_value_t = 1.0)]
    pub ridge: f64,

    /// Where to write the HTML report (default: next to the input file).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Print the results as JSON on standard output and nothing else.
    #[arg(long)]
    pub json: bool,

    /// Do not open the report in the browser.
    #[arg(long)]
    pub no_open: bool,
}
