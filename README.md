# fit2st

fit2st learns a formula from a table of past measurements and writes it out as code that an ordinary machine controller can run.

In technical terms: it trains a small regression or classification model (a soft sensor) from a CSV and exports it as IEC 61131-3 Structured Text for a PLC, plus C.

Generated code must be reviewed and tested by a qualified engineer before it controls anything. It is not for safety functions. A model is only valid inside the range of the data it learned from, and every block fit2st writes has an `InRange` output that says when an input is outside that range.

## The problem, explained simply

A baker with thirty years at the oven can tell from colour and smell when the bread is done, without cutting a loaf open. Plants would like their machines to have that kind of judgment: to estimate something they cannot measure directly, such as the quality of a product, from the things they can measure, such as temperatures and flows. A computer can learn such a relationship from past data, which is called machine learning. The trouble is where to run the result. A machine is run by a PLC (a programmable logic controller, a small rugged computer), and getting a learned model into one usually needs paid add-ons that work with one brand only and that nobody on site can inspect. fit2st trains a small model from a spreadsheet-style file and writes it as plain Structured Text, the standard PLC language, using only arithmetic and IF statements. An engineer can read every line, paste it into any brand of controller, and check it against the numbers fit2st prints.

## What you get

![The fit2st report for the demo file](docs/report.png)

A single HTML page, readable offline, and five files next to your table.

- The band at the top is the verdict in one sentence: how large the typical error is on rows the model never saw, how that compares with always guessing the average, and whether the written code reproduces the model.
- The first finding gives the error in the unit of your target and plots predicted against measured values. For a class target it shows a table of right and wrong answers instead.
- The second finding ranks the inputs by how much the model leans on each one. An input at zero can be left out.
- Further down are the trained range of every input, the four model types side by side, a quoted piece of the Structured Text, the steps for loading the block into CODESYS, TwinCAT and TIA Portal, and what to do before the code goes near a machine.
- The files are `<Name>.st` (Structured Text), `<Name>.c` and `<Name>.h` (C99), `<Name>.model.json` and `<Name>.testvectors.csv` (50 rows of inputs and the answers the code must give).

## Try it in one minute

| System | How |
| --- | --- |
| Windows | Download the `.exe` from the [Releases page](https://github.com/yunusemrejr/fit2st/releases/latest) and double-click it. |
| macOS and Linux | `curl -fsSL https://raw.githubusercontent.com/yunusemrejr/fit2st/main/install.sh \| sh` |
| Windows, from a terminal | `irm https://raw.githubusercontent.com/yunusemrejr/fit2st/main/install.ps1 \| iex` |

The files are not code-signed. Windows SmartScreen shows "More info" and then "Run anyway". On macOS, a file downloaded through a browser may need `xattr -d com.apple.quarantine fit2st` before it will start.

Then run:

```
fit2st demo
```

The program writes `fit2st-demo.csv` into the current folder, learns from it, writes the code files and the report next to it, and opens the report. The file is a made-up dryer: 3,000 rows, one per minute, with the inlet and outlet temperature, the air flow, the feed rate, the ambient humidity, one column of pure noise (`sensor_noise`) and the moisture left in the product (`moisture_pct`) as the quantity to estimate. The moisture follows a known curve plus a little measurement noise, so the answer is planted and fit2st should find it:

- an estimate of the moisture with a typical error far below what guessing the average gives,
- the noise column last in the ranking and next to zero,
- the outlet temperature, the humidity and the feed rate as the inputs that matter most,
- Structured Text that gives the same numbers as the model.

The terminal prints this:

```
Wrote /home/you/demo/fit2st-demo.csv
The model (small neural network) estimates "moisture_pct" on the 600 hold-out rows with R2 0.97: a typical error of 0.212, against 1.355 for always guessing the training average.

Rows: 3000 read, 3000 used (2400 to train, 600 to check), 6 inputs
Model: mlp. The small neural network had the best validation score (0.973).
Hold-out: R2 0.971, RMSE 0.2119 (guessing the average: 1.3555)
Inputs, most important first:
  outlet_temp_c             0.8950   63.62 to 91.46
  humidity_pct              0.5763   15.1 to 97.1
  feed_rate_kgh             0.3194   28.15 to 90.74
  air_flow_m3h              0.1337   669 to 1306.6
  inlet_temp_c              0.0353   141.26 to 197.05
  sensor_noise             -0.0007   -3.466 to 3.708
Proof: the written Structured Text (iec) reproduces the evaluator on 600 rows, largest relative difference 3.53e-7 (limit 1e-5): pass
Files: /home/you/demo/Estimate_moisture_pct.st, /home/you/demo/Estimate_moisture_pct.c, /home/you/demo/Estimate_moisture_pct.h, /home/you/demo/Estimate_moisture_pct.model.json, /home/you/demo/Estimate_moisture_pct.testvectors.csv
Report: /home/you/demo/fit2st-demo.fit2st.html
```

The estimate is off by 0.21 percentage points of moisture on typical rows it never saw; guessing the average would be off by 1.36. The inlet temperature ranks low although it feeds the moisture in the made-up dryer, because it acts through the outlet temperature, which is already an input. The file also holds a `quality` column ("wet" or "ok"); `fit2st fit2st-demo.csv --target quality --drop moisture_pct` learns that instead and reaches 95.8 percent right against 74.3 percent for always answering "ok".

## Use it on your own data

fit2st needs a table of past observations in time order, one row per observation, as a CSV file. Export it from your historian, your SCADA or a PLC data log. One column holds the quantity you want to estimate (the target). The other numeric columns are the inputs, which must be values the controller can read at run time. A column named `time`, `timestamp` or similar is recognised and not used as an input. Rows with a missing value are dropped and counted. The file must already be in time order: fit2st does not sort it.

```
timestamp,inlet_temp_c,outlet_temp_c,air_flow_m3h,feed_rate_kgh,humidity_pct,moisture_pct
2026-03-02 06:00:00,168.52,77.41,1004.2,58.31,52.1,4.812
2026-03-02 06:01:00,171.07,78.20,987.9,61.10,55.7,4.455
```

Then run it on the file, or drag the file onto the program:

```
fit2st dryer.csv --target moisture_pct
```

The report is written next to the input as `dryer.fit2st.html` and opened in the browser, and the code files are written beside it. Run `fit2st` with no arguments and a window asks for the file.

| Option | What it does |
| --- | --- |
| `--target COLUMN` | The column to estimate. Required. |
| `--inputs a,b,c` | Use only these columns as inputs. |
| `--drop x,y` | Leave these columns out of the inputs. |
| `--model auto\|linear\|tree\|boost\|mlp` | Model type. `auto` (the default) tries all four and keeps the simplest that is nearly as good as the best. |
| `--name Block_Name` | Name of the function block and of the files. |
| `--dialect iec\|scl` | `iec` (default) for CODESYS, TwinCAT and OpenPLC; `scl` for Siemens TIA Portal. |
| `--ridge NUMBER` | Penalty of the linear model, 1 by default. |
| `--out report.html` | Writes the report there instead of next to the input. |
| `--json` | Prints the result as JSON and nothing else, for scripts. |
| `--no-open` | Does not open the browser. |

If the target is text, or a number with at most 8 different values, fit2st chooses a class instead of estimating a number. To check a block you have already written, run `fit2st verify Block.st Block.testvectors.csv`.

The exit code tells a script what happened: 0 means it ran and the model beats the naive guess, 1 means it ran and does not beat it, 2 means it could not run (a missing file, a bad column name, too little data).

How much data is enough? At least 60 complete rows are required, and a few hundred or more are better. At most 50 input columns are accepted.

## How to read the result

- **The verdict band.** It says what the model can do on the 20 percent of rows it never saw, and that the code reproduces the model. An amber band means the model is no better than guessing the average and the code should not be used.
- **Typical error (RMSE).** The size of a miss, in the unit of the target. Compare it with the error of guessing the average, which is printed beside it. The median, the nine-in-ten value and the worst row show whether a few rows carry most of the error.
- **R2.** The share of the variation that the model explains: 1 is perfect, 0 is no better than the average.
- **Input ranking.** Each input was shuffled in turn and the model scored again; the bar is how much the error grew. A bar near zero means the model does not use that input.
- **Valid range of each input.** The block sets `InRange` to FALSE when any input leaves these ranges. The last column counts hold-out rows that were already outside them.
- **Model types compared.** Linear, decision tree, boosted trees and neural network, each scored by cross-validation inside the training rows. The simplest within one standard error of the best is kept.
- **The code.** The first lines of the Structured Text, the proof result, and what to do before use.

What to do next: read the `.st` file, load it into a test controller or a simulator, feed it the rows of `<Name>.testvectors.csv` and compare the outputs, then watch its estimates against real measurements taken after the training data before any machine depends on it.

## How it works

1. The table is read, the target and the inputs are chosen, and rows with missing values are dropped. A text target or one with at most 8 distinct values means classification.
2. The first 80 percent of the rows (in file order) train the model and the last 20 percent are kept aside to score it. Plant data change over time, so a shuffled split would flatter the model.
3. Four model types are trained: a ridge linear (or logistic) model, a decision tree of at most 6 levels, up to 60 small boosted trees, and a neural network with 8 hidden units. All of it runs in C++ with a fixed seed.
4. With `auto`, each type is scored in four blocks inside the training rows, and the simplest type within one standard error of the best is kept.
5. The chosen model is turned into one small program of sums and IF statements, and that one description is printed as Structured Text in two dialects and as C99.
6. A C routine in single precision evaluates the model. It produces the numbers in the report and the 50 test vectors.
7. The tool reads the written Structured Text back with its own interpreter, runs it on every hold-out row, and refuses to write anything if it differs from the evaluator by more than 1e-5.
8. Each input is shuffled five times on the hold-out rows to rank how much the model uses it.

The exact rules, constants and published methods are in [docs/how-it-works.md](docs/how-it-works.md).

## What it cannot do

- It does not know your process. A model learned from last winter's data can be confidently wrong in summer. Outside the trained range `InRange` turns FALSE, but inside the ranges the model can still be wrong for a combination of inputs it never saw, for example a high feed rate together with a high outlet temperature when the data only held them apart.
- It cannot see a change of equipment. After a sensor is replaced or recalibrated, a pump is overhauled or the raw material changes, the block keeps answering with `InRange` TRUE and the answers can be wrong. Retrain and test again.
- A decision tree or boosted trees do not extrapolate: outside the range they hold the value of their outermost leaf. A linear model carries on in a straight line and a neural network flattens out. None of them is right beyond the data.
- A class model can look good and still miss what matters. If 2 percent of the rows are faults, always answering "ok" is right 98 percent of the time. Look at the table of right and wrong answers, not only at the percentage.
- A numeric target with at most 8 different values (a grade from 1 to 5, a few setpoint steps) is treated as classes. fit2st will name a class and will not interpolate between them.
- The file must be in time order. fit2st splits by row position and does not sort, so a file sorted by value or shuffled would score a model on rows that look like the ones it learned from.
- A block is limited to 1,000 tree nodes and 3,000 lines of text so that it stays readable. With `auto`, a model type that is too large is skipped; with `--model tree` or `--model boost` it is an error. At most 50 inputs are accepted.
- The block does not look at signal quality bits. A frozen or bad sensor that still shows a number inside the range is accepted as it is.
- All arithmetic in the code is 32-bit REAL. An input with a very large value and tiny changes (a counter, a time in seconds) loses precision there; scale such an input before training.
- Estimates that a control loop acts on change the process they estimate. A model learned from data recorded without the loop can be wrong once the loop uses it.
- Generated code must be reviewed and tested by a qualified engineer before it controls anything, and it is not for safety functions.

## Can I trust it?

- It runs offline and sends nothing anywhere. It reads the file you give it and writes the report and the code files next to it.
- It never writes to plant equipment. It has no way to connect to a controller.
- The same table gives the same model and the same files. The seed is fixed, and a test compares two runs of the `--json` output byte for byte. The HTML report differs only in the "Generated" time.
- Release files carry SHA-256 checksums and build provenance.
- The code is small enough to read: a Rust application in `src/`, a C kernel in `core/` (the evaluator, no memory allocation) and C++ learning code in `ml/`.
- What the proof covers. Every export is checked before it is written. The Structured Text is read back by the interpreter inside fit2st and run on all hold-out rows; it must match the evaluator within a relative difference of 1e-5 (the demo shows 3.5e-7), and the in-range flag must agree. The generated C is compiled and run against the test vectors in the test suite. `fit2st verify` repeats the Structured Text check on any exported block.
- What the proof does not cover. The Structured Text is not run on a real PLC and no vendor compiler has seen it: CODESYS, TwinCAT, TIA Portal and OpenPLC have not been tried. The interpreter checks that the text computes what the evaluator computes, not that your controller accepts the syntax or has the same floating point rounding. The C is compiled with the C compiler on the test machine, not with a vendor toolchain.
- Tests include the demo with its planted answer (R2 above 0.9, better than the baseline, the noise column last), all four model types in both dialects, a three-class case, an input outside its range, a copied column, bad inputs (a text target with many labels, too little data, an empty file), and a memory-safety run of the C and C++ code under AddressSanitizer and UndefinedBehaviorSanitizer.
- Not tested: real recordings from a plant, and any real controller. Reports of wrong results are welcome as issues, ideally with a small file that shows the problem.

## Other tools that are close

- **Vendor machine-learning add-ons.** Beckhoff's TwinCAT Machine Learning add-on is an example: it runs a trained model on the TwinCAT runtime of Beckhoff controllers and is a paid function. fit2st writes plain Structured Text for any controller that does REAL arithmetic, with nothing to license and every line readable. It trains four small model types and has no vendor support behind it.
- **[scikit-learn](https://scikit-learn.org)** trains a wide range of models in Python. fit2st trains four small ones and, unlike it, writes the model as controller code and checks that the code gives the same numbers.
- **[m2cgen](https://github.com/BayesWitnesses/m2cgen)** turns a trained scikit-learn model into plain code in languages such as C, Java and Python. It does not train or score the model and does not write Structured Text.
- **[emlearn](https://github.com/emlearn/emlearn)** converts trained models to C for microcontrollers. fit2st also writes C, and adds Structured Text for PLCs, a range flag and the equivalence check.

## Build from source

You need Rust 1.82 or newer and a C and a C++ compiler.

```
git clone https://github.com/yunusemrejr/fit2st
cd fit2st
cargo build --release
```

The program is `target/release/fit2st`. `cargo test` runs the tests, and `ci/sanitize.sh` runs the memory-safety check.

## The family

- [tripsleuth](https://github.com/yunusemrejr/tripsleuth): after a shutdown, shows which measurements went wrong first.
- [stepdrift](https://github.com/yunusemrejr/stepdrift): finds the step of a machine cycle that is getting slower.
- [swingtune](https://github.com/yunusemrejr/swingtune): recommends how much detail a data archive can leave out for each signal.
- [cyclejitter](https://github.com/yunusemrejr/cyclejitter): checks from a network recording whether devices talk on time.
- [stopsift](https://github.com/yunusemrejr/stopsift): counts running time, cycles and short stops from one signal.
- [taggrammar](https://github.com/yunusemrejr/taggrammar): finds misspelt signal names and matches old names to new ones.
- [trialscout](https://github.com/yunusemrejr/trialscout): suggests the next machine settings to try.
- [tagtwins](https://github.com/yunusemrejr/tagtwins): finds differently named signals that show the same sensor.
- [clockmend](https://github.com/yunusemrejr/clockmend): puts two recordings with disagreeing clocks on one clock.

All ten share one small library, [plantbench](https://github.com/yunusemrejr/plantbench): the file reader, the numerics and the report pages.

## Licence and credits

MIT. Do what you want with it. Made by Yunus Emre Vurgun & Fable 5.2.
