# How fit2st works

Credit: Yunus Emre Vurgun & Fable 5.2. Licence: MIT.

This page has three parts. Part 1 is for anyone, with no technical background.
Part 2 is the exact method, step by step, each step first in plain words and
then as a rule with its constants. Part 3 lists the limits and the published
work the methods come from.

Generated code must be reviewed and tested by a qualified engineer before it
controls anything. It is not for safety functions.

---

## Part 1. The idea in plain words

### The problem

A plant wants a controller to know something it cannot measure directly, such
as the moisture left in a dried product, from things it can measure, such as
temperatures, flows and feed rate. Plants have years of past rows in which both
the measurements and the answer are known (the answer came from a laboratory
sample, or from an instrument that is not installed on every line). A computer
can learn the link between them from those rows. That is machine learning, and
the learned link is called a **model**. An estimate of this kind is a **soft
sensor**.

The difficulty is the last step. A controller (a PLC) usually cannot run a
machine-learning library. Vendor add-ons exist, but they work for one brand and
hide what they compute.

### What fit2st does, in six steps

1. **Reads the table** and decides which column is the answer (the target) and
   which columns are the inputs.
2. **Keeps the newest fifth of the rows aside.** The model learns from the
   older 80 percent and is tested on the newest 20 percent, which it has never
   seen, because the future is what it will have to estimate.
3. **Trains four kinds of model** (a straight-line formula, a decision tree, a
   group of small trees and a small neural network) and keeps the simplest one
   that is nearly as good as the best.
4. **Writes the model as plain controller code**, a function block made of
   sums, products and IF statements, in two dialects of Structured Text, and in
   C. Nothing else is needed to run it.
5. **Proves that the code gives the same numbers.** The tool reads the code it
   has just written with its own interpreter, runs it on every test row, and
   compares the answers with those of the model itself. If they differ by more
   than a tiny amount, it writes nothing.
6. **Ranks the inputs and writes the report**: how large the error is in the
   target's own unit, compared with simply guessing the average, and which
   input the model leans on.

A comparison: it is like a new employee who watches the experienced operator
for a year, writes down the rules that predict what the operator would decide,
and hands you the rules on a sheet of paper that anyone can check. The sheet
is only good for situations like those the employee watched. That is why the
block also says when an input is outside everything it has seen.

---

## Part 2. The exact method

The source files are `src/data.rs` (reading), `ml/fit2st_ml.cpp` (training),
`core/fit2st_core.c` (the evaluator), `src/analyze.rs` (scores, importance and
the pipeline), `src/program.rs` (the model as a small program), `src/emit.rs`
(the writers), `src/stcheck.rs` and `src/verify.rs` (the proof) and
`src/render.rs` (the report).

### 1. Reading and choosing columns

*In plain words.* Every column that holds numbers becomes an input unless you
say otherwise. Columns that are times, or text, are set aside and listed in the
report with the reason. Rows with a gap are dropped.

*Rules.*

- The table is read with the shared plantbench reader. `--target COLUMN` is
  required. `--inputs a,b,c` limits the inputs, `--drop x,y` removes columns.
- A column named `time`, `timestamp`, `datetime`, `date`, `zeit`, `datum`,
  `tarih` or `zaman`, or ending in `_timestamp`, or whose values parse as
  timestamps, is not an input.
- A cell that is empty, `NA`, `N/A`, `na`, `n/a`, `null`, `NULL`, `nan`, `NaN`
  or `-` is missing. A row with a missing target or input, a value that is not
  a number, or a value that does not fit in a 32-bit float is dropped, and the
  number dropped is reported.
- At least 60 complete rows are required (`MIN_ROWS`) and at most 50 inputs
  (`MAX_INPUTS`). Beyond 50, you are asked to choose some with `--inputs`.
- The learner itself needs at least 40 rows.

### 2. Regression or classes: the 8-distinct-values rule

*In plain words.* If the answer is a number that varies widely, the tool
estimates the number. If the answer is a label, or a number that takes only a
handful of values, the tool chooses a class.

*Rules.* A text target is a class target if it has at most 8 different values;
with more, the run stops with an error that says how many different values it
found. A numeric target with at most 8 distinct values (`MAX_CLASSES`) is also
a class target, and its distinct values, sorted, are the class labels. Every
other numeric target is a regression target. A class target with more than 8
values is never guessed at, and a numeric target with few values is never
interpolated.

### 3. The hold-out split

*In plain words.* Plant data change over time, and neighbouring rows look
alike. If the test rows were picked at random, each would have a near twin in
the learning rows, and the score would be too kind. So the split follows the
order of the file.

*Rules.* With `n` complete rows, the first `floor(n * 8 / 10)` rows train and
the rest (the hold-out) score. fit2st does not sort the file; it must be in time
order. Every score in the report and in the terminal is computed on the
hold-out rows, on the answers of the single-precision evaluator that will run
on the device (not on those of the double-precision trainer).

Baselines: for a number, the mean of the training targets; for classes, the
most common training class. A model "beats the baseline" when its hold-out RMSE
is below that of the mean, or its hold-out accuracy is above that of always
answering the common class. That decides the verdict colour and exit code 0 or
1.

### 4. The four models

All four are trained in C++ (`ml/`) on inputs that are standardised inside the
trainer; the standardisation is folded into the exported weights, so the
exported code works on raw inputs. A seeded generator (seed 1) is the only
source of randomness.

**Linear.** *Plain words:* a weighted sum of the inputs plus a constant, the
formula of a straight line in many dimensions. *Rule:* ridge regression, the
least squares fit with a penalty (default 1, `--ridge`) on the sum of squared
weights; the intercept is not penalised. For classes, logistic regression
fitted by iteratively reweighted least squares, at most 50 iterations,
tolerance 1e-8; it reports an error if it does not converge. Inputs that are
constant, duplicated, or a combination of others are detected (1 minus R2
below 1e-10, or correlation above 1 - 1e-9) and named in the report; with
`--ridge 0` such a column makes the linear model unavailable, and the other
models are still trained. *Limit:* it cannot bend; a relationship like the
exponential in the demo is only approximated.

**Decision tree.** *Plain words:* a chain of yes/no questions about single
inputs, ending in a stored answer. *Rule:* CART. Each split is the one that
reduces the sum of squared errors most (for 0/1 classes this is the Gini
criterion). Depth at most 6, so at most 64 leaves; every leaf holds at least
1 percent of the training rows (rounded up). A regression leaf stores the mean,
a class leaf the smoothed log-odds. A node goes left when the input is less
than or equal to the threshold. *Limit:* the answer moves in steps, and outside
the training range it stays at the value of the outermost leaf.

**Boosted trees.** *Plain words:* many small trees, each correcting what the
previous ones got wrong, added together. *Rule:* gradient boosting. The start
is the mean (or the smoothed log-odds); then at most 60 trees of depth 3, each
fitted to the remaining error and added with shrinkage 0.1. For classes the
gradient and the Hessian of the log-loss are used. The last fifth of the rows it
is given is held back; training stops after 10 rounds without improvement there
and keeps the best round. Those held-back rows are not used to refit.
*Limit:* up to 60 x 8 = 480 leaves; the code is long, and the answer moves in
steps.

**Small neural network.** *Plain words:* eight small formulas, each squashed
between -1 and 1, whose results are added up. *Rule:* one hidden layer of 8
tanh units and a linear output, trained with full-batch Adam (learning rate
0.01, beta 0.9 and 0.999, epsilon 1e-8), at most 1000 epochs, stopping after 50
without improvement on a validation slice (the last fifth of the rows it is
given) and keeping the best weights. A regression target is standardised during
training and converted back. *Limit:* the answer flattens outside the range; the
exported block needs `EXP` (see 8).

For more than 2 classes, one binary model per class is trained (one against the
rest), the node limit of section 7 is shared equally among them, and automatic
selection runs separately per class.

### 5. Choosing the best model

*In plain words.* Every kind of model is tried in a fair test, and the simplest
kind that is nearly as good as the best is kept, because simple code is easier
to read and to trust.

*Rules.* With `--model auto` (the default) the training rows are cut into four
contiguous blocks; each kind is fitted on three and scored on the fourth, for
every block. R2 is the score for numbers and accuracy for classes. The best kind
is the one with the highest mean score. The chosen kind is the simplest, in the
order linear, tree, boost, neural network, whose mean is within one standard
error of the best mean (the sample standard deviation of the four scores divided by 2, the square root of 4). The
final model is fitted on all training rows. A kind that fails, is singular or is
larger than the node limit is shown in the report with its status and skipped.
This is not forward-only validation: a later block can help predict an earlier
one. The honest test is the hold-out, which this selection never sees.
With `--model linear|tree|boost|mlp` that kind is trained directly, and a model
over the size limit is an error.

### 6. Input importance

*In plain words.* To learn how much the model uses an input, scramble that input
only (shuffle its values among the hold-out rows) and see how much worse the
answers get. A useless input costs nothing.

*Rules.* Permutation importance on the hold-out rows: for each input, five
shuffles with a seeded generator (seed 1000 plus the input's position); the
importance is the mean over the five of the shuffled error minus the unshuffled
error. The error is the RMSE in the target's unit for numbers and the share of
wrong answers for classes. Values can be slightly negative for an input that
does not matter. An input that is a near copy of another shares its importance
with it and each looks less important than the pair.

### 7. The record of the training range and the node limit

*In plain words.* The model has only seen the values in the table. The block
therefore carries the smallest and largest value of every input and raises a
flag when an input is outside them.

*Rules.* The minimum and maximum of each input over the training rows are
stored as single-precision constants. `InRange` is TRUE when every input
satisfies `minimum <= x <= maximum`. The block does not clamp: it still computes
an answer, so that the program decides what to do. The check is per input, so it
cannot see a combination of values that never occurred together.

Caps so that the code stays readable: at most 1000 tree nodes over the whole
block (`MAX_NODES`) and at most 3000 lines of Structured Text (`MAX_LINES`).
A model that exceeds the node limit is skipped by `auto` and an error with
`--model`; a block that exceeds the line limit stops the run with advice to use
`--model linear` or `--model tree`, or fewer inputs.

### 8. The model as a program and the two dialects

*In plain words.* The chosen model is first described once, as a short program
of sums and IF statements. The writers for Structured Text and C both print that
one description, so they cannot disagree with each other.

*Rules (src/program.rs).* A program is a list of statements: set a variable, add
terms `w * x[i]` (at most 4 per line), add a scaled leaf value, add a weighted
`tanh`, and a split `IF x[i] <= threshold THEN ... ELSE ... END_IF`. Linear is
the bias and the terms (zero weights are left out). A tree is nested IFs. Boost
is the bias, then for each tree its nested IFs setting `Leaf` and
`out := out + shrinkage * Leaf`. The network sets the output to its bias, and for
each of the 8 hidden units computes `H` and adds `weight * tanh(H)`. Classes
with two labels use one score (log-odds) and class 1 when the score is at least
0. More than two labels compute one score `S0`, `S1`, ... per class; the highest
wins and a tie goes to the lowest index.

Numbers are printed as the shortest decimal that reads back as the same 32-bit
value, always with a decimal point.

*Structured Text, `--dialect iec` (default, `<Name>.st`).* A `FUNCTION_BLOCK`
with `VAR_INPUT` of `REAL` (a comment on each gives the trained range),
`VAR_OUTPUT` (the target's name, or `Class : INT` and `Score : REAL`, then
`InRange : BOOL`) and `VAR` for the locals `Leaf`, `H`, `E`, `S0..`, `Best` where
needed. Only REAL arithmetic, comparisons, `AND`, `IF/ELSIF/ELSE` and, for the
network, `EXP`. It is meant for CODESYS, TwinCAT and OpenPLC.

*Structured Text, `--dialect scl`.* The same logic for Siemens TIA Portal: the
block name in quotes, `{ S7_Optimized_Access := 'TRUE' }` and `VERSION : 0.1`
after it, the types written `Real`, `Bool`, `Int`, locals in `VAR_TEMP`, a
`BEGIN` before the body and a `#` before every variable.

*The hyperbolic tangent.* Standard Structured Text has no `TANH`, so the block
computes it as `(e^(2h) - 1) / (e^(2h) + 1)` with `EXP`, after limiting `h` to
the range -10 to 10 so that `EXP` stays in range. This does not change the
result in single precision, which is 1.0 beyond 10. The C code uses `tanhf`.
`EXP` is available in the standard function set of the systems named above; on
your controller, check it.

*C99 (`<Name>.c`, `<Name>.h`).* One function,
`void <Name>_predict(const float x[N], float *result, int *in_range)` (or
`(x, int *class_index, float *score, int *in_range)` for classes), in single
precision.

*Other files.* `<Name>.model.json` holds the model. `<Name>.testvectors.csv`
holds 50 rows taken at even spacing from the hold-out (or from all rows if the
hold-out has fewer than 50), the inputs and the expected outputs from the
single-precision evaluator. The header comment of each code file names the tool
version, the SHA-256 of the source file, the training rows, the hold-out score,
the input ranges, ten test vectors and the credit line. A block name must be a
valid identifier (and not a reserved word of either dialect); column names are
turned into safe unique identifiers and the report shows both.

### 9. The evaluator

`core/fit2st_core.c` evaluates a model from flat arrays, in single precision,
with no allocation. It refuses (returns -1, outputs unchanged) a model with the
wrong array sizes, a non-finite number, an input vector of the wrong length, a
tree index outside its array or a tree that loops. Its output is what the report
scores, what the test vectors hold and what the proof compares against.

### 10. The equivalence proof

*In plain words.* After writing the code, the tool does not assume it is right.
It reads the text back and runs it.

*Rules.* `src/stcheck.rs` is a small interpreter for exactly the subset the
tool writes: assignments, 32-bit REAL arithmetic, comparisons, `AND`, `EXP` and
`IF/ELSIF/ELSE`, in either dialect. Each hold-out row is run through the
written text, and each output (the value or the class and score, and `InRange`)
is compared with the evaluator's. For each output the difference is divided by
the larger of the expected value's size and the root mean square of that output
over all rows, so that values near zero do not produce a large ratio. The
largest such ratio over all rows and outputs must not exceed 1e-5
(`TOLERANCE`). If it does, or the text cannot be read back, nothing is written
and the exit code is 2. The result (rows, largest difference, limit) is in the
terminal, the JSON and the report. `fit2st verify Block.st Block.testvectors.csv`
runs the same check on an existing block and its vector file.

The test suite also compiles the generated C with the C compiler found on the
machine and compares it with the test vectors, for every model type and both
tasks, and checks that `InRange` turns FALSE for an input outside its range in C
and in Structured Text.

### 11. The report and the terminal

The report is built with the shared plantbench report pages: a verdict, the
evidence, the ranking, anything the data got wrong, the error spread, the
ranges, the compared models, a short piece of the code, the steps for loading the
block, the method and a glossary. The first 40 lines of the function block are
quoted; the file is complete. The verdict names the model, the typical error in
the target's unit against that of guessing the average (or the share of right
answers against that of the common class) and the proof result.

### 12. Exit codes

| Code | Meaning |
| --- | --- |
| 0 | It ran and the model beats the naive guess. |
| 1 | It ran and the model does not beat the naive guess. |
| 2 | It could not run: a missing or unreadable file, a column that does not exist, too little data, a target with more than 8 text labels, a singular model with `--ridge 0`, a model over the size limit, a failed proof. |

---

## Part 3. Limits and references

### Limits

- The model is valid only inside the data it learned from. `InRange` checks
  each input alone; an unfamiliar combination of familiar values passes it.
- A change in equipment, sensors, material or operating practice can invalidate a
  learned relationship while every input stays in range. The block cannot
  notice.
- The split by row order tests the model on newer data but is one split; a
  different part of the year could score differently.
- A decision tree and boosted trees give stepwise answers and do not extrapolate.
  A linear model extrapolates as a line, a network flattens.
- Permutation importance understates inputs that are near copies of each other.
- A class model may beat the majority baseline by a hair while missing the rare
  class that matters; read the table of right and wrong answers.
- All arithmetic is single precision. Inputs with very large values and tiny
  differences lose precision.
- The proof compares the written Structured Text with the evaluator, using the
  tool's own interpreter, and the C by compilation in the tests. It was not run
  on CODESYS, TwinCAT, TIA Portal, OpenPLC or any real controller, and no vendor
  compiler has read the text. Dialect details, `EXP` availability and rounding on
  your controller must be checked there.
- Row order is the only notion of time: a file out of order gives a meaningless
  split.
- Generated code must be reviewed and tested by a qualified engineer before it
  controls anything. It is not for safety functions.

### References

- Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression: biased estimation
  for nonorthogonal problems. *Technometrics* 12(1), 55-67.
- Breiman, L., Friedman, J. H., Olshen, R. A. and Stone, C. J. (1984).
  *Classification and Regression Trees*. Wadsworth.
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
  machine. *Annals of Statistics* 29(5), 1189-1232.
- Kingma, D. P. and Ba, J. (2015). Adam: a method for stochastic optimization.
  arXiv:1412.6980.
- Breiman, L. (2001). Random forests. *Machine Learning* 45(1), 5-32 (the
  permutation importance idea).
