/* Yunus Emre Vurgun & Fable 5.2. MIT licence. */
#ifndef FIT2ST_ML_H
#define FIT2ST_ML_H
/*
 * Training side of fit2st. It learns a small model from rows of numbers
 * (training data) and writes the result in the same representation the
 * evaluator in ../core/fit2st_core.h reads, so the trained model can be
 * scored with fit2st_evaluate() and exported to Structured Text or C.
 *
 * Plain-words summary of the API:
 *   - You give fit2st_ml_train() a flat row-major table of doubles and a
 *     target column, plus an options struct and a set of output buffers
 *     that YOU allocate. The library never allocates memory that you have
 *     to free and never keeps a pointer after the call returns.
 *   - Every function returns an integer status: 0 is success, a negative
 *     number says what went wrong (see FIT2ST_ML_* below and
 *     fit2st_ml_status_text()). No C++ exception crosses this boundary.
 *   - Output buffers are only written when the whole call succeeds.
 *
 * Model representation (matches fit2st_model in the core header):
 *   - LINEAR: weights = [bias, w1 .. wn]; prediction = bias + sum(wi * xi).
 *   - TREE:   one tree; prediction = the value of the leaf reached.
 *   - BOOST:  prediction = bias + shrinkage * sum over trees of leaf values.
 *   - MLP:    8 tanh hidden units. weights = 8 blocks of [bias, w1..wn]
 *             (one block per hidden unit), then the output bias, then the
 *             8 output weights. Prediction = output bias + sum(output
 *             weight j * tanh(hidden j)).
 *   - Inputs are used as given: the standardisation learned in training is
 *     folded into the weights, so the evaluator takes raw input values.
 *   - Tree split rule: a row goes LEFT when x[feature] <= threshold.
 *
 * Binary classification: the target must be exactly 0 or 1. The model output
 * is then a log-odds score (output_is_logit = 1): probability = 1/(1+e^-output)
 * and the predicted class is 1 when output >= 0.
 *
 * Multiclass classification: use fit2st_ml_multiclass_train() with 2-8 classes.
 * It trains one binary classifier per class (class c vs. all other classes).
 * Each output score is a log-odds value and is passed to fit2st_classify(),
 * which selects the highest score; exact ties choose the lowest class index.
 *
 * Regression: the model output is the predicted target value.
 */

#include <stddef.h>
#include <stdint.h>

#include "../core/fit2st_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes. 0 is success. */
enum {
    FIT2ST_ML_OK = 0,
    FIT2ST_ML_ERR_ARGUMENT = -1, /* null pointer, bad option, shape or value */
    FIT2ST_ML_ERR_CAPACITY = -2, /* an output buffer is too small */
    FIT2ST_ML_ERR_DATA = -3,     /* too few rows, or a class missing */
    FIT2ST_ML_ERR_NUMERIC = -4,  /* a fitted value left the single-precision range, or a solver failed */
    FIT2ST_ML_ERR_MEMORY = -5,   /* out of memory inside training */
    FIT2ST_ML_ERR_INTERNAL = -6, /* unexpected failure; should not happen */
    FIT2ST_ML_ERR_SINGULAR = -7, /* the linear fit has no unique answer: see the conditioning list */
    FIT2ST_ML_ERR_SIZE = -8      /* the model needs more nodes than options.max_nodes allows */
};

/* Largest number of inputs the trainers accept. */
enum { FIT2ST_ML_MAX_INPUTS = 4096 };

/* Model choice for fit2st_ml_options.model: 0 runs the automatic choice,
   the other values are the core kinds FIT2ST_LINEAR .. FIT2ST_MLP. */
enum { FIT2ST_ML_AUTO = 0 };

typedef struct {
    int32_t classification; /* 0 = regression, 1 = classification (target 0 or 1) */
    int32_t model;          /* FIT2ST_ML_AUTO, FIT2ST_LINEAR, FIT2ST_TREE, FIT2ST_BOOST or FIT2ST_MLP */
    double ridge;           /* penalty on the standardised linear weights, finite and >= 0 */
    uint64_t seed;          /* seeds the MLP starting weights only; other models are deterministic */
    size_t max_nodes;       /* upper limit on tree nodes (TREE, BOOST); 0 = no limit. Automatic
                               choice marks a larger candidate FIT2ST_ML_CAND_TOO_LARGE and picks
                               another; an explicit model that is too large returns ERR_SIZE */
} fit2st_ml_options;

/* Output storage, allocated by the caller. Sizes come from
   fit2st_ml_capacity(). minimum and maximum hold one value per input. */
typedef struct {
    float *minimum, *maximum;
    size_t inputs_cap;
    float *weights;
    size_t weights_cap;
    fit2st_node *nodes;
    size_t nodes_cap;
    int32_t *roots;
    size_t roots_cap;
} fit2st_ml_buffers;

/* What happened to one model type during the automatic choice. */
enum {
    FIT2ST_ML_CAND_NOT_RUN = 0,   /* the automatic choice did not run, or never reached this model */
    FIT2ST_ML_CAND_SCORED = 1,    /* validation score available */
    FIT2ST_ML_CAND_SINGULAR = 2,  /* linear fit without a unique answer (ridge 0 and dependent inputs) */
    FIT2ST_ML_CAND_FAILED = 3,    /* a fitted value left the single-precision range or a solver failed */
    FIT2ST_ML_CAND_TOO_LARGE = 4  /* scored, but more nodes than options.max_nodes */
};

/* Blocked 4-fold validation per model, in the order LINEAR, TREE, BOOST, MLP
   (index = kind - 1). Score: R2 for regression, accuracy for classification,
   both measured through fit2st_evaluate(), the code that runs on the device.
   mean and se are 0 unless status is SCORED or TOO_LARGE. */
typedef struct {
    int32_t status[4];
    double mean[4];
    double se[4];
} fit2st_ml_candidates;

/* Problems in the input columns that make a least-squares fit unreliable. */
enum {
    FIT2ST_ML_DIAG_NONE = 0,
    FIT2ST_ML_DIAG_CONSTANT = 1,      /* `column` never changes */
    FIT2ST_ML_DIAG_DUPLICATE = 2,     /* `column` is a copy (or a scaled copy) of `other`; value = correlation */
    FIT2ST_ML_DIAG_DEPENDENT = 3,     /* `column` is a combination of earlier columns, `other` the main one; value = R2 */
    FIT2ST_ML_DIAG_TOO_FEW_ROWS = 4   /* fewer rows than input columns; value = rows, column = -1 */
};
enum { FIT2ST_ML_MAX_DIAGNOSTICS = 8 };

typedef struct {
    int32_t kind;   /* FIT2ST_ML_DIAG_* */
    int32_t column; /* zero-based input column, -1 when none */
    int32_t other;  /* zero-based partner column, -1 when none */
    double value;
} fit2st_ml_diagnostic;

typedef struct {
    int32_t count; /* entries used in items, at most FIT2ST_ML_MAX_DIAGNOSTICS */
    fit2st_ml_diagnostic items[FIT2ST_ML_MAX_DIAGNOSTICS];
} fit2st_ml_conditioning;

typedef struct {
    fit2st_model model;          /* points into the caller's buffers */
    int32_t output_is_logit;     /* 1 for classification, see the note at the top */
    int32_t cv_ran;              /* 1 when automatic choice ran the blocked CV */
    fit2st_ml_candidates cv;
    /* Written on success and when the status is FIT2ST_ML_ERR_SINGULAR (then
       it is the only field written). With ridge above 0 the fit still goes
       ahead and the list is a warning; with ridge 0 the linear model is
       unavailable. */
    fit2st_ml_conditioning conditioning;
} fit2st_ml_result;

/* Fills the defaults: regression, automatic model, ridge 1.0, seed 1. */
int fit2st_ml_default_options(fit2st_ml_options *options);

/* Sizes of the output buffers needed for any model with `inputs` inputs.
   Also valid for the largest model, so one allocation serves every choice. */
int fit2st_ml_capacity(size_t inputs, size_t *weights_cap, size_t *nodes_cap,
                       size_t *roots_cap);

/* Trains on `rows` rows of `inputs` values each. x is row-major:
   x[row * inputs + column]. y holds one target per row. Rows are used in the
   order given (the caller splits by time). At least 40 rows are required, and
   automatic choice needs them for four blocked folds. */
int fit2st_ml_train(const double *x, const double *y, size_t rows, size_t inputs,
                    const fit2st_ml_options *options, const fit2st_ml_buffers *buffers,
                    fit2st_ml_result *result);

/* ----- Multiclass (one-vs-rest) extension ----- */

/* Model choice for fit2st_ml_multiclass_options.model: 0 runs the automatic choice
   per class using the existing binary API. */
enum { FIT2ST_ML_MULTICLASS_AUTO = 0 };

/* Options for multiclass (one-vs-rest) training.
   PROVISIONAL: FIT2ST_ML_AUTO runs the existing simple binary model selector
   independently for each class (same 4-fold blocked CV; no global multiclass
   objective). This may be replaced by a joint selection in a later revision. */
typedef struct {
    int32_t classification; /* must be 1 (regression is not supported here) */
    int32_t model;          /* FIT2ST_ML_AUTO, FIT2ST_LINEAR, FIT2ST_TREE, FIT2ST_BOOST or FIT2ST_MLP */
    double ridge;           /* penalty on the standardised linear weights, finite and >= 0 */
    uint64_t seed;          /* seeds the MLP starting weights only */
    int32_t classes;        /* number of classes, 2-8 */
    size_t max_nodes;       /* limit on tree nodes over all classes (each class gets an equal
                               share); 0 = no limit */
} fit2st_ml_multiclass_options;

/* Buffer storage for multiclass training result, allocated by the caller.
   minimum and maximum hold one value per input (shared across classes).
   weights/nodes/roots are flat arrays holding `classes` model blocks. */
typedef struct {
    float *minimum, *maximum;
    size_t inputs_cap;
    float *weights;
    size_t weights_cap;
    fit2st_node *nodes;
    size_t nodes_cap;
    int32_t *roots;
    size_t roots_cap;
} fit2st_ml_multiclass_buffers;

/* Result of multiclass training with one-vs-rest binary classifiers per class.
   models[0..classes-1] each point into the caller's buffers and are valid for
   evaluation with fit2st_evaluate.  output_is_logit is always 1. Class c's
   model scores the log-odds of "label == c"; pass all scores to fit2st_classify
   to obtain the final class index (argmax, ties -> lowest index). */
typedef struct {
    fit2st_model models[8]; /* one per class, max 8 classes */
    int32_t output_is_logit;
    int32_t cv_ran;
    fit2st_ml_candidates cv[8]; /* the automatic choice of each class */
    fit2st_ml_conditioning conditioning; /* as in fit2st_ml_result */
} fit2st_ml_multiclass_result;

/* Sizes of the output buffers needed for multiclass with `inputs` inputs and
   `classes` classes (2-8). Also valid for the largest model, so one allocation
   serves every model choice. */
int fit2st_ml_multiclass_capacity(size_t inputs, int32_t classes,
                                   size_t *weights_cap, size_t *nodes_cap,
                                   size_t *roots_cap);

/* Trains a one-vs-rest binary classifier for each of `classes` classes.
   - classes must be in range [2,8].
   - All classes must be present in y (otherwise returns FIT2ST_ML_ERR_DATA).
   - Rows must be at least 40 (more for automatic model choice).
   - Output buffers are only written when the whole call succeeds.
   - On failure, all caller outputs (including buffers) remain unchanged.
   - Uses staged internal buffers; no caller-visible state is left partial.
   - Automatic model selection per class uses the same simple existing binary API.
   Returns 0 on success, or a negative FIT2ST_ML_* status code. */
int fit2st_ml_multiclass_train(const double *x, const double *y, size_t rows, size_t inputs,
                                const fit2st_ml_multiclass_options *options,
                                const fit2st_ml_multiclass_buffers *buffers,
                                fit2st_ml_multiclass_result *result);

/* Static text for a status code, never NULL. */
const char *fit2st_ml_status_text(int status);
const char *fit2st_ml_multiclass_status_text(int status);

#ifdef __cplusplus
}
#endif
#endif
