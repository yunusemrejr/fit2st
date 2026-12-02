#include "../core/fit2st_core.h"
#include "../ml/fit2st_ml.h"
#include <vector>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace {

struct Buf {
    std::vector<float> lo, hi, weights;
    std::vector<fit2st_node> nodes;
    std::vector<int32_t> roots;
    fit2st_ml_buffers b{};
    explicit Buf(size_t p) {
        size_t wc, nc, rc;
        assert(fit2st_ml_capacity(p, &wc, &nc, &rc) == 0);
        lo.resize(p); hi.resize(p); weights.resize(wc); nodes.resize(nc); roots.resize(rc);
        b = fit2st_ml_buffers{lo.data(), hi.data(), p, weights.data(), wc, nodes.data(), nc, roots.data(), rc};
    }
};

double unit(uint64_t &state) { /* splitmix64 in [0, 1) */
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace

static void training_tests() {
    constexpr size_t n = 200, p = 2;
    std::vector<double> x(n * p), y(n);
    for (size_t i = 0; i < n; ++i) {
        x[2*i] = static_cast<double>(i % 40) / 20.0 - 1.0;
        x[2*i+1] = static_cast<double>((i * 17) % 37) / 37.0;
        y[i] = 2.0 + 3.0 * x[2*i] - x[2*i+1];
    }
    size_t wc, nc, rc;
    assert(fit2st_ml_capacity(p, &wc, &nc, &rc) == 0);
    assert(fit2st_ml_capacity(SIZE_MAX, &wc, &nc, &rc) != 0);
    assert(fit2st_ml_capacity(p, &wc, &nc, &rc) == 0);
    std::vector<float> lo(p), hi(p), weights(wc);
    std::vector<fit2st_node> nodes(nc);
    std::vector<int32_t> roots(rc);
    fit2st_ml_buffers buffers{lo.data(), hi.data(), p, weights.data(), wc, nodes.data(), nc, roots.data(), rc};
    fit2st_ml_options options{};
    assert(fit2st_ml_default_options(&options) == 0);
    fit2st_ml_result automatic{};
    assert(fit2st_ml_train(x.data(), y.data(), 160, p, &options, &buffers, &automatic) == 0);
    assert(automatic.cv_ran == 1);
    double error = 0, baseline = 0, mean = 0;
    for (size_t i = 0; i < 160; ++i) mean += y[i] / 160.0;
    for (size_t i = 160; i < n; ++i) {
        float row[] = {static_cast<float>(x[2*i]), static_cast<float>(x[2*i+1])};
        float out; int32_t range;
        assert(fit2st_evaluate(&automatic.model, row, p, &out, &range) == 0);
        error += (out - y[i]) * (out - y[i]);
        baseline += (mean - y[i]) * (mean - y[i]);
    }
    assert(error < 0.1 * baseline);
    for (int task = 0; task < 2; ++task) {
        if (task) {
            for (size_t i = 0; i < n; ++i) y[i] = x[2*i] > 0 ? 1 : 0;
        }
        options.classification = task;
        for (int kind = FIT2ST_LINEAR; kind <= FIT2ST_MLP; ++kind) {
            options.model = kind;
            fit2st_ml_result result{};
            assert(fit2st_ml_train(x.data(), y.data(), n, p, &options, &buffers, &result) == 0);
            assert(result.model.kind == kind && result.output_is_logit == task);
            double error = 0;
            for (size_t i = 0; i < n; ++i) {
                float row[] = {static_cast<float>(x[2*i]), static_cast<float>(x[2*i+1])};
                float out; int32_t range;
                assert(fit2st_evaluate(&result.model, row, p, &out, &range) == 0 && range == 1);
                error += task ? ((out >= 0) != (y[i] == 1)) : (out - y[i]) * (out - y[i]);
            }
            assert(error / n < (task ? 0.15 : 0.5));
        }
    }
    options.model = FIT2ST_LINEAR;
    y[0] = 3;
    fit2st_ml_result result{};
    assert(fit2st_ml_train(x.data(), y.data(), n, p, &options, &buffers, &result) == FIT2ST_ML_ERR_ARGUMENT);
}

/* The demo dataset (tests/data/fit2st-demo.csv, written by `fit2st demo`) is the
   planted fixture: moisture is a known curve of the outlet temperature, feed
   rate, air flow and humidity plus noise; the sixth input is pure noise. */
namespace {

struct DemoTable {
    size_t rows = 0, inputs = 6;
    std::vector<double> x, moisture, wet;
};

DemoTable load_demo() {
    std::string path = __FILE__;
    path = path.substr(0, path.rfind('/')) + "/data/fit2st-demo.csv";
    std::ifstream in(path);
    assert(in && "tests/data/fit2st-demo.csv must exist");
    DemoTable t;
    std::string line;
    std::getline(in, line); /* header */
    while (std::getline(in, line)) {
        std::vector<std::string> cell;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) cell.push_back(c);
        assert(cell.size() == 9);
        for (size_t j = 1; j <= 6; ++j) t.x.push_back(std::stod(cell[j]));
        t.moisture.push_back(std::stod(cell[7]));
        t.wet.push_back(cell[8] == "wet" ? 1.0 : 0.0);
        ++t.rows;
    }
    assert(t.rows == 3000);
    return t;
}

/* Hold-out error of the evaluator with column `permuted` shuffled (-1: none). */
double holdout_error(const fit2st_model &m, const DemoTable &t, size_t from, int permuted,
                     const std::vector<double> &target, bool classification) {
    const size_t p = t.inputs, n = t.rows - from;
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    uint64_t state = 99;
    if (permuted >= 0) {
        for (size_t i = n; i-- > 1;) std::swap(order[i], order[static_cast<size_t>(unit(state) * static_cast<double>(i + 1))]);
    }
    double error = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float row[6];
        for (size_t j = 0; j < p; ++j) {
            const size_t source = (static_cast<int>(j) == permuted) ? order[i] : i;
            row[j] = static_cast<float>(t.x[(from + source) * p + j]);
        }
        float out; int32_t range;
        assert(fit2st_evaluate(&m, row, p, &out, &range) == 0);
        const double truth = target[from + i];
        error += classification ? ((out >= 0.0f) != (truth == 1.0)) : (out - truth) * (out - truth);
    }
    return error / static_cast<double>(n);
}

} // namespace

static void demo_fixture_test() {
    const DemoTable t = load_demo();
    const size_t p = t.inputs, train = t.rows * 8 / 10;
    Buf buf(p);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);

    /* Regression: automatic choice beats the mean and reaches R2 > 0.9. */
    fit2st_ml_result reg{};
    assert(fit2st_ml_train(t.x.data(), t.moisture.data(), train, p, &o, &buf.b, &reg) == 0);
    assert(reg.cv_ran == 1);
    double mean = 0.0, total = 0.0, baseline = 0.0;
    for (size_t i = 0; i < train; ++i) mean += t.moisture[i] / static_cast<double>(train);
    double hold_mean = 0.0;
    for (size_t i = train; i < t.rows; ++i) hold_mean += t.moisture[i] / static_cast<double>(t.rows - train);
    for (size_t i = train; i < t.rows; ++i) {
        total += (t.moisture[i] - hold_mean) * (t.moisture[i] - hold_mean);
        baseline += (t.moisture[i] - mean) * (t.moisture[i] - mean);
    }
    const double error = holdout_error(reg.model, t, train, -1, t.moisture, false) * static_cast<double>(t.rows - train);
    assert(error < baseline && 1.0 - error / total > 0.9 && "hold-out R2 above 0.9");

    /* The noise column (index 5) ranks last in permutation importance. */
    const double reference = holdout_error(reg.model, t, train, -1, t.moisture, false);
    size_t last = 0;
    double smallest = 1e300;
    for (size_t j = 0; j < p; ++j) {
        const double drop = holdout_error(reg.model, t, train, static_cast<int>(j), t.moisture, false) - reference;
        if (drop < smallest) { smallest = drop; last = j; }
    }
    assert(last == 5 && "the pure-noise column must rank last");

    /* Classification wet / ok: every model type beats the majority guess. */
    o.classification = 1;
    double wet = 0.0;
    for (size_t i = 0; i < train; ++i) wet += t.wet[i];
    const double majority = std::max(wet, static_cast<double>(train) - wet) / static_cast<double>(train);
    for (int kind = FIT2ST_LINEAR; kind <= FIT2ST_MLP; ++kind) {
        o.model = kind;
        fit2st_ml_result cls{};
        assert(fit2st_ml_train(t.x.data(), t.wet.data(), train, p, &o, &buf.b, &cls) == 0);
        const double wrong = holdout_error(cls.model, t, train, -1, t.wet, true);
        assert(1.0 - wrong > majority && "classification beats the majority class");
    }
}

static void multiclass_test() {
    constexpr size_t n = 120, p = 1;
    std::vector<double> x(n), y(n);
    for (size_t i = 0; i < n; ++i) {
        y[i] = static_cast<double>(i % 3);
        x[i] = y[i] * 4.0 + static_cast<double>(i / 3) / 100.0;
    }
    size_t wc, nc, rc;
    assert(fit2st_ml_multiclass_capacity(p, 3, nullptr, &nc, &rc) != 0);
    assert(fit2st_ml_multiclass_capacity(p, 3, &wc, &nc, &rc) == 0);
    std::vector<float> lo(p), hi(p), weights(wc);
    std::vector<fit2st_node> nodes(nc);
    std::vector<int32_t> roots(rc);
    fit2st_ml_multiclass_buffers b{lo.data(), hi.data(), p, weights.data(), wc, nodes.data(), nc, roots.data(), rc};
    fit2st_ml_multiclass_options o{1, FIT2ST_TREE, 1.0, 1, 3, 0};
    fit2st_ml_multiclass_result result{};
    for (int kind = FIT2ST_LINEAR; kind <= FIT2ST_MLP; ++kind) {
        o.model = kind;
        assert(fit2st_ml_multiclass_train(x.data(), y.data(), n, p, &o, &b, &result) == 0);
        size_t correct = 0;
        for (size_t i = 0; i < n; ++i) {
            float row = static_cast<float>(x[i]);
            int32_t predicted, range;
            assert(fit2st_classify(result.models, 3, &row, p, &predicted, &range) == 0);
            correct += predicted == static_cast<int32_t>(y[i]);
        }
        assert(correct >= n * 8 / 10);
    }
    y[0] = 4;
    assert(fit2st_ml_multiclass_train(x.data(), y.data(), n, p, &o, &b, &result) != 0);
}


/* Defect f: a split is judged against the variation of the node's own target,
   so the same data in other units gives the same tree. */
static void tree_scale_test() {
    constexpr size_t n = 200;
    std::vector<double> x(n), y(n);
    Buf buf(1);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    o.model = FIT2ST_TREE;
    std::vector<fit2st_node> base;
    for (double scale : {1.0, 1e-6, 1e6}) {
        for (size_t i = 0; i < n; ++i) {
            x[i] = static_cast<double>(i) / n;
            y[i] = std::floor(x[i] * 4.0) * scale;
        }
        fit2st_ml_result result{};
        assert(fit2st_ml_train(x.data(), y.data(), n, 1, &o, &buf.b, &result) == 0);
        assert(result.model.nodes_len == 7);
        if (scale == 1.0) {
            base.assign(buf.nodes.begin(), buf.nodes.begin() + 7);
            continue;
        }
        for (size_t k = 0; k < 7; ++k) {
            assert(buf.nodes[k].feature == base[k].feature && buf.nodes[k].left == base[k].left);
            assert(buf.nodes[k].right == base[k].right && buf.nodes[k].threshold == base[k].threshold);
            assert(std::fabs(buf.nodes[k].value - base[k].value * scale) <= 1e-5 * std::fabs(base[k].value * scale));
        }
    }
    /* A perfect split of targets 0 and 1e-7 is kept, not discarded as tiny. */
    for (size_t i = 0; i < n; ++i) { x[i] = i < n / 2 ? 0 : 1; y[i] = x[i] * 1e-7; }
    fit2st_ml_result result{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 1, &o, &buf.b, &result) == 0);
    assert(result.model.nodes_len == 3 && buf.nodes[0].feature == 0);
}

/* Defect a: sizes whose products would wrap are refused before any memory is
   read or allocated. Before the fix this read 40 * 2^32 values from x. */
static void size_overflow_test() {
    std::vector<double> x(80, 0.0), y(40, 0.0);
    float lo[2], hi[2], w[64];
    fit2st_node nodes[4];
    int32_t roots[4];
    fit2st_ml_buffers b{lo, hi, SIZE_MAX, w, 64, nodes, 4, roots, 4};
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    o.model = FIT2ST_LINEAR;
    fit2st_ml_result r{};
    for (size_t inputs : {size_t{1} << 32, size_t{1} << 33, SIZE_MAX / 2, SIZE_MAX, size_t{FIT2ST_ML_MAX_INPUTS} + 1}) {
        assert(fit2st_ml_train(x.data(), y.data(), 40, inputs, &o, &b, &r) == FIT2ST_ML_ERR_ARGUMENT);
    }
    fit2st_ml_multiclass_buffers mb{lo, hi, SIZE_MAX, w, 64, nodes, 4, roots, 4};
    fit2st_ml_multiclass_options mo{1, FIT2ST_LINEAR, 1.0, 1, 2, 0};
    fit2st_ml_multiclass_result mr{};
    assert(fit2st_ml_multiclass_train(x.data(), y.data(), 40, size_t{1} << 32, &mo, &mb, &mr) == FIT2ST_ML_ERR_ARGUMENT);
}

/* Defect b: the validation score is the score of fit2st_evaluate(), in single
   precision. A target far from zero in the inputs makes single and double
   precision disagree; the recomputed fold scores must match to rounding. */
static void evaluator_scoring_test() {
    constexpr size_t n = 400;
    std::vector<double> x(n), y(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = 1e6 + 0.25 * static_cast<double>(i);
        y[i] = 3.3 * (x[i] - 1e6);
    }
    Buf buf(1);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    fit2st_ml_result automatic{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 1, &o, &buf.b, &automatic) == 0);
    assert(automatic.cv.status[0] == FIT2ST_ML_CAND_SCORED);
    double sum = 0.0;
    o.model = FIT2ST_LINEAR;
    for (size_t f = 0; f < 4; ++f) {
        const size_t lo = f * n / 4, hi = (f + 1) * n / 4;
        std::vector<double> tx, ty;
        for (size_t i = 0; i < n; ++i) if (i < lo || i >= hi) { tx.push_back(x[i]); ty.push_back(y[i]); }
        fit2st_ml_result fit{};
        assert(fit2st_ml_train(tx.data(), ty.data(), tx.size(), 1, &o, &buf.b, &fit) == 0);
        double mean = 0.0, sse = 0.0, sst = 0.0;
        for (size_t i = lo; i < hi; ++i) mean += y[i] / static_cast<double>(hi - lo);
        for (size_t i = lo; i < hi; ++i) {
            float in = static_cast<float>(x[i]), out; int32_t range;
            assert(fit2st_evaluate(&fit.model, &in, 1, &out, &range) == 0);
            sse += (y[i] - out) * (y[i] - out);
            sst += (y[i] - mean) * (y[i] - mean);
        }
        sum += 1.0 - sse / sst;
    }
    assert(std::fabs(sum / 4.0 - automatic.cv.mean[0]) < 1e-9);
    assert(automatic.cv.mean[0] < 1.0 - 1e-9 && "single-precision rounding must show in the score");
}

/* Defect c: fitted values beyond the float range fail with ERR_NUMERIC before
   they are narrowed, for every model type and for the automatic choice. */
static void float_range_test() {
    constexpr size_t n = 200;
    std::vector<double> x(n * 2), y(n);
    for (size_t i = 0; i < n; ++i) {
        x[2 * i] = static_cast<double>(i % 20) / 20.0;
        x[2 * i + 1] = static_cast<double>((i * 7) % 13) / 13.0;
        y[i] = 1e39 * (x[2 * i] + 0.5 * x[2 * i + 1]);
    }
    Buf buf(2);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    for (int model = FIT2ST_ML_AUTO; model <= FIT2ST_MLP; ++model) {
        o.model = model;
        fit2st_ml_result r{};
        assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &r) == FIT2ST_ML_ERR_NUMERIC);
    }
    /* Inputs beyond the float range are an argument error. */
    x[3] = 1e300;
    o.model = FIT2ST_LINEAR;
    fit2st_ml_result r{};
    for (size_t i = 0; i < n; ++i) y[i] = 1.0;
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &r) == FIT2ST_ML_ERR_ARGUMENT);
}

/* Defect d: a singular linear fit makes only that candidate unavailable. */
static void singular_candidate_test() {
    constexpr size_t n = 240;
    std::vector<double> x(n * 2), y(n);
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>((i * 37) % 101) / 101.0;
        x[2 * i] = v;
        x[2 * i + 1] = v; /* a copy */
        y[i] = std::sin(6.0 * v) + 0.01 * static_cast<double>(i % 7);
    }
    Buf buf(2);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    o.ridge = 0.0;
    fit2st_ml_result r{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &r) == 0);
    assert(r.cv_ran == 1 && r.model.kind != FIT2ST_LINEAR);
    assert(r.cv.status[0] == FIT2ST_ML_CAND_SINGULAR);
    for (int k = 1; k < 4; ++k) assert(r.cv.status[k] == FIT2ST_ML_CAND_SCORED && r.cv.se[k] >= 0.0);
    assert(r.cv.mean[0] == 0.0 && r.cv.se[0] == 0.0 && "no NaN placeholders");
    assert(r.conditioning.count == 1 && r.conditioning.items[0].kind == FIT2ST_ML_DIAG_DUPLICATE);
    assert(r.conditioning.items[0].column == 1 && r.conditioning.items[0].other == 0);
    /* The same data classified: the linear candidate is again set aside. */
    o.classification = 1;
    for (size_t i = 0; i < n; ++i) y[i] = x[2 * i] > 0.5 ? 1.0 : 0.0;
    fit2st_ml_result c{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &c) == 0);
    assert(c.cv.status[0] == FIT2ST_ML_CAND_SINGULAR && c.model.kind != FIT2ST_LINEAR);
}

/* Defect e: a target of small amplitude is not the constant case; a model that
   explains nothing scores about 0, whatever the units. */
static void small_amplitude_test() {
    constexpr size_t n = 200;
    uint64_t state = 7;
    std::vector<double> x(n * 2), y(n), big(n);
    for (size_t i = 0; i < n; ++i) {
        x[2 * i] = unit(state);
        x[2 * i + 1] = unit(state);
        y[i] = 1e-9 * (unit(state) - 0.5);
        big[i] = y[i] * 1e9;
    }
    Buf buf(2);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    fit2st_ml_result small{}, large{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &small) == 0);
    assert(fit2st_ml_train(x.data(), big.data(), n, 2, &o, &buf.b, &large) == 0);
    for (int k = 0; k < 4; ++k) {
        assert(small.cv.status[k] == FIT2ST_ML_CAND_SCORED);
        assert(small.cv.mean[k] < 0.3 && "pure noise must not score near 1");
        assert(std::fabs(small.cv.mean[k] - large.cv.mean[k]) < 1e-2);
    }
}

/* Conditioning: duplicate, constant, dependent columns and too few rows are
   found in the solver, named, and never turned into silent coefficients. */
static void conditioning_test() {
    constexpr size_t n = 120;
    uint64_t state = 11;
    Buf buf(3);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    o.model = FIT2ST_LINEAR;
    std::vector<double> x(n * 3), y(n);
    auto fill = [&](int variant) {
        state = 11;
        for (size_t i = 0; i < n; ++i) {
            const double a = unit(state) * 10.0, b = unit(state) * 4.0 - 2.0;
            x[3 * i] = a;
            x[3 * i + 1] = b;
            y[i] = 1.0 + 0.5 * a - 2.0 * b + 0.01 * (unit(state) - 0.5);
            if (variant == 0) x[3 * i + 2] = 2.0 * a + 3.0;   /* scaled copy of column 0 */
            if (variant == 1) x[3 * i + 2] = 5.0;             /* constant */
            if (variant == 2) x[3 * i + 2] = a + b;           /* combination */
            if (variant == 3) x[3 * i + 2] = unit(state);     /* healthy */
        }
    };
    const int32_t expected_kind[] = {FIT2ST_ML_DIAG_DUPLICATE, FIT2ST_ML_DIAG_CONSTANT, FIT2ST_ML_DIAG_DEPENDENT};
    const int32_t expected_other[] = {0, -1, 0};
    for (int variant = 0; variant < 3; ++variant) {
        fill(variant);
        o.ridge = 0.0;
        fit2st_ml_result r{};
        assert(fit2st_ml_train(x.data(), y.data(), n, 3, &o, &buf.b, &r) == FIT2ST_ML_ERR_SINGULAR);
        assert(r.conditioning.count == 1);
        assert(r.conditioning.items[0].kind == expected_kind[variant]);
        assert(r.conditioning.items[0].column == 2 && r.conditioning.items[0].other == expected_other[variant]);
        assert(std::strlen(fit2st_ml_status_text(FIT2ST_ML_ERR_SINGULAR)) > 20);
        /* With a penalty the fit goes ahead; the list is a warning, the weights are finite. */
        o.ridge = 1.0;
        fit2st_ml_result p{};
        assert(fit2st_ml_train(x.data(), y.data(), n, 3, &o, &buf.b, &p) == 0);
        assert(p.conditioning.count == 1 && p.conditioning.items[0].kind == expected_kind[variant]);
        for (size_t k = 0; k < p.model.weights_len; ++k) assert(std::isfinite(p.model.weights[k]));
        if (variant == 1) assert(p.model.weights[3] == 0.0f);
    }
    fill(3);
    o.ridge = 0.0;
    fit2st_ml_result healthy{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 3, &o, &buf.b, &healthy) == 0);
    assert(healthy.conditioning.count == 0);
    assert(std::fabs(healthy.model.weights[1] - 0.5f) < 0.01f && std::fabs(healthy.model.weights[2] + 2.0f) < 0.01f);

    /* More input columns than rows: 45 inputs, 40 rows. */
    constexpr size_t rows = 40, cols = 45;
    std::vector<double> wide(rows * cols), target(rows);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) wide[i * cols + j] = unit(state);
        target[i] = wide[i * cols] * 2.0;
    }
    Buf wbuf(cols);
    o.ridge = 0.0;
    fit2st_ml_result r{};
    assert(fit2st_ml_train(wide.data(), target.data(), rows, cols, &o, &wbuf.b, &r) == FIT2ST_ML_ERR_SINGULAR);
    assert(r.conditioning.count == 1 && r.conditioning.items[0].kind == FIT2ST_ML_DIAG_TOO_FEW_ROWS);
    assert(r.conditioning.items[0].value == 40.0);
    o.ridge = 1.0;
    fit2st_ml_result p{};
    assert(fit2st_ml_train(wide.data(), target.data(), rows, cols, &o, &wbuf.b, &p) == 0);
    assert(p.conditioning.items[0].kind == FIT2ST_ML_DIAG_TOO_FEW_ROWS);
    for (size_t k = 0; k < p.model.weights_len; ++k) assert(std::isfinite(p.model.weights[k]));
}

/* The node limit: automatic choice sets a larger model aside, an explicit one is refused. */
static void node_limit_test() {
    constexpr size_t n = 600;
    uint64_t state = 3;
    std::vector<double> x(n * 2), y(n);
    for (size_t i = 0; i < n; ++i) {
        x[2 * i] = unit(state);
        x[2 * i + 1] = unit(state);
        y[i] = std::sin(12.0 * x[2 * i]) * std::cos(9.0 * x[2 * i + 1]) + 0.05 * unit(state);
    }
    Buf buf(2);
    fit2st_ml_options o{};
    assert(fit2st_ml_default_options(&o) == 0);
    o.model = FIT2ST_BOOST;
    fit2st_ml_result unlimited{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &unlimited) == 0);
    assert(unlimited.model.nodes_len > 100);
    o.max_nodes = 100;
    fit2st_ml_result r{};
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &r) == FIT2ST_ML_ERR_SIZE);
    o.model = FIT2ST_ML_AUTO;
    assert(fit2st_ml_train(x.data(), y.data(), n, 2, &o, &buf.b, &r) == 0);
    assert(r.model.kind != FIT2ST_BOOST && r.model.nodes_len <= 100);
    assert(r.cv.status[FIT2ST_BOOST - 1] == FIT2ST_ML_CAND_TOO_LARGE);
}

int main() {
    tree_scale_test();
    size_overflow_test();
    evaluator_scoring_test();
    float_range_test();
    singular_candidate_test();
    small_amplitude_test();
    conditioning_test();
    node_limit_test();
    multiclass_test();
    training_tests();
    demo_fixture_test();
    float lo[] = {-1, -2}, hi[] = {1, 2}, x[] = {0.5f, -1};
    float w[] = {1, 2, 3}, out = 0;
    int32_t range = -1;
    fit2st_model m{};
    m.kind = FIT2ST_LINEAR; m.inputs = 2; m.minimum = lo; m.maximum = hi;
    m.weights = w; m.weights_len = 3;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0 && out == -1 && range == 1);
    for (int i = -20; i <= 20; ++i) {
        x[0] = static_cast<float>(i) / 10.0f;
        assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0);
        assert(std::fabs(out - (1 + 2 * x[0] + 3 * x[1])) < 1e-6f);
        assert(range == (i >= -10 && i <= 10));
    }
    x[0] = 2;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0 && out == 2 && range == 0);
    x[0] = std::numeric_limits<float>::quiet_NaN(); out = 123; range = 7;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) != 0 && out == 123 && range == 7);
    x[0] = 0;
    fit2st_node nodes[] = {{0, 1, 2, 0.0f, 0}, {-1, 0, 0, 0, 3}, {-1, 0, 0, 0, 5}};
    int32_t roots[] = {0, 0};
    m.kind = FIT2ST_TREE; m.nodes = nodes; m.nodes_len = 3; m.roots = roots; m.roots_len = 1;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0 && out == 3);
    x[0] = 0.1f;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0 && out == 5);
    m.kind = FIT2ST_BOOST; m.roots_len = 2; m.bias = 1; m.shrinkage = 0.1f;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0 && std::fabs(out - 2) < 1e-6f);
    nodes[0].right = 0;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) != 0);
    float mlp[33] = {}; mlp[0] = 1; mlp[24] = 2; mlp[25] = 3;
    m.kind = FIT2ST_MLP; m.weights = mlp; m.weights_len = 33;
    assert(fit2st_evaluate(&m, x, 2, &out, &range) == 0);
    assert(std::fabs(out - (2 + 3 * std::tanh(1.0f))) < 1e-6f);
    assert(fit2st_evaluate(&m, x, 1, &out, &range) != 0);
    std::puts("kernel evaluator tests passed");
}
