/* Yunus Emre Vurgun & Fable 5.2. MIT licence. */
#include "fit2st_ml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

/*
 * Training code for fit2st. Everything here runs once on the laptop when a
 * model is made; nothing here runs in the plant.
 *
 * Methods (all deterministic for a given seed):
 *   LINEAR  ridge regression (least squares with a penalty on the weights);
 *           for classification, ridge logistic regression fitted by
 *           iteratively reweighted least squares (Newton steps).
 *   TREE    CART regression tree: greedy binary splits that most reduce the
 *           squared error, depth at most 6, a leaf holds at least 1 % of the
 *           training rows. Classification uses the same split rule on 0/1
 *           targets (equivalent to Gini impurity for two classes).
 *   BOOST   gradient-boosted trees: at most 60 depth-3 trees, shrinkage 0.1,
 *           Newton leaf values; stops when the validation slice (the last
 *           fifth of the training rows) stops improving for 10 trees.
 *   MLP     one hidden layer of 8 tanh units, full-batch Adam (learning rate
 *           0.01), early stopping on the validation slice with the best
 *           weights kept.
 * Automatic choice: blocked 4-fold CV (contiguous time blocks), then the
 * simplest model (LINEAR, TREE, BOOST, MLP order) whose mean score lies within
 * one standard error of the best mean.
 */

namespace {

constexpr int kKindLinear = FIT2ST_LINEAR;
constexpr int kKindTree = FIT2ST_TREE;
constexpr int kKindBoost = FIT2ST_BOOST;
constexpr int kKindMlp = FIT2ST_MLP;

constexpr size_t kHidden = 8;
constexpr int kTreeDepth = 6;
constexpr int kBoostDepth = 3;
constexpr int kMaxTrees = 60;
constexpr double kShrinkage = 0.1;
constexpr int kBoostPatience = 10;
constexpr double kMinLeafFraction = 0.01;
constexpr size_t kFolds = 4;
constexpr size_t kMinRows = 40;
constexpr double kHessianFloor = 1e-12;
constexpr double kMinGain = 1e-12;
constexpr double kDependentTolerance = 1e-10; /* 1 - R2 below this: a column is a combination of others */
constexpr double kDuplicateCorrelation = 1.0 - 1e-9;
constexpr int kLogisticIterations = 50;
constexpr double kLogisticTolerance = 1e-8;
constexpr int kMlpEpochs = 1000;
constexpr int kMlpPatience = 50;
constexpr double kMlpLearningRate = 0.01;
constexpr double kAdamBeta1 = 0.9;
constexpr double kAdamBeta2 = 0.999;
constexpr double kAdamEpsilon = 1e-8;

/* Thrown inside training, caught at the C boundary and turned into a status. */
struct FitError {
    int status;
};

/* Row-major table. Every value is rounded to float on entry, because the
   evaluator works in single precision and split thresholds must agree. */
struct Matrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> v;
    double at(size_t r, size_t c) const { return v[r * cols + c]; }
    const double *row(size_t r) const { return v.data() + r * cols; }
};

/* A trained model in the core representation, with raw (unscaled) inputs. */
struct Fitted {
    int32_t kind = 0;
    std::vector<float> weights;
    std::vector<fit2st_node> nodes;
    std::vector<int32_t> roots;
    float bias = 0.0f;
    float shrinkage = 1.0f;
};

struct Scaler {
    std::vector<double> mean;
    std::vector<double> sd;
};

/* Small deterministic generator (splitmix64). std::uniform_real_distribution
   is not specified bit for bit, so the library does not use it. */
struct Rng {
    uint64_t state;
    double uniform() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0); /* [0, 1) */
    }
};

double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

double logit(double p) { return std::log(p / (1.0 - p)); }

/* log(1 + e^o) - y * o, computed without overflow. */
double logLoss(double o, double y) {
    return std::max(o, 0.0) - y * o + std::log1p(std::exp(-std::fabs(o)));
}

double square(double v) { return v * v; }

float checkedFloat(double v) {
    if (!std::isfinite(v) || std::fabs(v) > std::numeric_limits<float>::max())
        throw FitError{FIT2ST_ML_ERR_NUMERIC};
    return static_cast<float>(v);
}

size_t minLeafFor(size_t n) {
    const auto rule = static_cast<size_t>(std::ceil(kMinLeafFraction * static_cast<double>(n)));
    return std::max<size_t>(1, rule);
}

/* A column is constant when every value in the rows is the same. Testing the
   spread against a threshold would depend on the units of the column. */
bool columnConstant(const Matrix &x, const std::vector<size_t> &idx, size_t c) {
    for (size_t r : idx) {
        if (x.at(r, c) != x.at(idx[0], c)) return false;
    }
    return true;
}

Scaler makeScaler(const Matrix &x, const std::vector<size_t> &idx) {
    Scaler s;
    s.mean.assign(x.cols, 0.0);
    s.sd.assign(x.cols, 0.0);
    const auto n = static_cast<double>(idx.size());
    for (size_t r : idx) {
        for (size_t c = 0; c < x.cols; ++c) {
            s.mean[c] += x.at(r, c);
        }
    }
    for (double &m : s.mean) {
        m /= n;
    }
    for (size_t r : idx) {
        for (size_t c = 0; c < x.cols; ++c) {
            const double d = x.at(r, c) - s.mean[c];
            s.sd[c] += d * d;
        }
    }
    for (size_t c = 0; c < x.cols; ++c) {
        s.sd[c] = std::sqrt(s.sd[c] / n);
        if (columnConstant(x, idx, c) || !(s.sd[c] > 0.0)) {
            s.sd[c] = 1.0; /* constant column: keep it, scaled by 1 */
        }
    }
    return s;
}

/* Solves A x = b for symmetric positive definite A (n by n, row-major) by
   Cholesky factorisation. Returns false when A is not positive definite. */
bool solveSpd(std::vector<double> a, std::vector<double> b, size_t n, std::vector<double> &x) {
    for (size_t j = 0; j < n; ++j) {
        double d = a[j * n + j];
        for (size_t k = 0; k < j; ++k) {
            d -= a[j * n + k] * a[j * n + k];
        }
        if (!(d > 0.0) || !std::isfinite(d)) {
            return false;
        }
        const double ljj = std::sqrt(d);
        a[j * n + j] = ljj;
        for (size_t i = j + 1; i < n; ++i) {
            double s = a[i * n + j];
            for (size_t k = 0; k < j; ++k) {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / ljj;
        }
    }
    for (size_t i = 0; i < n; ++i) { /* L y = b */
        double s = b[i];
        for (size_t k = 0; k < i; ++k) {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for (size_t ii = n; ii-- > 0;) { /* L^T x = y */
        double s = b[ii];
        for (size_t k = ii + 1; k < n; ++k) {
            s -= a[k * n + ii] * b[k];
        }
        b[ii] = s / a[ii * n + ii];
    }
    x = b;
    return true;
}

/* ---------- Ridge linear model (also ridge logistic when classifying) ---------- */

Fitted fitLinear(const Matrix &x, const std::vector<double> &y, const std::vector<size_t> &idx,
                 bool classification, double ridge) {
    const size_t p = x.cols;
    if (p == std::numeric_limits<size_t>::max() ||
        p + 1 > std::numeric_limits<size_t>::max() / (p + 1)) {
        throw FitError{FIT2ST_ML_ERR_ARGUMENT};
    }
    const size_t q = p + 1; /* intercept, then one weight per input */
    const Scaler sc = makeScaler(x, idx);
    std::vector<double> beta(q, 0.0);
    std::vector<double> f(q, 0.0);
    const int iterations = classification ? kLogisticIterations : 1;
    bool converged = !classification;

    for (int it = 0; it < iterations; ++it) {
        std::vector<double> a(q * q, 0.0);
        std::vector<double> b(q, 0.0);
        for (size_t r : idx) {
            f[0] = 1.0;
            for (size_t c = 0; c < p; ++c) {
                f[c + 1] = (x.at(r, c) - sc.mean[c]) / sc.sd[c];
            }
            double w = 1.0;
            double z = y[r];
            if (classification) {
                double eta = 0.0;
                for (size_t c = 0; c < q; ++c) {
                    eta += beta[c] * f[c];
                }
                const double pr = sigmoid(eta);
                w = std::max(pr * (1.0 - pr), kHessianFloor);
                z = eta + (y[r] - pr) / w;
            }
            for (size_t i = 0; i < q; ++i) {
                b[i] += w * f[i] * z;
                for (size_t j = 0; j < q; ++j) {
                    a[i * q + j] += w * f[i] * f[j];
                }
            }
        }
        for (size_t j = 1; j < q; ++j) { /* the intercept is not penalised */
            a[j * q + j] += ridge;
        }
        std::vector<double> next;
        if (!solveSpd(a, b, q, next)) {
            /* Without a penalty a failed factorisation means dependent columns. */
            throw FitError{ridge == 0.0 ? FIT2ST_ML_ERR_SINGULAR : FIT2ST_ML_ERR_NUMERIC};
        }
        double change = 0.0;
        for (size_t c = 0; c < q; ++c) {
            change = std::max(change, std::fabs(next[c] - beta[c]));
        }
        beta = next;
        if (classification && change < kLogisticTolerance) {
            converged = true;
            break;
        }
    }
    if (!converged) throw FitError{FIT2ST_ML_ERR_NUMERIC};

    /* Fold the standardisation into raw-input weights. */
    Fitted m;
    m.kind = kKindLinear;
    m.weights.assign(q, 0.0f);
    double bias = beta[0];
    for (size_t j = 0; j < p; ++j) {
        const double w = beta[j + 1] / sc.sd[j];
        m.weights[j + 1] = checkedFloat(w);
        bias -= w * sc.mean[j];
    }
    m.weights[0] = checkedFloat(bias);
    return m;
}

/* ---------- Tree growing (CART and the boosting base learner) ---------- */

/* Walks one tree for one row, the same rule as fit2st_evaluate(). */
double walkTree(const std::vector<fit2st_node> &nodes, int32_t root, const double *row) {
    int32_t i = root;
    while (nodes[static_cast<size_t>(i)].feature >= 0) {
        const fit2st_node &nd = nodes[static_cast<size_t>(i)];
        i = row[nd.feature] <= nd.threshold ? nd.left : nd.right;
    }
    return nodes[static_cast<size_t>(i)].value;
}

enum class LeafRule {
    Ratio,         /* sum(g) / sum(h): mean for regression, Newton step for boosting */
    SmoothedLogit, /* log-odds of the smoothed class-1 share (CART classification) */
};

struct TreeSpec {
    int maxDepth;
    size_t minLeaf;
    LeafRule leaf;
    /* A split must gain at least this much. It is relative to the total
       size of the targets of the tree's rows, so units do not matter, and it
       lies far above the rounding noise of a block of equal targets. */
    double minGain;
};

/* kMinGain times the sum of g^2 / h: the unit-free gain floor of one tree. */
double gainFloor(const std::vector<double> &g, const std::vector<double> &h,
                 const std::vector<size_t> &rows) {
    double total = 0.0;
    for (size_t r : rows) {
        total += g[r] * g[r] / std::max(h[r], kHessianFloor);
    }
    return kMinGain * total;
}

double leafValue(double gSum, double hSum, LeafRule rule) {
    if (rule == LeafRule::SmoothedLogit) {
        return logit((gSum + 0.5) / (hSum + 1.0));
    }
    return gSum / std::max(hSum, kHessianFloor);
}

/* Grows the subtree for rows[lo, hi) and returns its node index. Each split
   maximises G_left^2/H_left + G_right^2/H_right - G^2/H, where g is the
   gradient and h the hessian; with h = 1 this is the squared-error reduction.
   Node indices are absolute, so a tree is addressed by its root index. */
int32_t growNode(const Matrix &x, const std::vector<double> &g, const std::vector<double> &h,
                 const TreeSpec &spec, std::vector<fit2st_node> &nodes,
                 std::vector<size_t> &rows, size_t lo, size_t hi, int depth) {
    const size_t n = hi - lo;
    double gSum = 0.0;
    double hSum = 0.0;
    for (size_t i = lo; i < hi; ++i) {
        gSum += g[rows[i]];
        hSum += h[rows[i]];
    }
    const auto me = static_cast<int32_t>(nodes.size());
    nodes.push_back(fit2st_node{-1, -1, -1, 0.0f, 0.0f});
    nodes[static_cast<size_t>(me)].value = checkedFloat(leafValue(gSum, hSum, spec.leaf));

    if (depth >= spec.maxDepth || n < 2 * spec.minLeaf || hSum <= kHessianFloor) {
        return me;
    }

    int bestFeature = -1;
    double bestThreshold = 0.0;
    double bestGain = spec.minGain;
    std::vector<size_t> order(rows.begin() + static_cast<std::ptrdiff_t>(lo),
                              rows.begin() + static_cast<std::ptrdiff_t>(hi));
    const double parentScore = gSum * gSum / hSum;
    for (size_t f = 0; f < x.cols; ++f) {
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return x.at(a, f) < x.at(b, f); });
        double gLeft = 0.0;
        double hLeft = 0.0;
        for (size_t i = 0; i + 1 < n; ++i) {
            gLeft += g[order[i]];
            hLeft += h[order[i]];
            const double v = x.at(order[i], f);
            const double vNext = x.at(order[i + 1], f);
            if (v == vNext) {
                continue; /* cannot split between equal values */
            }
            const size_t nLeft = i + 1;
            const size_t nRight = n - nLeft;
            if (nLeft < spec.minLeaf || nRight < spec.minLeaf) {
                continue;
            }
            const double gRight = gSum - gLeft;
            const double hRight = hSum - hLeft;
            if (hLeft <= kHessianFloor || hRight <= kHessianFloor) {
                continue;
            }
            const double gain = gLeft * gLeft / hLeft + gRight * gRight / hRight - parentScore;
            if (gain > bestGain) {
                /* Midpoint as a float; a row goes left when value <= threshold,
                   so the threshold must stay in [v, vNext). */
                double thr = static_cast<float>(0.5 * (v + vNext));
                if (thr >= vNext) {
                    thr = v;
                }
                bestGain = gain;
                bestFeature = static_cast<int>(f);
                bestThreshold = thr;
            }
        }
    }
    if (bestFeature < 0) {
        return me;
    }

    const auto feature = static_cast<size_t>(bestFeature);
    const double thr = bestThreshold;
    const auto split = static_cast<size_t>(
        std::stable_partition(rows.begin() + static_cast<std::ptrdiff_t>(lo),
                              rows.begin() + static_cast<std::ptrdiff_t>(hi),
                              [&](size_t r) { return x.at(r, feature) <= thr; }) -
        rows.begin());
    const int32_t left = growNode(x, g, h, spec, nodes, rows, lo, split, depth + 1);
    const int32_t right = growNode(x, g, h, spec, nodes, rows, split, hi, depth + 1);
    fit2st_node &nd = nodes[static_cast<size_t>(me)];
    nd.feature = bestFeature;
    nd.threshold = static_cast<float>(thr);
    nd.left = left;
    nd.right = right;
    return me;
}

/* ---------- Single CART tree ---------- */

Fitted fitTree(const Matrix &x, const std::vector<double> &y, const std::vector<size_t> &idx,
               bool classification) {
    std::vector<double> g(x.rows, 0.0);
    std::vector<double> h(x.rows, 1.0);
    for (size_t r : idx) {
        g[r] = y[r];
    }
    const TreeSpec spec{kTreeDepth, minLeafFor(idx.size()),
                        classification ? LeafRule::SmoothedLogit : LeafRule::Ratio,
                        gainFloor(g, h, idx)};
    std::vector<size_t> rows = idx;
    Fitted m;
    m.kind = kKindTree;
    const int32_t root = growNode(x, g, h, spec, m.nodes, rows, 0, rows.size(), 0);
    m.roots.push_back(root);
    return m;
}

/* ---------- Gradient boosting ---------- */

Fitted fitBoost(const Matrix &x, const std::vector<double> &y, const std::vector<size_t> &idx,
                bool classification) {
    const size_t n = idx.size();
    const size_t nVal = std::max<size_t>(1, n / 5);
    const size_t nFit = n - nVal; /* idx is in time order: fit first, validation last */
    const std::vector<size_t> fit(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(nFit));

    double sum = 0.0;
    for (size_t r : fit) {
        sum += y[r];
    }
    const auto nf = static_cast<double>(nFit);
    const double bias0 = classification ? logit((sum + 0.5) / (nf + 1.0)) : sum / nf;

    std::vector<double> score(x.rows, bias0);
    std::vector<double> g(x.rows, 0.0);
    std::vector<double> h(x.rows, 1.0);
    TreeSpec spec{kBoostDepth, minLeafFor(nFit), LeafRule::Ratio, 0.0};

    Fitted m;
    m.kind = kKindBoost;
    m.bias = checkedFloat(bias0);
    m.shrinkage = static_cast<float>(kShrinkage);

    double best = std::numeric_limits<double>::infinity();
    size_t bestTrees = 0;
    size_t bestNodes = 0;
    int stale = 0;
    for (int t = 0; t < kMaxTrees; ++t) {
        for (size_t r : fit) {
            if (classification) {
                const double p = sigmoid(score[r]);
                g[r] = y[r] - p;
                h[r] = std::max(p * (1.0 - p), kHessianFloor);
            } else {
                g[r] = y[r] - score[r];
            }
        }
        spec.minGain = gainFloor(g, h, fit);
        std::vector<size_t> rows = fit;
        const int32_t root = growNode(x, g, h, spec, m.nodes, rows, 0, rows.size(), 0);
        m.roots.push_back(root);
        for (size_t r : idx) {
            score[r] += kShrinkage * walkTree(m.nodes, root, x.row(r));
        }

        double loss = 0.0;
        for (size_t i = nFit; i < n; ++i) {
            const size_t r = idx[i];
            loss += classification ? logLoss(score[r], y[r]) : square(y[r] - score[r]);
        }
        loss /= static_cast<double>(nVal);
        if (!std::isfinite(loss)) {
            throw FitError{FIT2ST_ML_ERR_NUMERIC};
        }
        if (loss < best) {
            best = loss;
            bestTrees = m.roots.size();
            bestNodes = m.nodes.size();
            stale = 0;
        } else if (++stale >= kBoostPatience) {
            break;
        }
    }
    /* Keep the trees up to the best validation point (at least one tree). */
    m.roots.resize(bestTrees);
    m.nodes.resize(bestNodes);
    return m;
}

/* ---------- One-hidden-layer MLP ---------- */

/* Parameter layout while training: W1 (kHidden by p, row-major), b1 (kHidden),
   w2 (kHidden), b2. */
struct MlpIndex {
    size_t p;
    size_t w1(size_t j, size_t k) const { return j * p + k; }
    size_t b1(size_t j) const { return kHidden * p + j; }
    size_t w2(size_t j) const { return kHidden * p + kHidden + j; }
    size_t b2() const { return kHidden * p + 2 * kHidden; }
    size_t count() const { return kHidden * p + 2 * kHidden + 1; }
};

double mlpForward(const std::vector<double> &th, const MlpIndex &ix, const double *z,
                  double *hidden) {
    double o = th[ix.b2()];
    for (size_t j = 0; j < kHidden; ++j) {
        double a = th[ix.b1(j)];
        for (size_t k = 0; k < ix.p; ++k) {
            a += th[ix.w1(j, k)] * z[k];
        }
        hidden[j] = std::tanh(a);
        o += th[ix.w2(j)] * hidden[j];
    }
    return o;
}

Fitted fitMlp(const Matrix &x, const std::vector<double> &y, const std::vector<size_t> &idx,
              bool classification, uint64_t seed) {
    const size_t p = x.cols;
    const MlpIndex ix{p};
    const size_t n = idx.size();
    const size_t nVal = std::max<size_t>(1, n / 5);
    const size_t nFit = n - nVal;
    const std::vector<size_t> fit(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(nFit));

    const Scaler sc = makeScaler(x, fit);
    std::vector<double> z(x.rows * p, 0.0);
    for (size_t r : idx) {
        for (size_t c = 0; c < p; ++c) {
            z[r * p + c] = (x.at(r, c) - sc.mean[c]) / sc.sd[c];
        }
    }

    /* Standardised target for regression; classification keeps 0 and 1. */
    double ym = 0.0;
    double ys = 1.0;
    std::vector<double> t(x.rows, 0.0);
    if (!classification) {
        for (size_t r : fit) {
            ym += y[r];
        }
        ym /= static_cast<double>(nFit);
        double var = 0.0;
        for (size_t r : fit) {
            var += square(y[r] - ym);
        }
        ys = std::sqrt(var / static_cast<double>(nFit));
        bool flat = true;
        for (size_t r : fit) flat = flat && y[r] == y[fit[0]];
        if (flat || !(ys > 0.0)) {
            ys = 1.0; /* constant target: nothing to scale */
        }
    }
    for (size_t r : idx) {
        t[r] = classification ? y[r] : (y[r] - ym) / ys;
    }

    Rng rng{seed};
    std::vector<double> th(ix.count(), 0.0);
    const double a1 = std::sqrt(6.0 / static_cast<double>(p + kHidden));
    const double a2 = std::sqrt(6.0 / static_cast<double>(kHidden + 1));
    for (size_t j = 0; j < kHidden; ++j) {
        for (size_t k = 0; k < p; ++k) {
            th[ix.w1(j, k)] = (2.0 * rng.uniform() - 1.0) * a1;
        }
        th[ix.w2(j)] = (2.0 * rng.uniform() - 1.0) * a2;
    }

    std::vector<double> mom(th.size(), 0.0);
    std::vector<double> vel(th.size(), 0.0);
    std::vector<double> grad(th.size(), 0.0);
    std::vector<double> best = th;
    double bestLoss = std::numeric_limits<double>::infinity();
    int stale = 0;
    std::array<double, kHidden> hidden{};
    const auto nf = static_cast<double>(nFit);
    const auto nv = static_cast<double>(nVal);

    for (int epoch = 1; epoch <= kMlpEpochs; ++epoch) {
        std::fill(grad.begin(), grad.end(), 0.0);
        for (size_t r : fit) {
            const double *zr = z.data() + r * p;
            const double o = mlpForward(th, ix, zr, hidden.data());
            const double d = (classification ? sigmoid(o) - y[r] : o - t[r]) / nf;
            grad[ix.b2()] += d;
            for (size_t j = 0; j < kHidden; ++j) {
                grad[ix.w2(j)] += d * hidden[j];
                const double dh = d * th[ix.w2(j)] * (1.0 - hidden[j] * hidden[j]);
                grad[ix.b1(j)] += dh;
                for (size_t k = 0; k < p; ++k) {
                    grad[ix.w1(j, k)] += dh * zr[k];
                }
            }
        }
        const double c1 = 1.0 - std::pow(kAdamBeta1, epoch);
        const double c2 = 1.0 - std::pow(kAdamBeta2, epoch);
        for (size_t i = 0; i < th.size(); ++i) {
            mom[i] = kAdamBeta1 * mom[i] + (1.0 - kAdamBeta1) * grad[i];
            vel[i] = kAdamBeta2 * vel[i] + (1.0 - kAdamBeta2) * grad[i] * grad[i];
            th[i] -= kMlpLearningRate * (mom[i] / c1) / (std::sqrt(vel[i] / c2) + kAdamEpsilon);
        }

        double loss = 0.0;
        for (size_t i = nFit; i < n; ++i) {
            const size_t r = idx[i];
            const double o = mlpForward(th, ix, z.data() + r * p, hidden.data());
            loss += classification ? logLoss(o, y[r]) : square(o - t[r]);
        }
        loss /= nv;
        if (!std::isfinite(loss)) {
            throw FitError{FIT2ST_ML_ERR_NUMERIC};
        }
        if (loss < bestLoss) {
            bestLoss = loss;
            best = th;
            stale = 0;
        } else if (++stale >= kMlpPatience) {
            break;
        }
    }

    /* Fold the standardisation and the target scale into raw-input weights.
       Hidden unit j: b1 - sum(W * mean / sd) + sum((W / sd) * x). The output
       is ym + ys * (raw output) for regression. */
    Fitted m;
    m.kind = kKindMlp;
    const size_t block = p + 1;
    m.weights.assign(kHidden * block + 1 + kHidden, 0.0f);
    for (size_t j = 0; j < kHidden; ++j) {
        double bias = best[ix.b1(j)];
        for (size_t k = 0; k < p; ++k) {
            const double w = best[ix.w1(j, k)] / sc.sd[k];
            m.weights[j * block + 1 + k] = checkedFloat(w);
            bias -= w * sc.mean[k];
        }
        m.weights[j * block] = checkedFloat(bias);
    }
    const size_t outIdx = kHidden * block;
    m.weights[outIdx] = checkedFloat(ym + ys * best[ix.b2()]);
    for (size_t j = 0; j < kHidden; ++j) {
        m.weights[outIdx + 1 + j] = checkedFloat(ys * best[ix.w2(j)]);
    }
    return m;
}

/* ---------- Conditioning of the input columns ---------- */

struct Diagnostic {
    int32_t kind;
    int32_t column;
    int32_t other;
    double value;
};

/* Finds columns that make a least-squares fit unreliable: constant columns,
   copies, combinations of earlier columns, and too few rows. The columns are
   standardised and taken in order through a Cholesky factorisation of their
   correlation matrix; a column whose unexplained share of variance is below
   kDependentTolerance is a combination of the columns before it. */
std::vector<Diagnostic> diagnoseColumns(const Matrix &x, const std::vector<size_t> &idx) {
    std::vector<Diagnostic> found;
    const size_t n = idx.size();
    std::vector<size_t> live;
    for (size_t c = 0; c < x.cols; ++c) {
        if (columnConstant(x, idx, c)) {
            found.push_back({FIT2ST_ML_DIAG_CONSTANT, static_cast<int32_t>(c), -1, 0.0});
        } else {
            live.push_back(c);
        }
    }
    if (live.size() >= n) { /* centred columns span at most n - 1 directions */
        found.push_back({FIT2ST_ML_DIAG_TOO_FEW_ROWS, -1, -1, static_cast<double>(n)});
        return found;
    }
    const Scaler sc = makeScaler(x, idx);
    std::vector<std::vector<double>> z(live.size(), std::vector<double>(n));
    for (size_t k = 0; k < live.size(); ++k) {
        for (size_t i = 0; i < n; ++i) {
            z[k][i] = (x.at(idx[i], live[k]) - sc.mean[live[k]]) / sc.sd[live[k]];
        }
    }
    auto correlation = [&](size_t a, size_t b) {
        double dot = 0.0;
        for (size_t i = 0; i < n; ++i) dot += z[a][i] * z[b][i];
        return dot / static_cast<double>(n);
    };
    std::vector<size_t> accepted;            /* positions in `live` */
    std::vector<std::vector<double>> lower;  /* Cholesky rows of the accepted columns */
    for (size_t k = 0; k < live.size(); ++k) {
        const size_t m = accepted.size();
        std::vector<double> y(m, 0.0);
        double explained = 0.0;
        for (size_t i = 0; i < m; ++i) {
            double s = correlation(k, accepted[i]);
            for (size_t j = 0; j < i; ++j) s -= lower[i][j] * y[j];
            y[i] = s / lower[i][i];
            explained += y[i] * y[i];
        }
        const double rest = 1.0 - explained;
        if (rest < kDependentTolerance) {
            std::vector<double> coef(m, 0.0); /* weights of column k on the accepted columns */
            for (size_t ii = m; ii-- > 0;) {
                double s = y[ii];
                for (size_t j = ii + 1; j < m; ++j) s -= lower[j][ii] * coef[j];
                coef[ii] = s / lower[ii][ii];
            }
            size_t partner = 0;
            for (size_t i = 1; i < m; ++i) {
                if (std::fabs(coef[i]) > std::fabs(coef[partner]) * (1.0 + 1e-9)) partner = i;
            }
            const double corr = correlation(k, accepted[partner]);
            const bool duplicate = std::fabs(corr) >= kDuplicateCorrelation;
            found.push_back({duplicate ? FIT2ST_ML_DIAG_DUPLICATE : FIT2ST_ML_DIAG_DEPENDENT,
                             static_cast<int32_t>(live[k]),
                             static_cast<int32_t>(live[accepted[partner]]),
                             duplicate ? corr : 1.0 - rest});
        } else {
            y.push_back(std::sqrt(rest));
            lower.push_back(y);
            accepted.push_back(k);
        }
    }
    return found;
}

void storeConditioning(const std::vector<Diagnostic> &found, fit2st_ml_conditioning *out) {
    out->count = 0;
    for (const Diagnostic &d : found) {
        if (out->count >= FIT2ST_ML_MAX_DIAGNOSTICS) break;
        out->items[out->count++] = fit2st_ml_diagnostic{d.kind, d.column, d.other, d.value};
    }
}

/* ---------- Prediction in the core representation (for scoring) ---------- */

/* Runs a fitted model through fit2st_evaluate(), the single-precision code that
   runs on the device, so that every score is the score of the deployed model.
   Ranges are open: scoring must not depend on the training range. A failure of
   the evaluator throws, which fails the whole candidate; it is never turned
   into a prediction. */
class CoreEvaluator {
public:
    CoreEvaluator(const Fitted &m, size_t p)
        : minimum_(p, std::numeric_limits<float>::lowest()),
          maximum_(p, std::numeric_limits<float>::max()), input_(p) {
        model_.kind = m.kind;
        model_.inputs = p;
        model_.minimum = minimum_.data();
        model_.maximum = maximum_.data();
        model_.weights = m.weights.data();
        model_.weights_len = m.weights.size();
        model_.nodes = m.nodes.data();
        model_.nodes_len = m.nodes.size();
        model_.roots = m.roots.data();
        model_.roots_len = m.roots.size();
        model_.bias = m.bias;
        model_.shrinkage = m.shrinkage;
    }
    CoreEvaluator(const CoreEvaluator &) = delete;
    CoreEvaluator &operator=(const CoreEvaluator &) = delete;

    double operator()(const double *row) {
        for (size_t i = 0; i < input_.size(); ++i) input_[i] = static_cast<float>(row[i]);
        float output = 0.0f;
        int32_t range = 0;
        if (fit2st_evaluate(&model_, input_.data(), input_.size(), &output, &range) != 0)
            throw FitError{FIT2ST_ML_ERR_NUMERIC};
        return output;
    }

private:
    std::vector<float> minimum_, maximum_, input_;
    fit2st_model model_{};
};

Fitted fitKind(int kind, const Matrix &x, const std::vector<double> &y,
               const std::vector<size_t> &idx, bool classification, double ridge, uint64_t seed) {
    switch (kind) {
    case kKindLinear:
        return fitLinear(x, y, idx, classification, ridge);
    case kKindTree:
        return fitTree(x, y, idx, classification);
    case kKindBoost:
        return fitBoost(x, y, idx, classification);
    case kKindMlp:
        return fitMlp(x, y, idx, classification, seed);
    default:
        throw FitError{FIT2ST_ML_ERR_ARGUMENT};
    }
}

/* Score on the rows: R2 for regression, accuracy for classification. The model
   is evaluated in single precision, as it runs in the plant. R2 is computed on
   the target divided by its spread in the rows, so it does not depend on the
   units of the target. Only a target that never changes is the constant case:
   there the score is 1 when every prediction matches it to float precision. */
double foldScore(const Fitted &m, const Matrix &x, const std::vector<double> &y,
                 const std::vector<size_t> &test, bool classification) {
    CoreEvaluator evaluate(m, x.cols);
    const auto n = static_cast<double>(test.size());
    if (classification) {
        size_t correct = 0;
        for (size_t r : test) {
            const bool predicted = evaluate(x.row(r)) >= 0.0;
            correct += (predicted == (y[r] == 1.0)) ? 1 : 0;
        }
        return static_cast<double>(correct) / n;
    }
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    double mean = 0.0;
    for (size_t r : test) {
        lo = std::min(lo, y[r]);
        hi = std::max(hi, y[r]);
        mean += y[r];
    }
    mean /= n;
    std::vector<double> predicted;
    predicted.reserve(test.size());
    for (size_t r : test) predicted.push_back(evaluate(x.row(r)));
    if (lo == hi) {
        const double tolerance = 4.0 * std::numeric_limits<float>::epsilon() * std::fabs(lo);
        for (double v : predicted) {
            if (std::fabs(v - lo) > tolerance) return 0.0;
        }
        return 1.0;
    }
    const double spread = hi - lo;
    double sse = 0.0;
    double sst = 0.0;
    for (size_t i = 0; i < test.size(); ++i) {
        sse += square((y[test[i]] - predicted[i]) / spread);
        sst += square((y[test[i]] - mean) / spread);
    }
    return 1.0 - sse / sst;
}

void requireBothClasses(const std::vector<double> &y, const std::vector<size_t> &idx) {
    bool zero = false;
    bool one = false;
    for (size_t r : idx) {
        zero = zero || y[r] == 0.0;
        one = one || y[r] == 1.0;
    }
    if (!zero || !one) {
        throw FitError{FIT2ST_ML_ERR_DATA};
    }
}

/* Blocked CV: fold f tests the f-th contiguous block of rows, trains on the
   rest. A candidate that fails numerically is marked unavailable (and the
   others go on); only data errors stop the whole choice. */
void scoreCandidates(const Matrix &x, const std::vector<double> &y, const std::vector<size_t> &idx,
                     bool classification, double ridge, uint64_t seed, bool linearBlocked,
                     fit2st_ml_candidates &cand) {
    const size_t n = idx.size();
    for (int kind = kKindLinear; kind <= kKindMlp; ++kind) {
        const auto k = static_cast<size_t>(kind - 1);
        if (kind == kKindLinear && linearBlocked) {
            cand.status[k] = FIT2ST_ML_CAND_SINGULAR;
            continue;
        }
        std::array<double, kFolds> fold{};
        int32_t status = FIT2ST_ML_CAND_SCORED;
        for (size_t f = 0; f < kFolds && status == FIT2ST_ML_CAND_SCORED; ++f) {
            const size_t lo = f * n / kFolds;
            const size_t hi = (f + 1) * n / kFolds;
            std::vector<size_t> train;
            std::vector<size_t> test;
            for (size_t i = 0; i < n; ++i) {
                (i >= lo && i < hi ? test : train).push_back(idx[i]);
            }
            if (classification) {
                requireBothClasses(y, train);
            }
            try {
                const Fitted m = fitKind(kind, x, y, train, classification, ridge, seed);
                fold[f] = foldScore(m, x, y, test, classification);
                if (!std::isfinite(fold[f])) throw FitError{FIT2ST_ML_ERR_NUMERIC};
            } catch (const FitError &e) {
                if (e.status == FIT2ST_ML_ERR_SINGULAR) {
                    status = FIT2ST_ML_CAND_SINGULAR;
                } else if (e.status == FIT2ST_ML_ERR_NUMERIC) {
                    status = FIT2ST_ML_CAND_FAILED;
                } else {
                    throw;
                }
            }
        }
        cand.status[k] = status;
        if (status != FIT2ST_ML_CAND_SCORED) continue;
        double mean = 0.0;
        for (double s : fold) {
            mean += s;
        }
        mean /= static_cast<double>(kFolds);
        double var = 0.0;
        for (double s : fold) {
            var += square(s - mean);
        }
        var /= static_cast<double>(kFolds - 1);
        cand.mean[k] = mean;
        cand.se[k] = std::sqrt(var / static_cast<double>(kFolds));
    }
}

/* The best mean, then the simplest model within one standard error of it,
   among the candidates that are scored and not too large. */
int selectKind(const fit2st_ml_candidates &cand) {
    int best = -1;
    for (int k = 0; k < 4; ++k) {
        if (cand.status[k] != FIT2ST_ML_CAND_SCORED) continue;
        if (best < 0 || cand.mean[k] > cand.mean[best]) best = k;
    }
    if (best < 0) {
        for (int k = 0; k < 4; ++k) {
            if (cand.status[k] == FIT2ST_ML_CAND_TOO_LARGE) throw FitError{FIT2ST_ML_ERR_SIZE};
        }
        for (int k = 0; k < 4; ++k) {
            if (cand.status[k] == FIT2ST_ML_CAND_SINGULAR) throw FitError{FIT2ST_ML_ERR_SINGULAR};
        }
        throw FitError{FIT2ST_ML_ERR_NUMERIC};
    }
    const double threshold = cand.mean[best] - cand.se[best];
    for (int k = 0; k < 4; ++k) {
        if (cand.status[k] == FIT2ST_ML_CAND_SCORED && cand.mean[k] >= threshold) {
            return k + kKindLinear;
        }
    }
    return best + kKindLinear; /* unreachable: best qualifies */
}

/* Validates the boundary inputs and copies them into the float Matrix. */
Matrix toMatrix(const double *x, size_t rows, size_t inputs) {
    Matrix m;
    m.rows = rows;
    m.cols = inputs;
    m.v.resize(rows * inputs);
    for (size_t i = 0; i < rows * inputs; ++i) {
        /* Outside the float range the conversion below would be undefined. */
        if (!std::isfinite(x[i]) || std::fabs(x[i]) > std::numeric_limits<float>::max()) {
            throw FitError{FIT2ST_ML_ERR_ARGUMENT};
        }
        m.v[i] = static_cast<double>(static_cast<float>(x[i]));
    }
    return m;
}

bool validOptions(const fit2st_ml_options *o) {
    const bool modelOk = o->model >= FIT2ST_ML_AUTO && o->model <= kKindMlp;
    const bool classOk = o->classification == 0 || o->classification == 1;
    const bool ridgeOk = std::isfinite(o->ridge) && o->ridge >= 0.0;
    return modelOk && classOk && ridgeOk;
}

/* True when rows * inputs values, the (inputs + 1) squared normal equations and
   their byte counts all fit in size_t. Checked before any memory is touched. */
bool sizesFit(size_t rows, size_t inputs) {
    if (inputs == 0 || inputs > FIT2ST_ML_MAX_INPUTS) return false;
    const size_t q = inputs + 1;
    if (q > std::numeric_limits<size_t>::max() / q) return false;
    if (q * q > std::numeric_limits<size_t>::max() / sizeof(double)) return false;
    if (rows > std::numeric_limits<size_t>::max() / inputs) return false;
    return rows * inputs <= std::numeric_limits<size_t>::max() / sizeof(double);
}

int trainImpl(const double *x, const double *y, size_t rows, size_t inputs,
              const fit2st_ml_options *o, const fit2st_ml_buffers *b, fit2st_ml_result *out) {
    if (!x || !y || !o || !b || !out || rows == 0 || inputs == 0 || !validOptions(o)) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    if (!b->minimum || !b->maximum || !b->weights || !b->nodes || !b->roots) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    if (!sizesFit(rows, inputs)) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    if (inputs > b->inputs_cap) {
        return FIT2ST_ML_ERR_CAPACITY;
    }
    if (rows < kMinRows) {
        return FIT2ST_ML_ERR_DATA;
    }
    const bool classification = o->classification == 1;
    for (size_t r = 0; r < rows; ++r) {
        if (!std::isfinite(y[r])) {
            return FIT2ST_ML_ERR_ARGUMENT;
        }
        if (classification && y[r] != 0.0 && y[r] != 1.0) {
            return FIT2ST_ML_ERR_ARGUMENT;
        }
    }

    try {
        const Matrix mx = toMatrix(x, rows, inputs);
        const std::vector<double> yy(y, y + rows);
        std::vector<size_t> all(rows);
        for (size_t r = 0; r < rows; ++r) {
            all[r] = r;
        }
        if (classification) {
            requireBothClasses(yy, all);
        }

        const std::vector<Diagnostic> diagnostics = diagnoseColumns(mx, all);
        /* Without a penalty, dependent columns leave the linear fit with no unique answer. */
        const bool linearBlocked = o->ridge == 0.0 && !diagnostics.empty();

        fit2st_ml_candidates cand{};
        int kind = o->model;
        const bool autoChoice = kind == FIT2ST_ML_AUTO;
        if (autoChoice) {
            scoreCandidates(mx, yy, all, classification, o->ridge, o->seed, linearBlocked, cand);
        } else if (kind == kKindLinear && linearBlocked) {
            storeConditioning(diagnostics, &out->conditioning);
            return FIT2ST_ML_ERR_SINGULAR;
        }
        Fitted chosen;
        for (;;) {
            if (autoChoice) kind = selectKind(cand);
            try {
                chosen = fitKind(kind, mx, yy, all, classification, o->ridge, o->seed);
            } catch (const FitError &e) {
                /* A model that fails on all rows is dropped from the choice, like one that
                   failed in a fold. An explicitly requested model reports its failure. */
                if (!autoChoice || (e.status != FIT2ST_ML_ERR_NUMERIC &&
                                    e.status != FIT2ST_ML_ERR_SINGULAR)) throw;
                cand.status[kind - 1] = e.status == FIT2ST_ML_ERR_SINGULAR
                                            ? FIT2ST_ML_CAND_SINGULAR : FIT2ST_ML_CAND_FAILED;
                continue;
            }
            if (o->max_nodes != 0 && chosen.nodes.size() > o->max_nodes) {
                if (!autoChoice) {
                    return FIT2ST_ML_ERR_SIZE;
                }
                cand.status[kind - 1] = FIT2ST_ML_CAND_TOO_LARGE;
                continue;
            }
            break;
        }

        if (!std::isfinite(chosen.bias) || !std::isfinite(chosen.shrinkage)) {
            return FIT2ST_ML_ERR_NUMERIC;
        }
        for (float weight : chosen.weights) {
            if (!std::isfinite(weight)) return FIT2ST_ML_ERR_NUMERIC;
        }
        for (const auto &node : chosen.nodes) {
            if (!std::isfinite(node.threshold) || !std::isfinite(node.value))
                return FIT2ST_ML_ERR_NUMERIC;
        }
        if (chosen.weights.size() > b->weights_cap || chosen.nodes.size() > b->nodes_cap ||
            chosen.roots.size() > b->roots_cap) {
            return FIT2ST_ML_ERR_CAPACITY;
        }
        for (size_t c = 0; c < inputs; ++c) {
            b->minimum[c] = std::numeric_limits<float>::max();
            b->maximum[c] = std::numeric_limits<float>::lowest();
        }
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < inputs; ++c) {
                const auto v = static_cast<float>(mx.at(r, c));
                b->minimum[c] = std::min(b->minimum[c], v);
                b->maximum[c] = std::max(b->maximum[c], v);
            }
        }
        std::copy(chosen.weights.begin(), chosen.weights.end(), b->weights);
        std::copy(chosen.nodes.begin(), chosen.nodes.end(), b->nodes);
        std::copy(chosen.roots.begin(), chosen.roots.end(), b->roots);

        out->model.kind = chosen.kind;
        out->model.inputs = inputs;
        out->model.minimum = b->minimum;
        out->model.maximum = b->maximum;
        out->model.weights = b->weights;
        out->model.weights_len = chosen.weights.size();
        out->model.nodes = b->nodes;
        out->model.nodes_len = chosen.nodes.size();
        out->model.roots = b->roots;
        out->model.roots_len = chosen.roots.size();
        out->model.bias = chosen.bias;
        out->model.shrinkage = chosen.shrinkage;
        out->output_is_logit = classification ? 1 : 0;
        out->cv_ran = autoChoice ? 1 : 0;
        out->cv = cand;
        storeConditioning(diagnostics, &out->conditioning);
        return FIT2ST_ML_OK;
    } catch (const FitError &e) {
        return e.status;
    } catch (const std::bad_alloc &) {
        return FIT2ST_ML_ERR_MEMORY;
    } catch (...) {
        return FIT2ST_ML_ERR_INTERNAL;
    }
}

/* ---------- Multiclass (one-vs-rest) training ---------- */

bool validMulticlassOptions(const fit2st_ml_multiclass_options *o) {
    if (!o || o->classification != 1) {
        return false;
    }
    if (o->classes < 2 || o->classes > 8) {
        return false;
    }
    const bool modelOk = o->model >= FIT2ST_ML_MULTICLASS_AUTO && o->model <= kKindMlp;
    const bool ridgeOk = std::isfinite(o->ridge) && o->ridge >= 0.0;
    return modelOk && ridgeOk;
}

int multiclassTrainImpl(const double *x, const double *y, size_t rows, size_t inputs,
                        const fit2st_ml_multiclass_options *o,
                        const fit2st_ml_multiclass_buffers *b,
                        fit2st_ml_multiclass_result *out) {
    if (!x || !y || !b || !out || rows == 0 || inputs == 0 || !validMulticlassOptions(o)) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    if (!b->minimum || !b->maximum || !b->weights || !b->nodes || !b->roots) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    if (!sizesFit(rows, inputs)) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    if (inputs > b->inputs_cap) {
        return FIT2ST_ML_ERR_CAPACITY;
    }
    if (rows < kMinRows) {
        return FIT2ST_ML_ERR_DATA;
    }

    const size_t classes = static_cast<size_t>(o->classes);

    try {
        std::vector<double> yy(y, y + rows);
        for (size_t r = 0; r < rows; ++r) {
            if (!std::isfinite(yy[r])) {
                return FIT2ST_ML_ERR_ARGUMENT;
            }
            /* Labels must be integers 0 .. classes-1. */
            if (yy[r] < 0.0 || yy[r] >= static_cast<double>(classes) ||
                yy[r] != std::floor(yy[r])) {
                return FIT2ST_ML_ERR_ARGUMENT;
            }
        }

        std::vector<size_t> counts(classes, 0);
        for (size_t r = 0; r < rows; ++r) {
            ++counts[static_cast<size_t>(yy[r])];
        }
        for (size_t c = 0; c < classes; ++c) {
            if (counts[c] == 0) {
                return FIT2ST_ML_ERR_DATA;
            }
        }
        fit2st_ml_options binOpts{};
        binOpts.classification = 1;
        binOpts.model = o->model;
        binOpts.ridge = o->ridge;
        binOpts.seed = o->seed;
        /* Each class gets an equal share of the node limit. */
        binOpts.max_nodes = o->max_nodes == 0 ? 0 : std::max<size_t>(1, o->max_nodes / classes);

        /* Estimate the largest model once, then reuse a scratch buffer set
           for every class. Unused capacity is harmless. */
        size_t wc = 0, nc = 0, rc = 0;
        if (fit2st_ml_capacity(inputs, &wc, &nc, &rc) != FIT2ST_ML_OK) {
            return FIT2ST_ML_ERR_ARGUMENT;
        }

        /* Stage the fit for one class into persistent internal storage.
           The internal fit writes into per-class staging vectors; no caller
           pointer is touched until every class has succeeded. */
        std::vector<double> binaryY(rows);
        std::vector<std::vector<float>> stageW(classes);
        std::vector<std::vector<fit2st_node>> stageN(classes);
        std::vector<std::vector<int32_t>> stageR(classes);
        std::vector<std::vector<float>> stageLoC(classes, std::vector<float>(inputs));
        std::vector<std::vector<float>> stageHiC(classes, std::vector<float>(inputs));
        std::vector<fit2st_ml_result> stageRes(classes);

        /* Reuse one set of scratch buffers for every fit. */
        std::vector<float> scratchW(wc);
        std::vector<fit2st_node> scratchNodes(nc);
        std::vector<int32_t> scratchRoots(rc);

        for (size_t c = 0; c < classes; ++c) {
            for (size_t r = 0; r < rows; ++r) {
                binaryY[r] = (yy[r] == static_cast<double>(c)) ? 1.0 : 0.0;
            }
            fit2st_ml_buffers scratch{};
            scratch.minimum = stageLoC[c].data();
            scratch.maximum = stageHiC[c].data();
            scratch.inputs_cap = inputs;
            scratch.weights = scratchW.data();
            scratch.weights_cap = scratchW.size();
            scratch.nodes = scratchNodes.data();
            scratch.nodes_cap = scratchNodes.size();
            scratch.roots = scratchRoots.data();
            scratch.roots_cap = scratchRoots.size();
            const int st = fit2st_ml_train(x, binaryY.data(), rows, inputs, &binOpts,
                                           &scratch, &stageRes[c]);
            if (st != FIT2ST_ML_OK) {
                if (st == FIT2ST_ML_ERR_SINGULAR) out->conditioning = stageRes[c].conditioning;
                return st;
            }
            const fit2st_model &m = stageRes[c].model;
            stageW[c].assign(scratchW.begin(), scratchW.begin() + m.weights_len);
            stageN[c].assign(scratchNodes.begin(), scratchNodes.begin() + m.nodes_len);
            stageR[c].assign(scratchRoots.begin(), scratchRoots.begin() + m.roots_len);
        }

        size_t totalW = 0, totalN = 0, totalR = 0;
        for (size_t c = 0; c < classes; ++c) {
            if (stageW[c].size() > std::numeric_limits<size_t>::max() - totalW ||
                stageN[c].size() > std::numeric_limits<size_t>::max() - totalN ||
                stageR[c].size() > std::numeric_limits<size_t>::max() - totalR) {
                return FIT2ST_ML_ERR_CAPACITY;
            }
            totalW += stageW[c].size();
            totalN += stageN[c].size();
            totalR += stageR[c].size();
        }
        if (totalW > b->weights_cap || totalN > b->nodes_cap || totalR > b->roots_cap) {
            return FIT2ST_ML_ERR_CAPACITY;
        }

        /* Single commit phase: write feature ranges (shared), then each model's
           weight/node/root blocks, then build result models. */
        for (size_t i = 0; i < inputs; ++i) {
            b->minimum[i] = stageLoC[0][i];
            b->maximum[i] = stageHiC[0][i];
        }
        size_t wPos = 0, nPos = 0, rPos = 0;
        for (size_t c = 0; c < classes; ++c) {
            std::copy(stageW[c].begin(), stageW[c].end(), b->weights + wPos);
            std::copy(stageN[c].begin(), stageN[c].end(), b->nodes + nPos);
            std::copy(stageR[c].begin(), stageR[c].end(), b->roots + rPos);

            fit2st_model &m = stageRes[c].model;
            m.minimum = b->minimum;
            m.maximum = b->maximum;
            m.weights = b->weights + wPos;
            m.weights_len = stageW[c].size();
            m.nodes = b->nodes + nPos;
            m.nodes_len = stageN[c].size();
            m.roots = b->roots + rPos;
            m.roots_len = stageR[c].size();

            wPos += stageW[c].size();
            nPos += stageN[c].size();
            rPos += stageR[c].size();
        }
        for (size_t c = 0; c < classes; ++c) {
            out->models[c] = stageRes[c].model;
            out->cv[c] = stageRes[c].cv;
        }
        out->cv_ran = stageRes[0].cv_ran;
        out->conditioning = stageRes[0].conditioning;
        out->output_is_logit = 1;
        return FIT2ST_ML_OK;
    } catch (const FitError &e) {
        return e.status;
    } catch (const std::bad_alloc &) {
        return FIT2ST_ML_ERR_MEMORY;
    } catch (...) {
        return FIT2ST_ML_ERR_INTERNAL;
    }
}

} /* namespace */

extern "C" {

int fit2st_ml_default_options(fit2st_ml_options *options) {
    if (!options) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    options->classification = 0;
    options->model = FIT2ST_ML_AUTO;
    options->ridge = 1.0;
    options->seed = 1;
    options->max_nodes = 0;
    return FIT2ST_ML_OK;
}

int fit2st_ml_capacity(size_t inputs, size_t *weights_cap, size_t *nodes_cap, size_t *roots_cap) {
    if (inputs == 0 || inputs > (std::numeric_limits<size_t>::max() - 17) / 8 ||
        !weights_cap || !nodes_cap || !roots_cap) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    /* MLP: 8 blocks of (1 + inputs), output bias, 8 output weights. */
    *weights_cap = kHidden * (inputs + 1) + 1 + kHidden;
    /* Boosting: kMaxTrees trees of at most 2^(depth+1) - 1 nodes each.
       A single CART tree needs fewer nodes than that. */
    *nodes_cap = static_cast<size_t>(kMaxTrees) * ((size_t{1} << (kBoostDepth + 1)) - 1);
    *roots_cap = static_cast<size_t>(kMaxTrees);
    return FIT2ST_ML_OK;
}

int fit2st_ml_train(const double *x, const double *y, size_t rows, size_t inputs,
                    const fit2st_ml_options *options, const fit2st_ml_buffers *buffers,
                    fit2st_ml_result *result) {
    try {
        return trainImpl(x, y, rows, inputs, options, buffers, result);
    } catch (...) {
        return FIT2ST_ML_ERR_INTERNAL; /* nothing may escape the C boundary */
    }
}

int fit2st_ml_multiclass_capacity(size_t inputs, int32_t classes,
                                   size_t *weights_cap, size_t *nodes_cap, size_t *roots_cap) {
    if (classes < 2 || classes > 8 || !weights_cap || !nodes_cap || !roots_cap) {
        return FIT2ST_ML_ERR_ARGUMENT;
    }
    size_t wc = 0, nc = 0, rc = 0;
    const int st = fit2st_ml_capacity(inputs, &wc, &nc, &rc);
    if (st != FIT2ST_ML_OK) {
        return st;
    }
    const size_t k = static_cast<size_t>(classes);
    if (wc > (std::numeric_limits<size_t>::max() - 1) / k ||
        nc > (std::numeric_limits<size_t>::max() - 1) / k ||
        rc > (std::numeric_limits<size_t>::max() - 1) / k) {
        return FIT2ST_ML_ERR_CAPACITY;
    }
    *weights_cap = wc * k;
    *nodes_cap = nc * k;
    *roots_cap = rc * k;
    return FIT2ST_ML_OK;
}

int fit2st_ml_multiclass_train(const double *x, const double *y, size_t rows, size_t inputs,
                                const fit2st_ml_multiclass_options *options,
                                const fit2st_ml_multiclass_buffers *buffers,
                                fit2st_ml_multiclass_result *result) {
    try {
        return multiclassTrainImpl(x, y, rows, inputs, options, buffers, result);
    } catch (...) {
        return FIT2ST_ML_ERR_INTERNAL; /* nothing may escape the C boundary */
    }
}

const char *fit2st_ml_multiclass_status_text(int status) {
    return fit2st_ml_status_text(status);
}

const char *fit2st_ml_status_text(int status) {
    switch (status) {
    case FIT2ST_ML_OK:
        return "ok";
    case FIT2ST_ML_ERR_ARGUMENT:
        return "bad argument: a null pointer, an option out of range, a non-finite value, or a class label outside the expected range";
    case FIT2ST_ML_ERR_CAPACITY:
        return "an output buffer is smaller than the model needs; size it with fit2st_ml_capacity() or fit2st_ml_multiclass_capacity()";
    case FIT2ST_ML_ERR_DATA:
        return "not enough data: at least 40 rows, and all classes present for classification";
    case FIT2ST_ML_ERR_NUMERIC:
        return "numerical failure: a fitted value is outside the single-precision range, or a solve did not converge";
    case FIT2ST_ML_ERR_MEMORY:
        return "out of memory during training";
    case FIT2ST_ML_ERR_INTERNAL:
        return "internal error during training";
    case FIT2ST_ML_ERR_SINGULAR:
        return "the linear fit has no unique answer: input columns are constant, copies of each other or too numerous for the rows (use a ridge above 0 or drop the columns)";
    case FIT2ST_ML_ERR_SIZE:
        return "the model needs more nodes than the size limit allows";
    default:
        return "unknown status";
    }
}

} /* extern "C" */
