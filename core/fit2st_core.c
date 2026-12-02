/* Yunus Emre Vurgun & Fable 5.2. MIT licence. */
#include "fit2st_core.h"
#include <math.h>
#include <stdint.h>

static int tree_value(const fit2st_model *m, int32_t root, const float *x, float *value) {
    size_t steps;
    int32_t at = root;
    for (steps = 0; steps < m->nodes_len; ++steps) {
        const fit2st_node *node;
        if (at < 0 || (size_t)at >= m->nodes_len) return -1;
        node = &m->nodes[at];
        if (node->feature == -1) {
            if (!isfinite(node->value)) return -1;
            *value = node->value;
            return 0;
        }
        if (node->feature < 0 || (size_t)node->feature >= m->inputs ||
            !isfinite(node->threshold)) return -1;
        at = x[node->feature] <= node->threshold ? node->left : node->right;
    }
    return -1;
}

int fit2st_evaluate(const fit2st_model *m, const float *x, size_t n,
                    float *out, int32_t *in_range) {
    size_t i, j;
    int32_t range = 1;
    float result = 0.0f;
    if (!m || !x || !out || !in_range || !m->minimum || !m->maximum ||
        m->inputs == 0 || n != m->inputs || m->inputs > (SIZE_MAX - 17) / 8) return -1;
    for (i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(m->minimum[i]) || !isfinite(m->maximum[i]) ||
            m->minimum[i] > m->maximum[i]) return -1;
        if (x[i] < m->minimum[i] || x[i] > m->maximum[i]) range = 0;
    }
    if (m->kind == FIT2ST_LINEAR) {
        if (!m->weights || m->weights_len != n + 1) return -1;
        result = m->weights[0];
        for (i = 0; i < n; ++i) result += m->weights[i + 1] * x[i];
    } else if (m->kind == FIT2ST_MLP) {
        size_t base = 8 * (n + 1);
        if (!m->weights || m->weights_len != base + 9) return -1;
        result = m->weights[base];
        for (i = 0; i < 8; ++i) {
            float hidden = m->weights[i * (n + 1)];
            for (j = 0; j < n; ++j) hidden += m->weights[i * (n + 1) + 1 + j] * x[j];
            if (!isfinite(hidden)) return -1;
            result += m->weights[base + 1 + i] * tanhf(hidden);
        }
    } else if (m->kind == FIT2ST_TREE || m->kind == FIT2ST_BOOST) {
        if (!m->nodes || !m->roots || m->nodes_len == 0 || m->roots_len == 0 ||
            (m->kind == FIT2ST_TREE && m->roots_len != 1)) return -1;
        if (m->kind == FIT2ST_BOOST && (!isfinite(m->bias) || !isfinite(m->shrinkage))) return -1;
        result = m->kind == FIT2ST_BOOST ? m->bias : 0.0f;
        for (i = 0; i < m->roots_len; ++i) {
            float leaf;
            if (tree_value(m, m->roots[i], x, &leaf) != 0) return -1;
            result += m->kind == FIT2ST_BOOST ? m->shrinkage * leaf : leaf;
        }
    } else return -1;
    if (!isfinite(result)) return -1;
    *out = result;
    *in_range = range;
    return 0;
}

int fit2st_classify(const fit2st_model *models, size_t classes,
                    const float *input, size_t input_len,
                    int32_t *class_index, int32_t *in_range) {
    size_t i;
    int32_t best_index = 0, all_in_range = 1;
    float best = 0.0f;
    if (!models || !input || !class_index || !in_range ||
        classes < 2 || classes > 8) return -1;
    for (i = 0; i < classes; ++i) {
        float score;
        int32_t range;
        if (fit2st_evaluate(&models[i], input, input_len, &score, &range) != 0)
            return -1;
        if (i == 0 || score > best) {
            best = score;
            best_index = (int32_t)i;
        }
        all_in_range = all_in_range && range;
    }
    *class_index = best_index;
    *in_range = all_in_range;
    return 0;
}
