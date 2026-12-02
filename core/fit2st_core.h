/* Yunus Emre Vurgun & Fable 5.2. MIT licence. */
#ifndef FIT2ST_CORE_H
#define FIT2ST_CORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t feature; /* -1 for a leaf */
    int32_t left, right;
    float threshold, value;
} fit2st_node;

enum { FIT2ST_LINEAR = 1, FIT2ST_TREE = 2, FIT2ST_BOOST = 3, FIT2ST_MLP = 4 };
typedef struct {
    int32_t kind;
    size_t inputs;
    const float *minimum, *maximum;
    /* Linear: bias then inputs weights. MLP: 8 blocks of bias and input
       weights, then output bias and 8 output weights. */
    const float *weights;
    size_t weights_len;
    /* Trees use absolute indices; roots identifies each tree. Boost sums
       the leaf values times shrinkage and adds bias. */
    const fit2st_node *nodes;
    size_t nodes_len;
    const int32_t *roots;
    size_t roots_len;
    float bias, shrinkage;
} fit2st_model;

/* Returns 0 on success, -1 for invalid input/model. No allocation.
   Outputs are unchanged on error. Input/output buffers must not overlap. */
int fit2st_evaluate(const fit2st_model *model, const float *input,
                    size_t input_len, float *output, int32_t *in_range);

/* One-vs-rest classifiers: highest score wins; ties choose the lowest index.
   Two to eight models; all outputs are unchanged on error. */
int fit2st_classify(const fit2st_model *models, size_t classes,
                    const float *input, size_t input_len,
                    int32_t *class_index, int32_t *in_range);
#ifdef __cplusplus
}
#endif
#endif
