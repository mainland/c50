/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_API_INTERNAL_H
#define C50_API_INTERNAL_H

#include <stdio.h>
#include <time.h>

#include <memory>

#include <c50/c50.hpp>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "c50_input.h"
#include "c50_locale.h"
#include "c50_output.h"
#include "c50_rng.h"

std::size_t c50_prediction_score_count(std::size_t rows, std::size_t columns);

struct c50_implicit_state;
struct _datablockrec;
struct _split_workspace;
union _attribute_value;
struct _def_elt;
struct _condrec;
struct _rulerec;
struct _rulesetrec;
struct _treerec;

#ifdef USEDOUBLE
typedef double c50_continuous_value;
#else
typedef float c50_continuous_value;
#endif

typedef struct
{
    int class_attribute;
    int label_attribute;
    int case_weight_attribute;
    int max_attribute;
    int max_class;
    int owned_class_names;
    int max_discrete_value;
    char unknown_class_name[2];
    char other_attribute_value_name[8];
    char **class_names;
    char **attribute_names;
    char ***attribute_value_names;
    int *max_attribute_value;
    char *special_status;
    struct _def_elt **attribute_definitions;
    int **attribute_definition_uses;
    c50_continuous_value *class_thresholds;
} c50_schema_state;

typedef struct
{
    union _attribute_value **records;
    union _attribute_value **saved_records;
    int max_case;
    struct _datablockrec *memory_blocks;
    int block_size;
    unsigned char *some_missing;
    unsigned char *some_not_applicable;
} c50_case_state;

typedef struct
{
    struct _treerec **raw;
    struct _treerec **pruned;
    struct _treerec *winnow;
    int trial;
    int max_tree;
    int printed_subtree_count;
    int printed_subtree_capacity;
    struct _treerec **printed_subtrees;
    std::vector<unsigned char> last_branches;
} c50_tree_state;

typedef struct
{
    struct _rulerec **rules;
    struct _rulesetrec **sets;
    int count;
    int capacity;
} c50_rule_state;

typedef struct
{
    float **matrix;
    float **normalized_matrix;
    float *weight_multipliers;
    unsigned char unit_weights;
    unsigned char weighted;
} c50_cost_state;

/* Frees partially constructed split scratch without consulting the context. */
struct c50_split_workspace_deleter
{
    void operator()(struct _split_workspace *workspace) const noexcept;
};

typedef struct
{
    double *class_frequencies;
    float *boost_vote_block;
    std::unique_ptr<struct _split_workspace, c50_split_workspace_deleter> environment;
    float *attribute_importance;
    unsigned char *split_attributes;
    unsigned char *used_attributes;
    int *wrong_predictions;
} c50_training_state;

typedef struct
{
    int *utility_errors;
    int *utility_bands;
    double *utility_costs;
} c50_evaluation_state;

typedef struct
{
    int verbosity;
    int trials;
    int folds;
    int utility_bands;
    unsigned char subset_splits;
    unsigned char boosting;
    unsigned char probabilistic_thresholds;
    unsigned char rules;
    unsigned char cross_validation;
    unsigned char ignore_costs;
    unsigned char winnow;
    unsigned char global_pruning;
    unsigned char stable_ties;
    float minimum_cases;
    float leaf_ratio;
    float confidence_factor;
    float sample_fraction;
} c50_options_state;

typedef struct
{
    double **discrete_frequencies;
    float *gain;
    float *information;
    float *estimated_max_gain_ratio;
    c50_continuous_value *thresholds;
    double base_information;
    double **bell_numbers;
    float sample_fraction;
    int *possible_cuts;
    unsigned char *tested_attributes;
    unsigned char ***subsets;
    int *subset_counts;
    unsigned char all_attributes_multi_valued;
    unsigned char use_subsampling;
    float average_gain_weight;
    float mdl_weight;
    int *discrete_attributes;
    int discrete_attribute_count;
    int max_leaves;
    float value_threshold;
    unsigned char sampled;
    int *waiting_attributes;
    int waiting_count;
} c50_split_state;

typedef struct
{
    float attribute_test_bits;
    float *branch_bits;
    int *attribute_values;
    unsigned char **fires;
    unsigned char *compression_buffer;
    int *coverage_counts;
    int *list;
    double *log_case_count;
    double *log_factorial;
    double *condition_errors;
    double *condition_totals;
    float *pessimistic_errors;
    float *condition_costs;
    unsigned char **condition_failed_by;
    unsigned char *deleted_conditions;
    struct _condrec **condition_stack;
    int max_rule_depth;
    int condition_count;
    int best_condition;
    int target_class;
    short *failure_count;
    short *local_failure_count;
    int fail_zero;
    int fail_one;
    int fail_many;
    int *successors;
} c50_rule_build_state;

typedef struct
{
    struct _condrec **tests;
    int test_count;
    int test_capacity;
    int *test_occurrences;
    int *rule_conditions_satisfied;
    unsigned char *tests_used;
} c50_rule_tree_state;

typedef struct
{
    float *delta_errors;
    float *rule_bits;
    float error_bits;
    float correct_bits;
    int **total_votes;
    int *top_classes;
    int *alternate_classes;
    unsigned char *rules_included;
    unsigned char *covered_cases;
    unsigned char *coverage_block;
    unsigned char **coverage_pointers;
    int *last_covering_rule;
} c50_rule_selection_state;

typedef struct
{
    unsigned char **possible_values;
    double maximum_extra_errors;
    double total_extra_errors;
    struct _treerec **minimum_cost_subtrees;
    int minimum_cost_subtree_count;
    float minimum_cost_complexity;
    unsigned char recalculate_errors;
    float confidence_coefficient;
} c50_pruning_state;

typedef struct
{
    union _attribute_value **blocked_cases;
    float **results;
    int *confusion_matrix;
    int saved_folds;
} c50_cross_validation_state;

typedef struct
{
    FILE *update_file;
    float total;
    float current;
    int twentieth;
    int last_stage;
    int stage;
} c50_progress_state;

typedef struct
{
    int line_number;
    int error_count;
    int attribute_exclusions;
    int timestamp_base;
    /* The single clock reading of the operation, from which the timestamp
       base year and the model's id date are both derived. */
    time_t operation_clock;
    int random_initial_seed;
    const char *file_stem;
    std::string file_name;
    FILE *model_file;
    FILE *output;
    char *option_argument;
    char *option;
    int option_index;
    std::string label_buffer;
} c50_io_state;

using c50_context = c50::detail::context_state;

/* The tree depth limit of a model that model::load reads, and of other text
   that the parser reads outside a model. */
constexpr std::size_t c50_default_max_tree_depth = 1024;

struct c50::detail::context_state
{
    ~context_state();

    std::optional<c50::error_code> error;
    std::string error_message;
    int operation_active;
    /* True once the operation has printed its own diagnostic for the failure
     * that ends it, so that a front end need not print the message again. */
    int failure_reported;
    unsigned int split_worker_count;
    /* The most levels that the model-text parser accepts in a tree, or no
     * limit. ParseModel sets it from the model before every parse. */
    std::optional<std::size_t> max_serialized_tree_depth;
    int sample_from;
    int suppress_error_messages;
    int delimiter;
    int max_label;
    c50_schema_state schema;
    c50_case_state cases;
    c50_tree_state trees;
    c50_rule_state rules;
    c50_cost_state costs;
    c50_training_state training;
    c50_evaluation_state evaluation;
    c50_options_state options;
    c50_split_state splits;
    c50_rule_build_state rule_build;
    c50_rule_tree_state rule_tree;
    c50_rule_selection_state rule_selection;
    c50_pruning_state pruning;
    c50_cross_validation_state cross_validation;
    c50_progress_state progress;
    c50_io_state io;
    /* The C locale that every operation and worker thread of this context
     * selects, so that results do not depend on the host locale. */
    c50_c_locale c_locale;
    double average_case_weight;
    char *ignored_values;
    int ignored_values_size;
    int ignored_values_offset;
    int attributes_winnowed;
    std::string line_buffer;
    size_t line_buffer_position;
    struct c50_implicit_state *implicit_state;
    c50_input classifier_input;
    c50_output classifier_output;
    int classifier_output_active;
    const char *last_model_extension;
    int model_entry;
    std::string property_name;
    char *property_value;
    int property_value_size;
    int *active_rules;
    int active_rule_count;
    int active_rule_capacity;
    float confidence;
    float *class_sum;
    float *votes;
    int *trial_predictions;
    struct _rulerec **most_specific_rules;
    int default_class;
    KRState random;
    Drand48State held_out_random;
};

typedef void (*c50_operation_fn)(c50_context *context, void *user_data);
typedef void (*c50_operation_cleanup_fn)(c50_context *context,
                                         void *user_data);

/* Run an operation and always clean up. Preserve the original exception when
 * both the operation and its cleanup fail. Nested operations are rejected. */
void c50_run_operation(c50_context *context, c50_operation_fn operation,
                       c50_operation_cleanup_fn cleanup, void *user_data);

/* Record the first parser error, which may be reported after parsing
 * resumes. */
void c50_record_error(c50_context *context, c50::error_code code,
                      const char *message);

/* Exit legacy control flow by unwinding C++ frames. Never terminate the
 * host. */
[[noreturn]] void c50_abort_operation(c50_context *context, int exit_status);

/* Frees a vector of byte-set pointers that is indexed from 1 to Last, with the
 * sets it holds, as FreeVector does. A null vector is allowed. */
struct c50_set_vector_deleter
{
    int Last;
    void operator()(unsigned char **Vector) const noexcept;
};

/* Release every allocation that the context still holds. Cleanup, defined in
 * utility.cpp, frees what operations leave behind and is safe to repeat. */
void Cleanup(c50_context *Context);
void c50_clear_prediction_state(c50_context *context);

/* The training-row sampling shared by the text and dense readers. Want is the
 * number of rows still to select and Left the number of rows not yet drawn. */
struct TrainSample
{
    int Want;
    int Left;
};

/* Reset the training generator and round the requested training count from
 * Context->sample_from and the sample fraction. */
TrainSample StartTrainSample(c50_context *Context);

/* Decide whether the next row joins the training set. */
bool DrawTrainSample(c50_context *Context, TrainSample &Sample);

std::unique_ptr<c50_context> c50_make_context();

c50::model_inspection c50_build_inspection(c50_context *Context);

/* A null diagnostic stream discards output for in-memory library calls. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
int c50_diagnostic_printf(FILE *stream, const char *format, ...);
inline int c50_diagnostic_putc(int character, FILE *stream)
{
    return stream ? fputc(character, stream) : character;
}

#endif
