/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_API_INTERNAL_H
#define C50_API_INTERNAL_H

#include <stdio.h>
#include <time.h>

#include <memory>

#include <c50/c50.hpp>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "c50_alloc.h"
#include "c50_file.h"
#include "c50_input.h"
#include "c50_locale.h"
#include "c50_output.h"
#include "c50_rng.h"

namespace c50::core {

struct c50_implicit_state;
struct _split_workspace;
struct _condrec;
struct _rulerec;
struct _rulesetrec;
struct _treerec;

#ifdef USEDOUBLE
typedef double c50_continuous_value;
#else
typedef float c50_continuous_value;
#endif

// Threshold labels may grow to hold two bounds at round-trip precision.
inline constexpr int c50_threshold_class_name_capacity =
    1000 + 2 * std::numeric_limits<c50_continuous_value>::max_digits10;

/* Base of the context's state records. They own their storage, so copying one
 * would duplicate it, but assigning a default record resets a phase, which is
 * how Cleanup ends an operation. */
struct c50_state_record
{
    c50_state_record() = default;
    c50_state_record(const c50_state_record &) = delete;
    c50_state_record &operator=(const c50_state_record &) = delete;
    c50_state_record(c50_state_record &&) = default;
    c50_state_record &operator=(c50_state_record &&) = default;
};

/* One element of a defined attribute's reverse polish expression. The operand
 * has the type that the opcode selects: an attribute number for OP_ATT, a
 * number for OP_NUM, and an index into the definition's strings for OP_STR,
 * where -1 stands for the unknown string. */
union _def_val
{
    int _a_val;
    c50_continuous_value _n_val;
    int _s_val;
};

struct _def_elt
{
    short _op_code;
    _def_val _operand;
};

using DefElt = _def_elt;

/* The expression of a defined attribute, ended by an OP_END element, and the
 * strings that its OP_STR elements name. An attribute without a definition has
 * an empty expression. */
struct c50_definition
{
    std::vector<DefElt> elements;
    std::vector<std::string> strings;

    bool defined() const noexcept { return !elements.empty(); }
};

/* Names and types of the classes and attributes, read from the names file.
 * Every vector indexed by class or attribute number has an unused slot 0, so
 * that numbers 1..max_class and 1..max_attribute index it directly. The schema
 * owns all of it. */
struct c50_schema_state : c50_state_record
{
    int class_attribute = 0;
    int label_attribute = 0;
    int case_weight_attribute = 0;
    int max_attribute = 0;
    int max_class = 0;
    int max_discrete_value = 0;
    char unknown_class_name[2]{};
    char other_attribute_value_name[8]{};
    /* Class names when the class is not an attribute with named values, and
     * the segment names of a thresholded class. */
    std::vector<std::string> own_class_names;
    /* Names written at the original precision if they include duplicates. */
    std::vector<std::string> legacy_threshold_class_names;
    /* True when the class names are the value names of class_attribute. The
     * names are then read through the attribute, never copied. */
    bool class_names_from_attribute = false;
    std::vector<std::string> attribute_names;
    /* Value names of each discrete attribute, from 1 to max_attribute_value. A
     * "discrete N" attribute also holds the name of its "other" value in the
     * slot after the last value. */
    std::vector<std::vector<std::string>> attribute_value_names;
    std::vector<int> max_attribute_value;
    /* For a "discrete N" attribute, N + 1, the bound on its values. Zero for
     * other attributes. */
    std::vector<int> dynamic_value_bound;
    std::vector<char> special_status;
    std::vector<c50_definition> attribute_definitions;
    /* Element 0 is the number of attributes used, followed by the attributes.
     * Empty when the attribute has no definition or uses none. */
    std::vector<std::vector<int>> attribute_definition_uses;
    /* Thresholds from 1 to the number of classes less one. A nonempty vector
     * marks a continuous class attribute. */
    std::vector<c50_continuous_value> class_thresholds;

    bool thresholded_class() const noexcept { return !class_thresholds.empty(); }

    /* The name of class c: "?" for 0, the unknown class. */
    const char *class_name(int c) const
    {
        if (c == 0) return unknown_class_name;
        if (class_names_from_attribute)
            return attribute_value_names[class_attribute][c].c_str();
        return own_class_names[c].c_str();
    }

    /* The class number named by text, or 0. */
    int find_class(const char *text) const
    {
        for (int c = 1; c <= max_class; ++c)
            if (!std::strcmp(text, class_name(c))) return c;
        return 0;
    }

    /* The class named in a model or costs file, 0 if absent, -1 if
     * ambiguous. */
    int find_serialized_class(const char *text) const
    {
        const int exact = find_class(text);
        if (exact || legacy_threshold_class_names.empty()) return exact;

        int match = 0;
        for (int c = 1; c <= max_class; ++c)
        {
            if (legacy_threshold_class_names[c] != text) continue;
            if (match) return -1;
            match = c;
        }
        return match;
    }

    /* The name of value v of discrete attribute a, or null when the slot holds
     * none. Values 1 to max_attribute_value are named. A "discrete N"
     * attribute also names its "other" value once it has a value of its own.
     * The slots beyond are unset, which differs from a name that is the empty
     * string: an empty field read as a value of a "discrete N" attribute is
     * such a name. */
    const char *value_name(int a, int v) const;

    /* Release the schema's vectors. The counts stay. */
    void clear_names() noexcept
    {
        c50_release_vector(own_class_names);
        c50_release_vector(legacy_threshold_class_names);
        class_names_from_attribute = false;
        c50_release_vector(attribute_names);
        c50_release_vector(attribute_value_names);
        c50_release_vector(max_attribute_value);
        c50_release_vector(dynamic_value_bound);
        c50_release_vector(special_status);
        c50_release_vector(attribute_definitions);
        c50_release_vector(attribute_definition_uses);
        c50_release_vector(class_thresholds);
    }
};

/* One value of a case: a discrete value or a continuous one. */
union _attribute_value
{
    int _discr_val;
    c50_continuous_value _cont_val;
};

/* The storage of a run of cases. Each case takes max_attribute+2 values, and
 * allocated counts the cases handed out. The storage is zero-filled when the
 * block is made. */
struct c50_case_block
{
    std::vector<_attribute_value> storage;
    int allocated = 0;
};

/* The cases and what is known about them. The entries of records and
 * saved_records borrow case records from memory_blocks, and Swap, winnowing,
 * boosting, and cross-validation permute them. A case record starts at offset
 * one in its slot, so that the value before it is the case weight. Each flag
 * vector is empty until its operation allocates it, and then holds
 * max_attribute+1 flags, so empty means that no flags are kept. */
struct c50_case_state : c50_state_record
{
    std::vector<_attribute_value *> records;
    std::vector<_attribute_value *> saved_records;
    /* The index of the last case, or -1 when there are none. */
    int max_case = -1;
    std::vector<c50_case_block> memory_blocks;
    int block_size = 0;
    std::vector<unsigned char> some_missing;
    std::vector<unsigned char> some_not_applicable;
};

struct c50_tree_state : c50_state_record
{
    /* Trees of each trial, indexed from 0 and sized trials + 1 once tree data
     * exists. The raw tree is kept only until pruning, or for the report when
     * verbose, and a rules model keeps no pruned tree. An empty pointer means
     * that there is no tree. */
    std::vector<core::c50_tree_owner> raw;
    std::vector<core::c50_tree_owner> pruned;
    /* The tree grown while winnowing, empty outside WinnowAtts. */
    core::c50_tree_owner winnow;
    int trial = 0;
    int max_tree = 0;
    /* The subtrees that the printed tree refers to as [S1], [S2], and so on,
     * in entries 1 to printed_subtree_count of a vector that grows by 100
     * entries. The entries borrow nodes of the tree being printed. */
    int printed_subtree_count = 0;
    std::vector<struct _treerec *> printed_subtrees;
    std::vector<unsigned char> last_branches;
};

struct c50_rule_state : c50_state_record
{
    /* The rules of the ruleset under construction, indexed from 1, with slot 0
     * unused, and sized to the capacity that grows by 100 whenever count + 1
     * reaches it. The context owns the rules until a ruleset takes them with
     * release(), so a rule is never owned here and by a ruleset at once. The
     * vector is empty outside rule construction. */
    std::vector<core::c50_rule_owner> rules;
    /* Rulesets of each trial, indexed from 0 and sized trials + 1 when the
     * model uses rules, and empty otherwise. */
    std::vector<core::c50_ruleset_owner> sets;
    int count = 0;
};

struct c50_cost_state : c50_state_record
{
    /* Misclassification costs, indexed [predicted][actual] from 1 to
     * max_class. Row and column 0 are unused. Empty until a costs file or text
     * defines a non-trivial entry, so emptiness means that no costs are
     * present: use has_costs(). */
    std::vector<std::vector<float>> matrix;
    /* Costs for rule construction, rows and columns from 0 to max_class. Empty
     * outside rule construction. */
    std::vector<std::vector<float>> normalized_matrix;
    /* Case weight multipliers of the two classes of a binary problem, indexed
     * from 1. Empty unless cost weighting is in use. */
    std::vector<float> weight_multipliers;
    unsigned char unit_weights = 1;
    unsigned char weighted = 0;

    bool has_costs() const noexcept { return !matrix.empty(); }
};

/* Frees partially constructed split scratch without consulting the context. */
struct c50_split_workspace_deleter
{
    void operator()(struct _split_workspace *workspace) const noexcept;
};

struct c50_training_state : c50_state_record
{
    /* Case weight per class over the cases being split, indexed from 1 to
     * max_class. Entry 0 is unused. */
    std::vector<double> class_frequencies;
    /* The votes of each case over the boosted trees, a flat matrix of
     * max_case+1 rows of max_class+1 entries. Empty unless boosting. */
    std::vector<float> boost_vote_block;
    std::unique_ptr<struct _split_workspace, c50_split_workspace_deleter> environment;
    /* Attribute winnowing state, indexed from 1 to max_attribute. Empty
     * outside winnowing. */
    std::vector<float> attribute_importance;
    std::vector<unsigned char> split_attributes;
    std::vector<unsigned char> used_attributes;
    /* The class predicted wrongly for each case, or 0 where the prediction was
     * right, indexed by case. */
    std::vector<int> wrong_predictions;
};

struct c50_evaluation_state : c50_state_record
{
    /* The utility bands of an evaluation of rules. Each array has
     * options.utility_bands entries, as reduced to the number of rules, and is
     * used from entry 1. All three are empty when there are no bands, and
     * utility_costs is also empty without costs. */
    std::vector<int> utility_errors;
    std::vector<int> utility_bands;
    std::vector<double> utility_costs;
};

struct c50_options_state : c50_state_record
{
    int verbosity = 0;
    int trials = 0;
    int folds = 0;
    int utility_bands = 0;
    unsigned char subset_splits = 0;
    unsigned char boosting = 0;
    unsigned char probabilistic_thresholds = 0;
    unsigned char rules = 0;
    unsigned char cross_validation = 0;
    unsigned char ignore_costs = 0;
    unsigned char winnow = 0;
    unsigned char global_pruning = 0;
    unsigned char stable_ties = 0;
    float minimum_cases = 0;
    float leaf_ratio = 0;
    float confidence_factor = 0;
    float sample_fraction = 0;
};

struct c50_split_state : c50_state_record
{
    /* Per-attribute tables are indexed from 1 to max_attribute, with entry 0
     * unused, and are allocated for each training. Split workers read all of
     * them and write only their own attribute's subsets row, so none may be
     * resized while workers run. */

    /* Class frequencies of each value of a discrete attribute, a flat matrix
     * of max_attribute_value+1 rows of max_class entries. A row is empty for
     * the class, skipped, and continuous attributes. */
    std::vector<std::vector<double>> discrete_frequencies;
    std::vector<float> gain;
    std::vector<float> information;
    std::vector<float> estimated_max_gain_ratio;
    std::vector<c50_continuous_value> thresholds;
    double base_information = 0;
    /* Bell numbers, row n holding entries 1 to n. Empty unless subset splits
     * are in use. */
    std::vector<std::vector<double>> bell_numbers;
    float sample_fraction = 1;
    /* Candidate cuts of each continuous attribute. Empty unless building
     * rules, so emptiness means that cuts are not counted. */
    std::vector<int> possible_cuts;
    /* Whether each attribute is tested, also counting usage. Empty outside
     * training and attribute-usage prediction, so emptiness means that usage
     * is not recorded. */
    std::vector<unsigned char> tested_attributes;
    /* For each discrete attribute that can split into subsets, the subsets 0
     * to max_attribute_value as bit sets of (max_attribute_value>>3)+1 bytes.
     * Empty unless subset splits are in use, and an attribute's row is empty
     * when it is not eligible. */
    std::vector<std::vector<std::vector<unsigned char>>> subsets;
    /* The subset count of each attribute. Empty unless subset splits are in
     * use, so emptiness means that subset results exist. */
    std::vector<int> subset_counts;
    unsigned char all_attributes_multi_valued = 0;
    unsigned char use_subsampling = 0;
    float average_gain_weight = 0;
    float mdl_weight = 0;
    /* The discrete attributes that split, in the first
     * discrete_attribute_count entries from 0. */
    std::vector<int> discrete_attributes;
    int discrete_attribute_count = 0;
    int max_leaves = 0;
    float value_threshold = 0;
    unsigned char sampled = 0;
    /* The queue of attributes to evaluate, in the first waiting_count entries
     * from 0. */
    std::vector<int> waiting_attributes;
    int waiting_count = 0;
};

/* Frees what Alloc returns, for an owner of one record made with Alloc. */
struct c50_alloc_deleter
{
    void operator()(void *block) const noexcept { free(block); }
};

/* The data for forming rules from a tree and selecting among them. Arrays are
 * empty until the phase that needs them allocates them, so emptiness means
 * that they are not allocated. FreeFormRuleData and FreeSiftRuleData release
 * them at the end of their phase. */
struct c50_rule_build_state : c50_state_record
{
    float attribute_test_bits = 0;
    /* Bits of a test of each attribute, and the number of values of each
     * discrete attribute that appear in the cases, both from index 0 to
     * max_attribute. Empty until FindTestCodes runs, so emptiness means that
     * the test codes are not yet found. */
    std::vector<float> branch_bits;
    std::vector<int> attribute_values;
    /* For each rule, indexed like rules.rules, the compressed list of the
     * cases that it covers. A slot is empty until its rule is added. */
    std::vector<std::vector<unsigned char>> fires;
    std::vector<unsigned char> compression_buffer;
    std::vector<int> coverage_counts;
    std::vector<int> list;
    /* Logarithms of 0 to MaxN+1 and of their factorials. They persist across
     * the trials of one operation, and Cleanup releases them. */
    std::vector<double> log_case_count;
    std::vector<double> log_factorial;
    /* Per condition of the rule being pruned, indexed from 0 to
     * max_rule_depth+1. */
    std::vector<double> condition_errors;
    std::vector<double> condition_totals;
    std::vector<float> pessimistic_errors;
    std::vector<float> condition_costs;
    /* Per condition, the flag of each case that fails it. */
    std::vector<std::vector<unsigned char>> condition_failed_by;
    std::vector<unsigned char> deleted_conditions;
    /* The records that condition_stack points to. */
    std::vector<std::unique_ptr<struct _condrec, c50_alloc_deleter>>
        condition_records;
    /* The conditions on the path from the root, indexed from 0, borrowing
     * their records from condition_records. The records borrow the subsets of
     * the tree being scanned. */
    std::vector<struct _condrec *> condition_stack;
    int max_rule_depth = 0;
    int condition_count = 0;
    int best_condition = 0;
    int target_class = 0;
    std::vector<short> failure_count;
    std::vector<short> local_failure_count;
    int fail_zero = 0;
    int fail_one = 0;
    int fail_many = 0;
    std::vector<int> successors;
};

/* The tests of the rule tree under construction. The vectors are empty outside
 * ConstructRuleTree. */
struct c50_rule_tree_state : c50_state_record
{
    /* The distinct tests, in the first test_count entries from 0, in a vector
     * that grows by 1000 entries. The entries borrow conditions of the rules
     * being indexed. */
    std::vector<struct _condrec *> tests;
    int test_count = 0;
    /* Per test, from 0 to test_count-1, how often it occurs among the rules
     * being partitioned and whether the path to the node uses it. */
    std::vector<int> test_occurrences;
    std::vector<unsigned char> tests_used;
    /* Per rule, indexed from 1, the conditions satisfied on the path. */
    std::vector<int> rule_conditions_satisfied;
};

/* The data for choosing a subset of the rules. */
struct c50_rule_selection_state : c50_state_record
{
    std::vector<float> delta_errors;
    std::vector<float> rule_bits;
    float error_bits = 0;
    float correct_bits = 0;
    /* The votes for each class of each case, with rows indexed by case and
     * entries by class from 1. The rows borrow equal runs of total_vote_block,
     * which is never resized after the rows are set. */
    std::vector<int> total_vote_block;
    std::vector<int *> total_votes;
    std::vector<int> top_classes;
    std::vector<int> alternate_classes;
    std::vector<unsigned char> rules_included;
    std::vector<unsigned char> covered_cases;
    /* The compressed rule lists of the cases, one after another, and the start
     * of each case's list. The pointers borrow coverage_block, which is only
     * ever shortened without reallocating, so they stay valid. */
    std::vector<unsigned char> coverage_block;
    std::vector<unsigned char *> coverage_pointers;
};

struct c50_pruning_state : c50_state_record
{
    /* The values that an attribute can take at the node being checked, as a
     * set indexed from 0, for each attribute from 1. A row is empty unless the
     * attribute is ordered or the splits are subsets. */
    std::vector<std::vector<unsigned char>> possible_values;
    double maximum_extra_errors = 0;
    double total_extra_errors = 0;
    /* The subtrees tied for the lowest cost complexity. The entries borrow
     * nodes of the tree being pruned. */
    std::vector<struct _treerec *> minimum_cost_subtrees;
    int minimum_cost_subtree_count = 0;
    float minimum_cost_complexity = 0;
    unsigned char recalculate_errors = 0;
    float confidence_coefficient = 0;
};

struct c50_cross_validation_state : c50_state_record
{
    /* The cases in the order of the folds. The entries borrow case records
     * from memory_blocks. */
    std::vector<union _attribute_value *> blocked_cases;
    /* The size, the errors, and the cost of each fold, indexed from 0. */
    std::vector<std::vector<float>> results;
    /* The confusion matrix of the folds, flattened with a row length of
     * max_class + 1. */
    std::vector<int> confusion_matrix;
};

struct c50_progress_state : c50_state_record
{
    /* The file that progress messages go to, opened for stage 1 by the command
     * line, and closed by Cleanup. Its write and close errors are ignored.
     * Empty in the library, which writes no progress file, and then messages
     * are discarded. */
    c50_file update_file;
    float total = 0;
    float current = 0;
    int twentieth = 0;
    int last_stage = 0;
    int stage = 0;
};

struct c50_io_state : c50_state_record
{
    long long line_number = 0;
    int error_count = 0;
    int attribute_exclusions = 0;
    int timestamp_base = 0;
    /* The single clock reading of the operation, from which the timestamp
       base year and the model's id date are both derived. */
    time_t operation_clock = 0;
    int random_initial_seed = 0;
    const char *file_stem = nullptr;
    std::string file_name;
    FILE *output = nullptr;
    char *option_argument = nullptr;
    char *option = nullptr;
    int option_index = 0;
    std::string label_buffer;
};

using c50_context = c50::detail::context_state;

}  // namespace c50::core

/* Library code outside the core namespace names core entities directly. */
namespace c50 { using namespace core; }

/* Test access to a model's private state. Library code reads the state
   directly. */
struct c50::detail::model_access
{
    /* The tree depth limit that every parse of the model applies. */
    static std::optional<std::size_t> max_tree_depth(const model &source);
};

struct c50::detail::context_state
{
    /* The context owns the storage that it allocates, so its members release
     * that storage and no constructor or destructor is declared. An operation
     * that stops before its cleanup runs leaves the release to them. The
     * pointer members of `io`, `implicit_state`, and `last_model_extension`
     * borrow storage that outlives the operation, such as `argv`, a string
     * literal, `stdout`, an output stream that `ReportFile` owns, or a record
     * on the stack of `ImplicitAtt`, and the context never releases it. The
     * context is not copyable, because its state records are not. */
    std::optional<c50::error_code> error;
    std::string error_message;
    int operation_active = 0;
    /* True once the operation has printed its own diagnostic for the failure
     * that ends it, so that a front end need not print the message again. */
    int failure_reported = 0;
    unsigned int split_worker_count = 0;
    /* The most levels that the model-text parser accepts in a tree, or no
     * limit. ParseModel sets it from the model before every parse. */
    std::optional<std::size_t> max_serialized_tree_depth =
        c50::default_max_tree_depth;
    int sample_from = 0;
    int suppress_error_messages = 0;
    int delimiter = 0;
    int max_label = 0;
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
    double average_case_weight = 0;
    /* The text of ignored attributes, which cases index by offset. The size is
     * the length of the storage, and the offset marks its used part. */
    std::vector<char> ignored_values;
    int ignored_values_offset = 0;
    int attributes_winnowed = 0;
    std::string line_buffer;
    size_t line_buffer_position = 0;
    struct c50_implicit_state *implicit_state = nullptr;
    c50_output classifier_output;
    int classifier_output_active = 0;
    const char *last_model_extension = nullptr;
    int model_entry = 0;
    std::string property_name;
    /* The value of the property being read from a model, with room for
     * property_value_size characters and three more. Empty until the first
     * property is read. */
    std::vector<char> property_value;
    int property_value_size = 0;
    /* The rules that match the case being classified, in the first
     * active_rule_count entries from 0. The vector grows as needed. */
    std::vector<int> active_rules;
    int active_rule_count = 0;
    float confidence = 0;
    /* Prediction state, each indexed by class from 0 to max_class, except
     * trial_predictions, which has an entry per trial. The vectors follow the
     * model of the last training or prediction, and c50_clear_prediction_state
     * releases them. The entries of most_specific_rules borrow rules of the
     * ruleset. */
    std::vector<float> class_sum;
    std::vector<float> votes;
    std::vector<int> trial_predictions;
    std::vector<struct _rulerec *> most_specific_rules;
    int default_class = 0;
    KRState random{};
    Drand48State held_out_random{};
};

namespace c50::core {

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

/* End an operation: close its progress file and classifier output, ignoring
 * any close error, and reset the state of each phase to that of a new context.
 * The schema releases its storage and keeps its counts. Options and reusable
 * buffers stay. Cleanup is safe to repeat. */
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

}  // namespace c50::core

#endif
