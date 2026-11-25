/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Evaluation, pruning, and cross-validation keep their state in the context.
   Each case trains and evaluates through the internal context, as the
   command-line driver does, because the library interface does not expose
   utility bands or cross-validation.

   An evaluation that repeats on one context must print what a fresh context
   prints. A ruleset without rules leaves the number of utility bands
   reduced to zero, as Release 2.07 does. A cross-validation that fails in
   any allocation must leave nothing behind, which LeakSanitizer reports in
   the sanitizer build, and the context must give the same results again. */
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"
#include "c50_input.h"
#include "c50_output.h"

using namespace c50::core;

/* GCC treats the allocation functions as builtins that neither read nor write
   program state. When it inlines the library's allocations into a test, it may
   move or drop the stores that arm a failure. Volatile control state keeps the
   wrapper's reads and the test's writes visible. */
static volatile std::size_t fail_at;
static std::atomic<std::size_t> calls;
static volatile bool armed;
extern "C" void *__real_calloc(std::size_t, std::size_t);
extern "C" void *__real_malloc(std::size_t);
extern "C" void *__real_realloc(void *, std::size_t);
extern "C" char *__real_strdup(const char *);
static bool fail() { return armed && ++calls == fail_at; }
extern "C" void *__wrap_calloc(std::size_t n, std::size_t size)
{ return fail() ? nullptr : __real_calloc(n, size); }
extern "C" void *__wrap_malloc(std::size_t size)
{ return fail() ? nullptr : __real_malloc(size); }
extern "C" void *__wrap_realloc(void *p, std::size_t size)
{ return fail() ? nullptr : __real_realloc(p, size); }
extern "C" char *__wrap_strdup(const char *s)
{ return fail() ? nullptr : __real_strdup(s); }
void *operator new(std::size_t size)
{
    if (fail()) throw std::bad_alloc();
    if (void *p = __real_malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

static void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

/* Sixty cases of three classes with noise, so that trees and rulesets are
   not trivial, and a discrete attribute for subsets. */
static const std::string noisy_names =
    "c.\nx: continuous.\ny: continuous.\n"
    "color: red, green, blue, yellow.\nc: lo, mid, hi.\n";

static std::string noisy_data()
{
    static const char *const colors[] = { "red", "green", "blue", "yellow" };
    static const char *const classes[] = { "lo", "mid", "hi" };
    std::string data;
    for (int i = 0; i < 60; ++i) {
        const int x = (i * 7) % 13, y = (i * 5) % 11;
        int c = (x + y) / 8;
        if (c > 2) c = 2;
        if (i % 7 == 3) c = (c + 1) % 3;
        data += std::to_string(x) + ", " + std::to_string(y) + ", " +
                colors[(i * 3 + x) % 4] + ", " + classes[c] + "\n";
    }
    return data;
}

/* Every case has one class, so the ruleset has no rules. */
static const std::string plain_names = "a, b.\nx: continuous.\n";
static const std::string one_class_data =
    "1, a\n2, a\n3, a\n4, a\n5, a\n6, a\n";

struct job
{
    bool rules = false;
    int trials = 1;
    int utility_bands = 0;
    bool cross_validation = false;
    bool subsets = false;
    bool one_class = false;
    bool capture = true;

    /* What the operation records. */
    std::string output;
    int utility_bands_after = -1;
    bool evaluation_released = false;
    int rule_count = -1;
    std::vector<float> results;
};

static void operation(c50_context *Context, void *data)
{
    job &j = *static_cast<job *>(data);
    const std::string &names = j.one_class ? plain_names : noisy_names;
    const std::string training = j.one_class ? one_class_data : noisy_data();
    c50_input names_input, training_input;

    Context->io.file_stem = "memory";
    Context->io.attribute_exclusions = 0;
    Context->io.random_initial_seed = 1;
    Context->schema.max_discrete_value = 3;
    Context->cases.max_case = -1;
    Context->trees.max_tree = -1;
    Context->trees.trial = 0;
    Context->average_case_weight = 0;
    Context->attributes_winnowed = false;
    Context->costs.unit_weights = true;
    Context->costs.weighted = false;
    Context->options.verbosity = 0;
    Context->options.trials = j.trials;
    Context->options.folds = 3;
    Context->options.utility_bands = j.utility_bands;
    Context->options.subset_splits = j.subsets;
    Context->options.boosting = j.trials > 1;
    Context->options.probabilistic_thresholds = false;
    Context->options.rules = j.rules;
    Context->options.cross_validation = j.cross_validation;
    Context->options.ignore_costs = false;
    Context->options.winnow = false;
    Context->options.global_pruning = true;
    Context->options.stable_ties = false;
    Context->options.minimum_cases = 2;
    Context->options.leaf_ratio = 0;
    Context->options.confidence_factor = 0.25f;
    Context->options.sample_fraction = 0;
    Context->splits.sample_fraction = 1;
    Context->last_model_extension = nullptr;

    c50_output_init_memory(&Context->classifier_output);
    Context->classifier_output_active = true;

    c50_input_init_memory(&names_input, names.data(), names.size());
    Context->io.file_name = "names";
    GetNames(Context, &names_input);
    Context->cases.some_missing = c50_make_vector<unsigned char>(
        Context, Context->schema.max_attribute + 1);
    Context->cases.some_not_applicable = c50_make_vector<unsigned char>(
        Context, Context->schema.max_attribute + 1);
    c50_input_init_memory(&training_input, training.data(), training.size());
    Context->io.file_name = "training data";
    GetDataInput(Context, &training_input, true, false);

    InitialiseTreeData(Context);
    if (Context->options.rules)
        Context->rules.sets = c50_make_vector<c50_ruleset_owner>(
            Context, Context->options.trials + 1);

    if (Context->options.cross_validation) {
        CrossVal(Context);
        for (const auto &row : Context->cross_validation.results)
            j.results.insert(j.results.end(), row.begin(), row.end());
    } else {
        ConstructClassifiers(Context);
        if (Context->options.rules)
            j.rule_count = Context->rules.sets[0]->SNRules;
        Evaluate(Context, CMINFO | USAGEINFO);
    }
    j.utility_bands_after = Context->options.utility_bands;
    j.evaluation_released = Context->evaluation.utility_errors.empty() &&
                            Context->evaluation.utility_bands.empty() &&
                            Context->evaluation.utility_costs.empty();
}

static void cleanup(c50_context *Context, void *)
{
    Cleanup(Context);
    c50_clear_prediction_state(Context);
    Context->io.output = nullptr;
}

/* Run j on context with its output captured, or discarded. */
static void run(c50_context *context, job &j)
{
    char *buffer = nullptr;
    std::size_t size = 0;
    FILE *stream = nullptr;

    j.output.clear();
    j.results.clear();
    j.utility_bands_after = -1;
    j.rule_count = -1;
    if (j.capture) stream = open_memstream(&buffer, &size);
    context->io.output = stream;
    try {
        c50_run_operation(context, operation, cleanup, &j);
    } catch (...) {
        if (stream) { fclose(stream); free(buffer); }
        throw;
    }
    if (stream) {
        fclose(stream);
        j.output.assign(buffer, size);
        free(buffer);
    }
}

static job make(bool rules, int trials, int bands, bool xval = false,
                bool subsets = false, bool one_class = false)
{
    job j;
    j.rules = rules;
    j.trials = trials;
    j.utility_bands = bands;
    j.cross_validation = xval;
    j.subsets = subsets;
    j.one_class = one_class;
    return j;
}

static bool same(const job &a, const job &b)
{
    return a.output == b.output && a.results == b.results &&
           a.utility_bands_after == b.utility_bands_after &&
           a.rule_count == b.rule_count;
}

/* Evaluation with utility bands, on trees and rulesets, with and without
   boosting, and a cross-validation that evaluates each fold with bands,
   repeated in several orders on one context. */
static void check_repeated_evaluation()
{
    const std::vector<job> configurations = {
        make(true, 1, 5),
        make(false, 1, 5),
        make(true, 3, 5),
        make(false, 3, 5),
        make(true, 1, 4, true),
        make(false, 1, 4, true),
        make(true, 1, 6, false, true),
        make(true, 1, 2, false, false, true),
    };
    std::vector<job> expected;
    for (const auto &configuration : configurations) {
        auto fresh = c50_make_context();
        job j = configuration;
        run(fresh.get(), j);
        expected.push_back(j);
    }

    /* The rulesets with bands print the summary and restore the number of
       bands, and the ruleset without rules does neither. */
    require(expected[0].output.find(T_Rule_utility_summary) !=
            std::string::npos, "rules with bands print the summary");
    require(expected[0].rule_count > 1 && expected[0].utility_bands_after == 5,
            "bands are restored after an evaluation");
    require(expected[0].evaluation_released,
            "the evaluation arrays are released");
    require(expected[1].output.find(T_Rule_utility_summary) ==
            std::string::npos, "trees print no summary");
    require(expected[7].rule_count == 0 &&
            expected[7].utility_bands_after == 0 &&
            expected[7].output.find(T_Rule_utility_summary) ==
                std::string::npos,
            "a ruleset without rules leaves the bands reduced to zero");
    require(expected[7].evaluation_released,
            "no evaluation array exists without rules");

    const std::vector<std::vector<int>> orders = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 0, 7, 1 },
        { 7, 6, 5, 4, 3, 2, 1, 0, 7, 0, 7, 2 },
        { 4, 4, 7, 7, 0, 0, 2, 2 },
    };
    for (const auto &order : orders) {
        auto reused = c50_make_context();
        for (const int index : order) {
            job j = configurations[index];
            run(reused.get(), j);
            require(same(j, expected[index]),
                    "configuration " + std::to_string(index) +
                    " differs on a reused context");
            require(j.evaluation_released,
                    "the evaluation arrays are released again");
        }
    }
}

/* Fail each allocation of a cross-validation in turn, for a sample of
   positions that covers all of it, then run the same cross-validation
   again on that context. */
static void check_failed_fold(const char *label, const job &configuration)
{
    auto context = c50_make_context();
    job reference = configuration;
    run(context.get(), reference);
    require(!reference.results.empty(), "the folds have results");

    job counted = configuration;
    counted.capture = false;
    calls = 0;
    fail_at = 0;
    armed = true;
    run(context.get(), counted);
    armed = false;
    const std::size_t total = calls.load();
    require(total > 100, "the cross-validation allocates");
    const std::size_t stride = total / 150 + 1;
    std::size_t failures = 0;

    for (std::size_t index = 1; index <= total; index += stride) {
        job failing = configuration;
        failing.capture = false;
        calls = 0;
        fail_at = index;
        bool rejected = false;
        armed = true;
        try {
            run(context.get(), failing);
        } catch (const std::bad_alloc &) {
            rejected = true;
        } catch (...) {
            armed = false;
            throw;
        }
        armed = false;
        require(rejected, std::string(label) + " allocation " +
                std::to_string(index) + " failure was ignored");
        ++failures;

        job again = configuration;
        run(context.get(), again);
        require(same(again, reference),
                std::string(label) + " differs after allocation " +
                std::to_string(index) + " failed");
    }
    require(failures > 100, "the sweep covers the cross-validation");
}

int main()
{
    try {
        check_repeated_evaluation();
        check_failed_fold("tree folds", make(false, 1, 0, true));
        check_failed_fold("boosted rule folds", make(true, 3, 4, true));
        check_failed_fold("subset rule folds", make(true, 1, 4, true, true));
    } catch (const std::exception &error) {
        armed = false;
        std::fprintf(stderr, "evaluation_state: %s\n", error.what());
        return 1;
    }
    return 0;
}
