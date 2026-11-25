/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "c50_api_internal.h"
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

using namespace c50::core;

/* Copying a context or one of its state records would duplicate what it owns.
 * */
static_assert(!std::is_copy_constructible_v<c50_context>);
static_assert(!std::is_copy_assignable_v<c50_context>);
static_assert(!std::is_copy_constructible_v<c50_schema_state>);
static_assert(!std::is_copy_assignable_v<c50_cost_state>);
static_assert(!std::is_copy_constructible_v<c50_io_state>);

struct state { int destroyed = 0; int cleaned = 0; };
struct probe { state &s; ~probe() { ++s.destroyed; } };
static void fail(c50_context *, void *data)
{
    probe p{*static_cast<state *>(data)};
    throw std::runtime_error("original failure");
}
static void succeed(c50_context *, void *) {}
static void cleanup(c50_context *, void *data)
{
    ++static_cast<state *>(data)->cleaned;
}
static void bad_cleanup(c50_context *context, void *data)
{
    cleanup(context, data);
    throw std::logic_error("cleanup failure");
}
static void parser_error(c50_context *context, void *)
{
    c50_record_error(context, c50::error_code::parse_error, "first error");
    c50_record_error(context, c50::error_code::parse_error, "second error");
}
/* Leave allocations in members that only Cleanup frees, as an operation does
 * when it stops before its cleanup runs. */
static void leave_allocations(c50_context *context, void *)
{
    context->training.boost_vote_block.resize(16);
    context->cases.some_missing.resize(16);
    context->evaluation.utility_errors.resize(16);
    context->cross_validation.results.resize(4);
    context->pruning.minimum_cost_subtrees.resize(16);
    context->class_sum.resize(16);
    context->ignored_values.resize(16);
}
/* Cleanup ends an operation with each phase in the state of a new context, and
 * keeps the options, which the next operation sets or inherits. */
static void cleanup_resets_phases()
{
    auto context = c50_make_context();
    context->options.trials = 7;
    context->options.rules = 1;
    context->progress.update_file.reset(tmpfile());
    context->trees.trial = 3;
    context->trees.max_tree = 5;
    context->trees.printed_subtree_count = 4;
    context->trees.printed_subtrees.resize(100);
    context->rules.count = 9;
    context->costs.unit_weights = 0;
    context->costs.weighted = 1;
    context->cases.max_case = 20;
    context->splits.sample_fraction = 0.5f;
    context->splits.waiting_count = 2;
    context->progress.stage = 4;
    context->rule_tree.tests.resize(1000);
    context->rule_tree.test_count = 2;
    context->pruning.minimum_cost_subtree_count = 6;
    context->ignored_values.resize(16);
    context->ignored_values_offset = 8;
    Cleanup(context.get());
    const auto fresh_owner = c50_make_context();
    const c50_context &fresh = *fresh_owner;
    const bool reset =
        !context->progress.update_file &&
        context->trees.trial == 0 && context->trees.max_tree == 0 &&
        context->trees.printed_subtree_count == 0 &&
        context->trees.printed_subtrees.empty() &&
        context->rules.count == 0 &&
        context->costs.unit_weights == fresh.costs.unit_weights &&
        context->costs.weighted == 0 &&
        context->cases.max_case == fresh.cases.max_case &&
        context->splits.sample_fraction == fresh.splits.sample_fraction &&
        context->splits.waiting_count == 0 &&
        context->progress.stage == 0 &&
        context->rule_tree.tests.empty() && context->rule_tree.test_count == 0 &&
        context->pruning.minimum_cost_subtree_count == 0 &&
        context->ignored_values.empty() && context->ignored_values_offset == 0;
    if (!reset) throw std::logic_error("Cleanup left phase state");
    if (context->options.trials != 7 || !context->options.rules)
        throw std::logic_error("Cleanup reset the options");
    Cleanup(context.get());
}

int main()
{
    cleanup_resets_phases();
    {
        /* The destructor releases what no cleanup freed. A leak checker
         * reports a failure here. */
        auto abandoned = c50_make_context();
        c50_run_operation(abandoned.get(), leave_allocations, nullptr, nullptr);
    }
    auto context = c50_make_context();
    state s;
    for (auto clean : {cleanup, bad_cleanup}) {
        try {
            c50_run_operation(context.get(), fail, clean, &s);
            return 1;
        } catch (const std::runtime_error &error) {
            if (std::string(error.what()) != "original failure") return 1;
        }
        if (context->operation_active) return 1;
        c50_run_operation(context.get(), succeed, nullptr, nullptr);
    }
    if (s.destroyed != 2 || s.cleaned != 2) return 1;
    try {
        c50_run_operation(context.get(), succeed, bad_cleanup, &s);
        return 1;
    } catch (const std::logic_error &) {}
    try {
        c50_run_operation(context.get(), parser_error, cleanup, &s);
        return 1;
    } catch (const c50::exception &error) {
        if (error.code() != c50::error_code::parse_error ||
            std::string(error.what()) != "first error") return 1;
    }
    c50_run_operation(context.get(), succeed, nullptr, nullptr);
    return s.cleaned == 4 && !context->operation_active ? 0 : 1;
}
