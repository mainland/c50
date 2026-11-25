/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

/* The allocation helpers report a failed allocation as Pcalloc does, and the
   tree, rule, and ruleset owners free what they hold exactly once. */

#include <stdio.h>
#include <stdlib.h>

#include <cstddef>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"

using namespace c50::core;

static bool fail_next_new;
/* Frees are recorded in fixed storage, because a vector would free memory
   while it records. GCC treats free as a builtin that neither reads nor writes
   program state. With link-time optimization it inlines an owner's frees into
   the checks below, drops the stores that start and stop recording, and
   assumes that the records are unchanged after the frees. Volatile recording
   state keeps the wrapper's reads and writes visible. */
static void *volatile freed[64];
static volatile std::size_t freed_count;
static volatile bool record_frees;

extern "C" void __real_free(void *);
extern "C" void __wrap_free(void *pointer)
{
    std::size_t count = freed_count;
    if ( record_frees && pointer && count < 64 )
    {
        freed[count] = pointer;
        freed_count = count + 1;
    }
    __real_free(pointer);
}

void *operator new(std::size_t size)
{
    if ( fail_next_new )
    {
        fail_next_new = false;
        throw std::bad_alloc();
    }
    if ( void *pointer = malloc(size ? size : 1) ) return pointer;
    throw std::bad_alloc();
}
void operator delete(void *pointer) noexcept { free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { free(pointer); }

static int failures;

static void expect(bool condition, const char *label)
{
    if ( ! condition )
    {
        fprintf(stderr, "failed: %s\n", label);
        ++failures;
    }
}

/* A failed allocation prints the diagnostic, marks the failure reported, and
   throws std::bad_alloc, and the context stays usable. */
template<class Operation>
static void expect_no_memory(c50_context *context, const char *label,
                             Operation operation)
{
    FILE *output = tmpfile();
    context->io.output = output;
    context->failure_reported = 0;
    bool caught = false;
    try
    {
        operation();
    }
    catch (const std::bad_alloc &)
    {
        caught = true;
    }
    context->io.output = nullptr;
    expect(caught, label);
    expect(context->failure_reported == 1, label);
    long size = output ? (rewind(output), fseek(output, 0, SEEK_END),
                          ftell(output)) : 0;
    expect(size > 0, label);
    if ( output ) fclose(output);
}

static void check_vectors(c50_context *context)
{
    auto vector = c50_make_vector<int>(context, 5);
    expect(vector.size() == 5, "make_vector size");
    bool zero = true;
    for ( int value : vector ) zero = zero && value == 0;
    expect(zero, "make_vector zeroes");
    expect(c50_make_vector<int>(context, 0).empty(), "zero count is empty");

    vector[2] = 7;
    c50_resize_vector(context, vector, 8);
    expect(vector.size() == 8 && vector[2] == 7 && vector[7] == 0,
           "resize keeps values and zeroes the tail");
    c50_resize_vector(context, vector, 0);
    expect(vector.empty(), "resize to zero");

    auto table = c50_make_table<double>(context, 3, 4);
    expect(table.size() == 3 && table[2].size() == 4 && table[1][3] == 0,
           "make_table dimensions");

    expect_no_memory(context, "make_vector failure", [&] {
        fail_next_new = true;
        c50_make_vector<int>(context, 5);
    });
    std::vector<int> kept(4, 3);
    expect_no_memory(context, "resize failure", [&] {
        fail_next_new = true;
        c50_resize_vector(context, kept, 100);
    });
    expect(kept.size() == 4 && kept[3] == 3, "failed resize keeps the vector");
    expect_no_memory(context, "make_table failure", [&] {
        fail_next_new = true;
        c50_make_table<int>(context, 3, 3);
    });
    expect_no_memory(context, "length error", [&] {
        c50_make_vector<int>(context, static_cast<std::size_t>(-1) / 2);
    });
    fail_next_new = false;
}

static void check_flat_tables(c50_context *context)
{
    auto table = c50_make_flat_table<int>(context, 3, 4);
    expect(table.size() == 12 && table.back() == 0,
           "flat table dimensions");

    const std::size_t size_limit = std::numeric_limits<std::size_t>::max();
    const std::size_t vector_limit = std::vector<int>().max_size();
    expect(c50_flat_table_size<int>(context, 0, size_limit) == 0 &&
               c50_flat_table_size<int>(context, size_limit, 0) == 0,
           "flat table with a zero dimension");
    expect(c50_flat_table_size<int>(context, vector_limit, 1) == vector_limit,
           "flat table at capacity");
    expect_no_memory(context, "flat table beyond capacity", [&] {
        c50_flat_table_size<int>(context, 2, vector_limit / 2 + 1);
    });
    expect_no_memory(context, "flat table count overflow", [&] {
        c50_flat_table_size<int>(context, size_limit / 2 + 1, 2);
    });
}

/* Run build, which returns an owner of a structure whose allocations are the
   pointers in expected, and check that the owner frees each exactly once. */
template<class Build>
static void check_owner(const char *label, Build build,
                        const std::vector<void *> &(*expected)())
{
    auto owner = build();
    auto moved = std::move(owner);
    expect(! owner && moved, label);
    freed_count = 0;
    record_frees = true;
    moved.reset();
    record_frees = false;
    const auto &pointers = expected();
    bool all = freed_count == pointers.size();
    for ( void *pointer : pointers )
    {
        int count = 0;
        for ( std::size_t at = 0; at < freed_count; ++at )
            count += freed[at] == pointer;
        all = all && count == 1;
    }
    expect(all, label);
}

/* The allocation macros name this variable. */
static c50_context *Context;
static std::vector<void *> allocated;

static const std::vector<void *> &allocations() { return allocated; }

static c50_tree_owner build_tree()
{
    allocated.clear();
    Tree root = Alloc(1, TreeRec);
    allocated.push_back(root);
    root->ClassDist = Alloc(3, CaseCount);
    allocated.push_back(root->ClassDist);
    root->Forks = 1;
    root->Branch = Alloc(2, Tree);
    allocated.push_back(root->Branch);
    Tree leaf = Alloc(1, TreeRec);
    allocated.push_back(leaf);
    leaf->ClassDist = Alloc(3, CaseCount);
    allocated.push_back(leaf->ClassDist);
    root->Branch[1] = leaf;
    return c50_tree_owner(root);
}

static c50_rule_owner build_rule()
{
    allocated.clear();
    CRule rule = Alloc(1, RuleRec);
    allocated.push_back(rule);
    rule->Size = 1;
    rule->Lhs = Alloc(2, Condition);
    allocated.push_back(rule->Lhs);
    rule->Lhs[1] = Alloc(1, CondRec);
    allocated.push_back(rule->Lhs[1]);
    return c50_rule_owner(rule);
}

static c50_ruleset_owner build_ruleset()
{
    allocated.clear();
    CRuleSet rules = Alloc(1, RuleSetRec);
    allocated.push_back(rules);
    rules->SNRules = 1;
    rules->SRule = Alloc(2, CRule);
    allocated.push_back(rules->SRule);
    rules->SRule[1] = Alloc(1, RuleRec);
    allocated.push_back(rules->SRule[1]);
    return c50_ruleset_owner(rules);
}

static void check_owners()
{
    check_owner("tree owner", build_tree, allocations);
    check_owner("rule owner", build_rule, allocations);
    check_owner("ruleset owner", build_ruleset, allocations);

    c50_tree_owner empty;
    empty.reset();
    c50_ruleset_owner none;
    none.reset();
    c50_rule_owner no_rule;
    no_rule.reset();

    /* A released structure is not freed by the owner. */
    auto owner = build_tree();
    Tree root = owner.release();
    freed_count = 0;
    record_frees = true;
    owner.reset();
    record_frees = false;
    expect(freed_count == 0, "release keeps the structure");
    FreeTree(root);
}

int main()
{
    auto context = c50_make_context();
    Context = context.get();
    check_vectors(context.get());
    check_flat_tables(context.get());
    check_owners();
    return failures ? 1 : 0;
}
