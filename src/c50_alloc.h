/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef C50_ALLOC_H
#define C50_ALLOC_H

#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace c50::detail {
struct context_state;
}

namespace c50::core {

using c50_context = c50::detail::context_state;

struct _treerec;
struct _rulerec;
struct _rulesetrec;

void FreeTree(_treerec *T);
void FreeRule(_rulerec *R);
void FreeRules(_rulesetrec *RS);

/* Report that memory ran out, as Pcalloc does: print the diagnostic, set
   failure_reported when the context has an output stream, and throw
   std::bad_alloc. Never returns. */
[[noreturn]] void c50_report_no_memory(c50_context *context);

/* Run allocate and return its result. A std::bad_alloc or std::length_error
   that it throws is reported through c50_report_no_memory, so that a failure
   of a standard container looks like a failure of Pcalloc. */
template<class Allocate>
auto c50_allocate_or_report(c50_context *context, Allocate allocate)
    -> decltype(allocate())
{
    try {
        return allocate();
    } catch (const std::bad_alloc &) {
    } catch (const std::length_error &) {
    }
    c50_report_no_memory(context);
}

/* A vector of count value-initialized elements, so that the elements start
   at zero as Alloc leaves them. A count of zero gives an empty vector. */
template<class T>
std::vector<T> c50_make_vector(c50_context *context, std::size_t count)
{
    return c50_allocate_or_report(context, [count] {
        return std::vector<T>(count);
    });
}

/* Compute the element count of a flat table within the vector's capacity. */
template<class T>
std::size_t c50_flat_table_size(c50_context *context, std::size_t rows,
                                std::size_t columns)
{
    if ( rows && columns > std::vector<T>().max_size() / rows )
        c50_report_no_memory(context);

    return rows * columns;
}

template<class T>
std::vector<T> c50_make_flat_table(c50_context *context, std::size_t rows,
                                  std::size_t columns)
{
    return c50_make_vector<T>(
        context, c50_flat_table_size<T>(context, rows, columns));
}

/* Give vector count elements. Existing elements below count keep their
   values and new elements are value-initialized. On failure the vector is
   unchanged. */
template<class T>
void c50_resize_vector(c50_context *context, std::vector<T> &vector,
                       std::size_t count)
{
    c50_allocate_or_report(context, [&vector, count] {
        vector.resize(count);
        return 0;
    });
}

/* A copy of text, with a failure to allocate it reported as for a vector. */
inline std::string c50_make_string(c50_context *context, const char *text)
{
    return c50_allocate_or_report(context, [text] {
        return std::string(text);
    });
}

/* Free the storage of vector, which clear() alone keeps. */
template<class T>
void c50_release_vector(std::vector<T> &vector) noexcept
{
    std::vector<T>().swap(vector);
}

/* A table of rows vectors of columns value-initialized elements each. The
   table is built aside and returned whole, so a failure leaves no partial
   table. */
template<class T>
std::vector<std::vector<T>> c50_make_table(c50_context *context,
                                           std::size_t rows,
                                           std::size_t columns)
{
    return c50_allocate_or_report(context, [rows, columns] {
        return std::vector<std::vector<T>>(rows, std::vector<T>(columns));
    });
}

/* Deleters that call the destructors of the learner's structures. A node's
   children, branches, and class distribution belong to its root and go with
   it. A rule's conditions belong to the rule, and a ruleset's rules and rule
   tree belong to the ruleset. */
struct c50_tree_deleter
{
    void operator()(_treerec *tree) const noexcept { FreeTree(tree); }
};

struct c50_rule_deleter
{
    void operator()(_rulerec *rule) const noexcept { FreeRule(rule); }
};

struct c50_ruleset_deleter
{
    void operator()(_rulesetrec *rules) const noexcept { FreeRules(rules); }
};

/* The sole owner of a tree, a rule, or a ruleset, or of none. Each owner is
   null-safe, because the free functions accept null, and each is moveable
   but not copyable. Use release() when the structure passes to a field that
   a free function still owns. */
using c50_tree_owner = std::unique_ptr<_treerec, c50_tree_deleter>;
using c50_rule_owner = std::unique_ptr<_rulerec, c50_rule_deleter>;
using c50_ruleset_owner = std::unique_ptr<_rulesetrec, c50_ruleset_deleter>;

/* A place for a function that writes a new structure through a pointer to
   a pointer. The slot frees what it holds when it goes out of scope, so a
   structure written before an exception passes does not leak, and take()
   hands the structure to an owner. */
template<class Owner>
class c50_slot
{
public:
    c50_slot() = default;
    c50_slot(const c50_slot &) = delete;
    c50_slot &operator=(const c50_slot &) = delete;
    ~c50_slot() { Owner reclaim(value_); }

    typename Owner::pointer *get() noexcept { return &value_; }

    Owner take() noexcept
    {
        Owner owner(value_);
        value_ = nullptr;
        return owner;
    }

private:
    typename Owner::pointer value_ = nullptr;
};

using c50_tree_slot = c50_slot<c50_tree_owner>;
using c50_ruleset_slot = c50_slot<c50_ruleset_owner>;

}  // namespace c50::core

#endif
