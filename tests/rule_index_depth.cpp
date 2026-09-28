/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

// A ruleset whose index would be deeper than the recursion limit must load and
// match through the iterative matcher on a thread whose stack is too small for
// the recursive build. Without the limit the build overflows that stack and
// ends the process.

#include <c50/c50.hpp>

#include <pthread.h>

#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// Large enough for the parser and the iterative matcher, and for the index to
// its limit of 512 levels, but too small for the index of condition_count
// levels, which needs a stack frame for each level. A sanitizer enlarges every
// frame, so its builds get a larger stack.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define C50_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define C50_TEST_SANITIZED 1
#endif
#endif
#ifdef C50_TEST_SANITIZED
constexpr std::size_t stack_bytes = 2 * 1024 * 1024;
#else
constexpr std::size_t stack_bytes = 256 * 1024;
#endif
constexpr int condition_count = 6000;

std::string failure;

void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void match_deep_rule()
{
    // Distinct attributes prevent the rule index from combining thresholds.
    const std::string header =
        "id=\"See5/C5.0 2.07 GPL Edition\"\nentries=\"1\"\n";
    std::string names = "no, yes.\n";
    std::string cases;
    std::string rule = header + "rules=\"1\" default=\"yes\"\n"
        "conds=\"" + std::to_string(condition_count) +
        "\" cover=\"1\" ok=\"1\" lift=\"1\" class=\"no\"\n";
    for (int attribute = 0; attribute < condition_count; ++attribute) {
        const std::string name = "x" + std::to_string(attribute);
        names += name + ": continuous.\n";
        cases += "1, ";
        rule += "type=\"2\" att=\"" + name + "\" cut=\"0\" result=\">\"\n";
    }
    cases += "?\n";

    c50::context context;
    const auto model = c50::model::load(context, c50::model_kind::rules,
                                        names, rule);
    const auto matched = model.predict(context, cases);
    cases.replace(0, 1, "0");
    const auto unmatched = model.predict(context, cases);
    require(matched.class_index(0) == 0, "the deep rule did not match");
    require(unmatched.class_index(0) == 1, "the deep rule matched a case it excludes");
}

void *run(void *)
{
    try {
        match_deep_rule();
    } catch (const std::exception &error) {
        failure = error.what();
    }
    return nullptr;
}

}  // namespace

int main()
{
    pthread_attr_t attributes;
    pthread_t thread;
    if (pthread_attr_init(&attributes) != 0 ||
        pthread_attr_setstacksize(&attributes, stack_bytes) != 0 ||
        pthread_create(&thread, &attributes, run, nullptr) != 0 ||
        pthread_join(thread, nullptr) != 0) {
        std::cerr << "cannot run the small-stack thread\n";
        return 1;
    }
    pthread_attr_destroy(&attributes);
    if (!failure.empty()) {
        std::cerr << failure << '\n';
        return 1;
    }
}
