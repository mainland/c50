/* Copyright 2026 Geoffrey Mainland. */
/* SPDX-License-Identifier: GPL-3.0-or-later */

// Pin the values of math expressions that Release 2.07's C evaluates in
// double precision, where a C++ overload of log, exp, or rint takes a float
// and rounds each step. Every expected value comes from Release 2.07's source
// compiled as C with GCC.

#include <stdio.h>

#include <cstring>

#include "defns.i"
#include "extern.i"
#include "c50_api_internal.h"

using namespace c50::core;

static int failures;

static void expect_int(const char *label, int actual, int expected)
{
    if ( actual != expected )
    {
	fprintf(stderr, "%s: got %d, expected %d\n", label, actual, expected);
	++failures;
    }
}

int main(int argc, char **argv)
{
    (void) argc;
    (void) argv;
    auto owner = c50_make_context();
    c50_context *context = owner.get();

    /*  The float Val - rint(Val * Mult) / Mult must subtract in double  */

    expect_int("Denominator(0.498761)", Denominator(0.498761f), 1000000);
    expect_int("Denominator(493.769)", Denominator(493.769f), 1000);

    /*  A rule vote rounds half up from double arithmetic. With 14 cases, each
	even count of correct cases is a half step. With 30 cases, every fourth
	count from 1 is one  */

    expect_int("RuleVote(11, 14)", RuleVote(11, 14), 750);
    expect_int("RuleVote(10, 14)", RuleVote(10, 14), 688);
    expect_int("RuleVote(12, 14)", RuleVote(12, 14), 813);
    expect_int("RuleVote(13, 14)", RuleVote(13, 14), 875);
    expect_int("RuleVote(0, 30)", RuleVote(0, 30), 31);
    expect_int("RuleVote(1, 30)", RuleVote(1, 30), 63);
    expect_int("RuleVote(2, 30)", RuleVote(2, 30), 94);

    /*  N * (1 - exp(log(CF) / N)) cancels for large N, and its float steps
	give 1.3709068 at N = 10^6 instead of 1.3862934  */

    char text[32];
    snprintf(text, sizeof(text), "%.7f",
	     (double) RawExtraErrs(context, 1000000, 0));
    if ( strcmp(text, "1.3862934") )
    {
	fprintf(stderr, "RawExtraErrs(10^6, 0): got %s, expected 1.3862934\n",
		text);
	++failures;
    }

    /*  log(n-1) of a float n-1 near 10^5 rounds to a different float  */

    expect_int("Digits(9)", Digits(9), 3);
    expect_int("Digits(100001)", Digits(100001), 8);
    expect_int("Digits(99999)", Digits(99999), 7);

    return failures == 0 ? 0 : 1;
}
