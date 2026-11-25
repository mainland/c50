#!/bin/sh
# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Fail each allocation of a small run in turn. The program must exit with
# status 1 and print the out-of-memory message, and must never print the name
# of the exception. The test program is the command-line program with a
# replacement operator new: test_cli_allocation_failure.sh PROGRAM FIXTURES.

set -eu

program=$1
fixtures=$2
fixture=costs-pruning

test_dir=$(mktemp -d "${TMPDIR:-/tmp}/c50-alloc-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT HUP INT TERM

cp "$fixtures/$fixture/$fixture".* "$test_dir/"
cd "$test_dir"

status=0
# The first run for each set of options counts the allocations. The sets cover
# a tree, a ruleset, boosting, cross-validation, and pruning options.
for options in "" "-r" "-b -t 3" "-X 2" "-g -m 1 -c 90"; do
    rm -f count
    # shellcheck disable=SC2086
    C50_COUNT_FILE=count "$program" -f "$fixture" $options > /dev/null 2>&1
    total=$(cat count 2>/dev/null) || total=
    case "$total" in
        *[!0123456789]*) total= ;;
    esac
    if ! test "$total" -gt 0 2>/dev/null; then
        printf 'options [%s]: expected a positive allocation count in count\n' \
            "$options" >&2
        exit 1
    fi
    i=1
    while test "$i" -le "$total"; do
        rc=0
        # shellcheck disable=SC2086
        C50_FAIL_NEW=$i "$program" -f "$fixture" $options > out 2>&1 || rc=$?
        if test "$rc" -ne 1; then
            printf 'allocation %s of %s with [%s]: status %s\n' \
                "$i" "$total" "$options" "$rc" >&2
            status=1
        elif ! grep -q '^\*\*\* unable to allocate sufficient memory$' out; then
            printf 'allocation %s of %s with [%s]: no out-of-memory message\n' \
                "$i" "$total" "$options" >&2
            status=1
        elif grep -q 'bad_alloc' out; then
            printf 'allocation %s of %s with [%s]: names bad_alloc\n' \
                "$i" "$total" "$options" >&2
            status=1
        fi
        i=$((i + 1))
    done
    printf 'options [%s]: %s allocations\n' "$options" "$total"
done
exit "$status"
