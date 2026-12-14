#!/bin/sh
# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

set -eu

script_dir=$(CDPATH= cd "$(dirname "$0")" && pwd)
repo_dir=$(CDPATH= cd "$script_dir/.." && pwd)
trainer=${C50_BINARY:-"$repo_dir/c5.0"}
predictor=${C50_PREDICTION_BINARY:-"$repo_dir/prediction-probe"}
api_predictor=${C50_API_PREDICTION_BINARY:-}

if test ! -x "$trainer"; then
    printf 'C5.0 executable not found: %s\n' "$trainer" >&2
    exit 1
fi

if test ! -x "$predictor"; then
    printf 'C5.0 prediction probe not found: %s\n' "$predictor" >&2
    exit 1
fi

test_dir=$(mktemp -d "${TMPDIR:-/tmp}/c50-prediction-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT HUP INT TERM

# Windows programs write CRLF line endings to text streams. Compare the text
# without carriage returns so that the fixtures apply on every platform.
diff_text()
{
    tr -d '\r' < "$1" > "$test_dir/diff-text.expected"
    tr -d '\r' < "$2" > "$test_dir/diff-text.actual"
    if ! diff -u "$test_dir/diff-text.expected" "$test_dir/diff-text.actual"
    then
        printf 'output differs: %s %s\n' "$1" "$2" >&2
        return 1
    fi
}

run_case()
{
    fixture_name=$1
    mode=$2
    shift 2

    fixture_dir="$script_dir/fixtures/$fixture_name"
    expected="$script_dir/expected/$fixture_name/predictions-$mode.csv"
    case_dir="$test_dir/$fixture_name-$mode"

    mkdir "$case_dir"
    cp "$fixture_dir/$fixture_name.names" "$case_dir/"
    cp "$fixture_dir/$fixture_name.data" "$case_dir/"
    cp "$fixture_dir/$fixture_name.test" "$case_dir/"

    (
        cd "$case_dir"
        "$trainer" -f "$fixture_name" "$@" >/dev/null
        "$predictor" "$case_dir/$fixture_name" "$mode"
    ) > "$case_dir/predictions.actual"

    diff_text "$expected" "$case_dir/predictions.actual"

    if test -n "$api_predictor"; then
        awk -F, 'BEGIN { OFS="," }
            {
                printf "%s,%s", $1, $3
                for (i = 4; i <= NF; i++) printf ",%s", $i
                printf "\n"
            }' "$expected" > "$case_dir/api-predictions.expected"
        "$api_predictor" "$case_dir/$fixture_name" "$mode" \
            > "$case_dir/api-predictions.actual"
        diff_text "$case_dir/api-predictions.expected" \
            "$case_dir/api-predictions.actual"
    fi
}

run_invalid_model()
{
    fixture_dir="$script_dir/fixtures/basic"
    expected="$script_dir/expected/basic/invalid-model.output"
    case_dir="$test_dir/basic-invalid-model"

    mkdir "$case_dir"
    cp "$fixture_dir/basic.names" "$case_dir/"
    cp "$fixture_dir/basic.data" "$case_dir/"
    cp "$fixture_dir/basic.test" "$case_dir/"

    (
        cd "$case_dir"
        "$trainer" -f basic >/dev/null
        sed 's/att="group"/att="unknown"/' basic.tree > basic.tree.bad
        mv basic.tree.bad basic.tree
    )

    set +e
    "$predictor" "$case_dir/basic" tree > "$case_dir/output.actual" 2>&1
    exit_code=$?
    set -e

    if test "$exit_code" -ne 1; then
        printf 'invalid model returned %d, expected 1\n' "$exit_code" >&2
        return 1
    fi

    diff_text "$expected" "$case_dir/output.actual"
}

run_case basic tree
run_case basic rules -r
run_case boost tree -t 5
run_case multiclass tree
run_case multiclass rules -r
run_case soft-threshold-missing tree -p
run_invalid_model

printf 'Prediction regression tests passed\n'
