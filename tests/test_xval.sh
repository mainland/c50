#!/bin/sh
# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

set -eu

script_dir=$(CDPATH= cd "$(dirname "$0")" && pwd)
repo_dir=$(CDPATH= cd "$script_dir/.." && pwd)
xval="$repo_dir/xval"
c50_binary=${C50_BINARY:-"$repo_dir/c5.0"}
report_binary=${REPORT_BINARY:-"$repo_dir/report"}

# The xval script needs csh. Exit with the status that CTest reports as skipped
# where csh is not installed.
if ! command -v csh > /dev/null 2>&1; then
    printf 'skipping the xval test: no csh\n'
    exit 77
fi

for tool in "$c50_binary" "$report_binary"; do
    if test ! -x "$tool"; then
        printf 'executable not found: %s\n' "$tool" >&2
        exit 1
    fi
done

test_dir=$(mktemp -d "${TMPDIR:-/tmp}/c50-xval-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT HUP INT TERM

# The script finds c5.0 and report on the search path. Give it one directory
# per variant of report, each with the real c5.0.
mkdir "$test_dir/good" "$test_dir/bad" "$test_dir/work"
for variant in good bad; do
    ln -s "$c50_binary" "$test_dir/$variant/c5.0"
done
ln -s "$report_binary" "$test_dir/good/report"
printf '#!/bin/sh\nexit 1\n' > "$test_dir/bad/report"
chmod +x "$test_dir/bad/report"

cp "$script_dir/fixtures/basic/basic.names" "$test_dir/work/"
cp "$script_dir/fixtures/basic/basic.data" "$test_dir/work/"
cd "$test_dir/work"

run_xval()
{
    variant=$1
    shift
    PATH="$test_dir/$variant:$PATH" csh -f "$xval" "$@" \
        > "$test_dir/$variant.out" 2>&1
}

fail()
{
    printf '%s\n' "$1" >&2
    cat "$test_dir/$variant.out" >&2
    exit 1
}

# An unlabeled run removes its own detail files and keeps earlier labeled
# details and the unlabeled file for a repetition it did not run.
run_xval good -f basic F=2 R=2 +audit +d ||
    fail 'xval could not retain labeled details'
cp basic.o0+audit saved.o0
cp basic.o1+audit saved.o1
cp basic.res+audit saved.res
printf 'earlier repetition\n' > basic.o2

run_xval good -f basic F=2 R=2 ||
    fail 'xval failed with a working report'
if test ! -s basic.res || test -e basic.xsum ||
    test -e basic.o0 || test -e basic.o1; then
    fail 'xval did not keep the summary and remove the new fold results'
fi
cmp -s saved.o0 basic.o0+audit && cmp -s saved.o1 basic.o1+audit &&
    cmp -s saved.res basic.res+audit &&
    grep -qx 'earlier repetition' basic.o2 ||
    fail 'xval removed or replaced earlier results'

# Use distinct datasets so a lost space cannot silently select the short stem.
stem='trial two [*] <<'
cp basic.names trial.names
head -n 4 basic.data > trial.data
cp basic.names "$stem.names"
cp basic.data "$stem.data"
run_xval good -f trial F=2 -r +d ||
    fail 'xval could not write the short-stem results'
cp trial.res saved-trial.res
cp trial.o0 saved-trial.o0

run_xval good -f "$stem" F=2 +d +split ||
    fail 'xval failed with a separate spaced filestem'
grep -Fqx "Read 20 cases (3 attributes) from $stem.data" "$stem.o0+split" ||
    fail 'xval did not use the separate spaced filestem'

run_xval good "-f$stem" F=2 +attached ||
    fail 'xval failed with an attached spaced filestem'
cmp -s "$stem.res+split" "$stem.res+attached" &&
    test ! -e "$stem.o0+attached" && test ! -e "$stem.xsum" &&
    cmp -s saved-trial.res trial.res && cmp -s saved-trial.o0 trial.o0 ||
    fail 'xval did not preserve the spaced filestem through file operations'

# A report that fails is a failure of xval, which keeps the fold results.
set +e
run_xval bad -f basic F=2 R=2
bad_exit_code=$?
set -e
if test "$bad_exit_code" -eq 0; then
    printf 'xval returned 0 after report failed\n' >&2
    exit 1
fi
if test ! -s basic.xsum; then
    printf 'xval did not keep basic.xsum after report failed\n' >&2
    exit 1
fi
if ! grep -F 'xval: report failed, keeping basic.xsum' \
    "$test_dir/bad.out" > /dev/null; then
    printf 'xval did not name the file it kept\n' >&2
    cat "$test_dir/bad.out" >&2
    exit 1
fi

printf 'xval tests passed\n'
