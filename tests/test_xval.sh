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
    PATH="$test_dir/$1:$PATH" csh -f "$xval" -f basic F=2 R=2 \
        > "$test_dir/$1.out" 2>&1
}

# A summary that report writes removes the fold results.
if ! run_xval good; then
    printf 'xval failed with a working report\n' >&2
    cat "$test_dir/good.out" >&2
    exit 1
fi
if test ! -s basic.res || test -e basic.xsum; then
    printf 'xval did not leave basic.res and remove basic.xsum\n' >&2
    exit 1
fi
rm -f basic.res basic.o*

# A report that fails is a failure of xval, which keeps the fold results.
set +e
run_xval bad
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
