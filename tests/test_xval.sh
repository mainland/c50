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
# per combination of real and controlled programs.
mkdir "$test_dir/good" "$test_dir/bad" "$test_dir/learner-fails" \
    "$test_dir/missing-heading" "$test_dir/work"
for variant in good bad; do
    ln -s "$c50_binary" "$test_dir/$variant/c5.0"
done
ln -s "$report_binary" "$test_dir/good/report"
ln -s "$report_binary" "$test_dir/missing-heading/report"
printf '#!/bin/sh\nexit 1\n' > "$test_dir/bad/report"
cat > "$test_dir/learner-fails/c5.0" <<'EOF'
#!/bin/sh
"$C50_BINARY" "$@" || exit "$?"
# The last argument is the repetition's seed. Fail after the second run.
for seed in "$@"; do :; done
if test "$seed" -eq 1; then
    exit 17
fi
EOF
cat > "$test_dir/learner-fails/report" <<'EOF'
#!/bin/sh
touch report-called
exec "$REPORT_BINARY" "$@"
EOF
cat > "$test_dir/missing-heading/c5.0" <<'EOF'
#!/bin/sh
"$C50_BINARY" "$@" | sed '/^Evaluation on hold-out data /d'
EOF
chmod +x "$test_dir/bad/report" "$test_dir/learner-fails/c5.0" \
    "$test_dir/learner-fails/report" "$test_dir/missing-heading/c5.0"

cp "$script_dir/fixtures/basic/basic.names" "$test_dir/work/"
cp "$script_dir/fixtures/basic/basic.data" "$test_dir/work/"
cd "$test_dir/work"

run_xval()
{
    variant=$1
    shift
    PATH="$test_dir/$variant:$PATH" C50_BINARY="$c50_binary" \
        REPORT_BINARY="$report_binary" csh -f "$xval" "$@" \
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

# Renaming the attribute or class leaves the fold measurements unchanged.
run_xval good -f basic F=2 +reference ||
    fail 'xval could not summarize the reference folds'
sed 's/^signal:/Read 2 cases signal:/' basic.names > branch-label.names
cp basic.data branch-label.data
run_xval good -f branch-label F=2 ||
    fail 'xval could not summarize folds with a read-count attribute name'
cmp -s basic.res+reference branch-label.res ||
    fail 'xval counted printed tree branches as cases'

sed 's/^low, high\./low, high <<./' basic.names > class-label.names
sed 's/,high$/,high <</' basic.data > class-label.data
run_xval good -f class-label F=2 ||
    fail 'xval could not summarize folds with a class name ending in <<'
cmp -s basic.res+reference class-label.res ||
    fail 'xval included a confusion-matrix line in the fold results'

# Keep the earlier summary if the learner prints rows without hold-out
# headings.
cp basic.res+reference saved-reference.res
parse_exit_code=0
run_xval missing-heading -f basic F=2 +reference || parse_exit_code=$?
test "$parse_exit_code" -eq 1 &&
    cmp -s saved-reference.res basic.res+reference &&
    test -f basic.xsum && test -s basic.o0+reference ||
    fail 'xval published a summary from incomplete fold evaluations'

# The default ten requested folds reduce to the number of cases on small
# datasets. Report both repetitions in each summary.
cp basic.names small.names
for cases in 2 3 4 5 6 7 8 9; do
    head -n "$cases" basic.data > small.data
    run_xval good -f small R=2 ||
        fail "xval failed after reducing the fold count to $cases"
    test "$(grep -Ec '^[[:space:]]+[12][[:space:]]' small.res)" -eq 2 ||
        fail "xval did not report both repetitions for $cases cases"
done

# Cross-validation pools the data and test files before choosing the folds.
head -n 4 basic.data > small.data
tail -n 2 basic.data > small.test
run_xval good -f small ||
    fail 'xval could not summarize the combined data and test files'
test "$(grep -Ec '^[[:space:]]+[1-6][[:space:]]' small.res)" -eq 6 ||
    fail 'xval did not report all six folds from the combined files'

# Sampling can leave 7, 5, and 6 cases after omitting unknown classes.
# Eighteen fold lines fit the report's shape but describe different runs.
cp basic.names varying.names
awk 'BEGIN { FS = OFS = "," }
    NR ~ /^(3|5|7|10|1[5-9]|20)$/ { $4 = "?" }
    { print }' basic.data > varying.data
fold_exit_code=0
run_xval good -f varying -S 55 R=3 || fold_exit_code=$?
test "$fold_exit_code" -eq 1 ||
    fail 'xval treated repetitions with different fold counts as uniform'
grep -Fq 'inconsistent fold counts' "$test_dir/good.out" ||
    fail 'xval did not diagnose the inconsistent fold counts'
if test -e varying.res; then
    fail 'xval invoked report with inconsistent fold counts'
fi
test "$(grep -Ec '<<[[:space:]]*$' varying.o0)" -eq 7 &&
    test "$(grep -Ec '<<[[:space:]]*$' varying.o1)" -eq 5 &&
    test "$(grep -Ec '<<[[:space:]]*$' varying.o2)" -eq 6 &&
    test "$(grep -Ec '<<[[:space:]]*$' varying.xsum)" -eq 18 ||
    fail 'xval did not keep all the fold results with inconsistent counts'

# A fixed fold count still requires equal numbers of cases to report errors
# correctly in each fold.
case_exit_code=0
run_xval good -f varying -S 55 F=2 R=3 +fixed-folds || case_exit_code=$?
test "$case_exit_code" -eq 1 ||
    fail 'xval treated repetitions with different case counts as uniform'
grep -Fq 'inconsistent case counts' "$test_dir/good.out" ||
    fail 'xval did not diagnose the inconsistent case counts'
if test -e varying.res+fixed-folds; then
    fail 'xval invoked report with inconsistent case counts'
fi
repetition=0
for cases in 7 5 6; do
    detail="varying.o$repetition+fixed-folds"
    grep -q "^Read $cases cases " "$detail" &&
        test "$(grep -Ec '<<[[:space:]]*$' "$detail")" -eq 2 ||
        fail "xval did not keep two folds for the repetition with $cases cases"
    repetition=$((repetition + 1))
done
test "$(grep -Ec '<<[[:space:]]*$' varying.xsum)" -eq 6 ||
    fail 'xval did not keep the fold results with inconsistent case counts'

# Utility selection implies rules for either argument form.
run_xval good -f basic F=2 -u 3 ||
    fail 'xval failed with a separate utility argument'
grep -q 'Fold[[:space:]]*Rules' basic.res ||
    fail 'xval mislabeled rules with a separate utility argument'
run_xval good -f basic F=2 -u3 ||
    fail 'xval failed with an attached utility argument'
grep -q 'Fold[[:space:]]*Rules' basic.res ||
    fail 'xval mislabeled rules with an attached utility argument'

# A report that fails is a failure of xval, which keeps the fold results.
report_exit_code=0
run_xval bad -f basic F=2 R=2 || report_exit_code=$?
test "$report_exit_code" -eq 1 ||
    fail 'xval did not return failure after report failed'
if test ! -s basic.xsum || test ! -s basic.o0 || test ! -s basic.o1; then
    fail 'xval did not keep the fold results after report failed'
fi
grep -Fq 'xval: report failed, keeping basic.xsum' "$test_dir/bad.out" ||
    fail 'xval did not name the file it kept'

# Help is successful, while an unknown option is an error.
run_xval good -h || fail 'xval help did not return success'
grep -Fq 'Summary of options for xval' "$test_dir/good.out" ||
    fail 'xval did not print help'
if grep -Fq 'unrecognised or inappropriate option' "$test_dir/good.out"; then
    fail 'xval diagnosed help as an invalid option'
fi
if run_xval good -z; then
    fail 'xval returned success for an invalid option'
fi
grep -Fq 'unrecognised or inappropriate option -z' "$test_dir/good.out" ||
    fail 'xval did not diagnose the invalid option'

# A learner's complete fold output cannot override a failing exit status.
learner_exit_code=0
run_xval learner-fails -f basic F=2 R=3 +failed ||
    learner_exit_code=$?
test "$learner_exit_code" -eq 17 ||
    fail 'xval did not return the failing learner status'
if test -e report-called || test -e basic.res+failed ||
    test -e basic.o2+failed; then
    fail 'xval continued after the learner failed'
fi
test "$(grep -Ec '<<[[:space:]]*$' basic.o0+failed)" -eq 2 &&
    test "$(grep -Ec '<<[[:space:]]*$' basic.o1+failed)" -eq 2 &&
    test "$(grep -Ec '<<[[:space:]]*$' basic.xsum)" -eq 2 ||
    fail 'xval did not keep the output from the completed and failed learners'

printf 'xval tests passed\n'
