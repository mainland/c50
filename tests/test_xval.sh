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
    "$test_dir/missing-heading" "$test_dir/paused-report" \
    "$test_dir/copy-fails" "$test_dir/copy-capture" "$test_dir/work"
for variant in good bad paused-report copy-fails copy-capture; do
    ln -s "$c50_binary" "$test_dir/$variant/c5.0"
done
ln -s "$report_binary" "$test_dir/good/report"
ln -s "$report_binary" "$test_dir/copy-fails/report"
ln -s "$report_binary" "$test_dir/copy-capture/report"
ln -s "$report_binary" "$test_dir/missing-heading/report"
cat > "$test_dir/bad/report" <<'EOF'
#!/bin/sh
printf 'partial report\n'
exit 1
EOF
cat > "$test_dir/paused-report/report" <<'EOF'
#!/bin/sh
# The wrapper has finished learning and opened this report's input.
touch report-ready
retries=100
while test ! -f report-resume && test "$retries" -gt 0; do
    sleep 0.1
    retries=$((retries - 1))
done
test -f report-resume || exit 1
exec "$REPORT_BINARY" "$@"
EOF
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
cat > "$test_dir/copy-fails/cp" <<'EOF'
#!/bin/sh
case "$2" in
    */.xval.*/o1) : > "$3"; exit 1 ;;
esac
exec /bin/cp "$@"
EOF
cat > "$test_dir/copy-capture/cp" <<'EOF'
#!/bin/sh
case "$2" in
    */.xval.*/o[0-9]*)
        /bin/cp "$2" "$C50_XVAL_CAPTURE_DIR/expected-${2##*/}" || exit 1 ;;
esac
exec /bin/cp "$@"
EOF
chmod +x "$test_dir/bad/report" "$test_dir/learner-fails/c5.0" \
    "$test_dir/learner-fails/report" "$test_dir/missing-heading/c5.0" \
    "$test_dir/paused-report/report" "$test_dir/copy-fails/cp" \
    "$test_dir/copy-capture/cp"

cp "$script_dir/fixtures/basic/basic.names" "$test_dir/work/"
cp "$script_dir/fixtures/basic/basic.data" "$test_dir/work/"
cd "$test_dir/work"

run_xval()
{
    variant=$1
    shift
    PATH="$test_dir/$variant:$PATH" C50_BINARY="$c50_binary" \
        C50_XVAL_CAPTURE_DIR="$test_dir" \
        REPORT_BINARY="$report_binary" csh -f "$xval" "$@" \
        > "$test_dir/$variant.out" 2>&1
}

fail()
{
    printf '%s\n' "$1" >&2
    cat "$test_dir/$variant.out" >&2
    exit 1
}

diagnostics()
{
    sed -n 's/^xval: kept diagnostics in //p' "$test_dir/$variant.out"
}

# Reject an invalid repetition count before creating private diagnostics.
tab=$(printf '\t')
for count in '' " $tab" 0 -1 +2 invalid '2 junk' "2${tab}3" \
    2147483648 " 2147483648$tab"; do
    count_exit_code=0
    run_xval good -f basic F=2 "R=$count" || count_exit_code=$?
    test "$count_exit_code" -eq 1 &&
        grep -Fq 'repetition count must be an integer' "$test_dir/good.out" ||
        fail "xval did not diagnose repetition count '$count'"
    set -- .xval.*
    test "$1" = '.xval.*' && test ! -e basic.res ||
        fail "xval created files for repetition count '$count'"
done

# An unlabeled run keeps earlier labeled details and the unlabeled file for a
# repetition it did not run.
run_xval good -f basic F=2 "R=$tab 02 $tab" +audit +d ||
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
cmp -s saved.res basic.res || fail 'padding changed the two-repetition report'
set -- .xval.*
test "$1" = '.xval.*' || fail 'xval kept staging files after success'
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
    test ! -e "$stem.o0+attached" &&
    cmp -s saved-trial.res trial.res && cmp -s saved-trial.o0 trial.o0 ||
    fail 'xval did not preserve the spaced filestem through file operations'

# Stage the report beside its destination, including for a spaced parent.
directory='nested [*] directory'
mkdir "$directory"
cp "$stem.names" "$stem.data" "$directory"
run_xval good -f "$directory/$stem" F=2 +d +nested ||
    fail 'xval failed with a spaced parent directory'
cmp -s "$stem.res+split" "$directory/$stem.res+nested" &&
    test -s "$directory/$stem.o0+nested" ||
    fail 'xval did not publish results beside the input'

# Renaming the attribute or class leaves the fold measurements unchanged.
run_xval good -f basic F=2 +reference +d ||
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
cp basic.o0+reference saved-reference.o0
parse_exit_code=0
run_xval missing-heading -f basic F=2 +reference || parse_exit_code=$?
parse_dir=$(diagnostics)
test "$parse_exit_code" -eq 1 &&
    cmp -s saved-reference.res basic.res+reference &&
    cmp -s saved-reference.o0 basic.o0+reference &&
    test -f "$parse_dir/folds.xsum" && test -s "$parse_dir/o0" ||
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
fold_dir=$(diagnostics)
test "$(grep -Ec '<<[[:space:]]*$' "$fold_dir/o0")" -eq 7 &&
    test "$(grep -Ec '<<[[:space:]]*$' "$fold_dir/o1")" -eq 5 &&
    test "$(grep -Ec '<<[[:space:]]*$' "$fold_dir/o2")" -eq 6 &&
    test "$(grep -Ec '<<[[:space:]]*$' "$fold_dir/folds.xsum")" -eq 18 ||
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
case_dir=$(diagnostics)
repetition=0
for cases in 7 5 6; do
    detail="$case_dir/o$repetition"
    grep -q "^Read $cases cases " "$detail" &&
        test "$(grep -Ec '<<[[:space:]]*$' "$detail")" -eq 2 ||
        fail "xval did not keep two folds for the repetition with $cases cases"
    repetition=$((repetition + 1))
done
test "$(grep -Ec '<<[[:space:]]*$' "$case_dir/folds.xsum")" -eq 6 ||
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

# A second label can finish while the first report has its fold rows open.
run_xval good -f basic F=2 +serial-tree ||
    fail 'xval could not produce the serial tree report'
run_xval good -f basic F=2 -r +serial-rules ||
    fail 'xval could not produce the serial rules report'
run_xval paused-report -f basic F=2 +parallel-tree &
paused_pid=$!
retries=100
while test ! -f report-ready && test "$retries" -gt 0; do
    sleep 0.1
    retries=$((retries - 1))
done
if test ! -f report-ready; then
    touch report-resume
    wait "$paused_pid" || :
    variant=paused-report fail 'xval did not reach report'
fi
rules_exit_code=0
run_xval good -f basic F=2 -r +parallel-rules || rules_exit_code=$?
touch report-resume
wait "$paused_pid" || variant=paused-report fail 'the paused report failed'
test "$rules_exit_code" -eq 0 &&
    cmp -s basic.res+serial-rules basic.res+parallel-rules &&
    cmp -s basic.res+serial-tree basic.res+parallel-tree ||
    fail 'overlapping xval runs did not produce their serial reports'

# Replacing a report preserves its permission bits across different umasks.
chmod 640 basic.res+parallel-tree
variant=good
(umask 077; run_xval good -f basic F=2 +parallel-tree) ||
    fail 'xval could not replace a report under a different umask'
test "$(LC_ALL=C ls -ld basic.res+parallel-tree | cut -c 2-10)" = 'rw-r-----' &&
    cmp -s basic.res+serial-tree basic.res+parallel-tree ||
    fail 'xval changed the mode or content of the replaced report'

# Publishing to a symlink replaces that entry and leaves its target intact.
printf 'earlier target\n' > report-target
ln -s report-target basic.res+link
run_xval good -f basic F=2 +link || fail 'xval could not replace a report link'
test ! -L basic.res+link &&
    grep -qx 'earlier target' report-target &&
    cmp -s basic.res+serial-tree basic.res+link ||
    fail 'xval did not replace the report link at its own path'

# A failed detail copy must leave previous detail and summary files complete.
printf 'previous detail\n' > basic.o0+copy-failure
printf 'previous second detail\n' > basic.o1+copy-failure
printf 'previous summary\n' > basic.res+copy-failure
detail_exit_code=0
run_xval copy-fails -f basic F=2 R=2 +copy-failure +d ||
    detail_exit_code=$?
detail_dir=$(diagnostics)
test "$detail_exit_code" -eq 1 &&
    grep -qx 'previous detail' basic.o0+copy-failure &&
    grep -qx 'previous second detail' basic.o1+copy-failure &&
    grep -qx 'previous summary' basic.res+copy-failure &&
    test -s "$detail_dir/o0" && test -s "$detail_dir/o1" ||
    fail 'xval damaged published results after a detail copy failed'

# Completed details replace symlinks and retain the exact learner transcript.
printf 'prior target\n' > detail-target
ln -s detail-target basic.o0+detail-link
run_xval copy-capture -f basic F=2 R=2 +detail-link +d ||
    fail 'xval could not publish complete detail files'
test ! -L basic.o0+detail-link &&
    grep -qx 'prior target' detail-target &&
    cmp -s "$test_dir/expected-o0" basic.o0+detail-link &&
    cmp -s "$test_dir/expected-o1" basic.o1+detail-link &&
    test -s basic.res+detail-link ||
    fail 'xval followed a detail link or changed the learner transcript'

# Replacing a regular detail preserves its permission bits under a new umask.
chmod 640 basic.o0+detail-link
(umask 077; run_xval copy-capture -f basic F=2 +detail-link +d) ||
    fail 'xval could not replace a regular detail under a different umask'
test "$(LC_ALL=C ls -ld basic.o0+detail-link | cut -c 2-10)" = 'rw-r-----' &&
    cmp -s "$test_dir/expected-o0" basic.o0+detail-link ||
    fail 'xval changed the mode or content of a replaced detail'

# A report can write output before failing. Keep the previous summary and
# give each failed run its own diagnostics even when it uses the same label.
for attempt in 1 2; do
    report_exit_code=0
    run_xval bad -f basic F=2 R=2 +reference +d || report_exit_code=$?
    test "$report_exit_code" -eq 1 &&
        cmp -s saved-reference.res basic.res+reference &&
        cmp -s saved-reference.o0 basic.o0+reference &&
        test ! -e basic.o1+reference ||
        fail 'xval published a report after report failed'
    report_dir=$(diagnostics)
    test -s "$report_dir/folds.xsum" &&
        test -s "$report_dir/o0" && test -s "$report_dir/o1" &&
        grep -qx 'partial report' "$report_dir/report" ||
        fail 'xval did not keep the diagnostics after report failed'
    if test "$attempt" -eq 1; then
        first_report_dir=$report_dir
    fi
done
test "$first_report_dir" != "$report_dir" &&
    test -s "$first_report_dir/folds.xsum" ||
    fail 'the second failure replaced the earlier diagnostics'

# A summary path occupied by a directory is a publication failure.
mkdir basic.res+blocked
printf 'prior detail\n' > basic.o0+blocked
publish_exit_code=0
run_xval good -f basic F=2 +blocked +d || publish_exit_code=$?
publish_dir=$(diagnostics)
test "$publish_exit_code" -eq 1 && test ! -e basic.res+blocked/report &&
    grep -qx 'prior detail' basic.o0+blocked &&
    cmp -s saved-reference.res "$publish_dir/report" ||
    fail 'xval did not keep the complete report after publication failed'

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
learner_dir=$(diagnostics)
test "$(grep -Ec '<<[[:space:]]*$' "$learner_dir/o0")" -eq 2 &&
    test "$(grep -Ec '<<[[:space:]]*$' "$learner_dir/o1")" -eq 2 &&
    test ! -e "$learner_dir/o2" &&
    test "$(grep -Ec '<<[[:space:]]*$' "$learner_dir/folds.xsum")" -eq 2 ||
    fail 'xval did not keep the output from the completed and failed learners'

printf 'xval tests passed\n'
