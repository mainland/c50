# Compatibility and provenance

The initial source import is the single-threaded C5.0 Release 2.07 GPL Edition
from RuleQuest Research's `C50.tgz` archive. The imported archive has this
SHA-256 digest:

```text
309db588eda420c06701bf8ae74c06a6c923e9a06e714a598ea761bcadfc5e2e  C50.tgz
```

The modernization retains the file-oriented command-line programs and builds
the same learner as a compiled C++17 library. Regression tests
compare command output, serialized tree and rules models, and row-level
predictions with fixtures captured from the imported implementation.

The `reference-compatibility` test also exercises 32 deterministic,
tie-heavy scenarios across tree and rules models, boosting, subsets,
winnowing, pruning, probabilistic thresholds, costs, sampling, missing values,
and model reloads. It compares normalized serialized-model and exact
prediction digests captured from the C++ core with the imported RuleQuest
sorting algorithms.

Sorting must reproduce the RuleQuest order of records with equal values, not
only a valid sorted order. Soft-threshold bounds accumulate single-precision
case weights through groups of equal values, and case weights and missing
values make those weights fractional, so the order changes the rounded sums. A
standard-library sort passed the 32 scenarios but changed a soft-threshold
bound on other data. The `soft-threshold-ties` command-line fixture holds such
a case, with fractional case weights and output from the unmodified imported
program. The native sort properties compare each permutation with a reference
copy of the original algorithm.

Run the compatibility oracle with:

```sh
ctest --test-dir build -R reference-compatibility --output-on-failure
```

The test executable accepts `--emit-reference` to print replacement digest
initializers. Use that option only after independently establishing that a
deliberate classifier change defines a new compatibility baseline. Do not
regenerate the values merely to make a failure pass.

The in-memory interfaces preserve C5.0 names, data, costs, tree, and rules text
formats. Trained and loaded models expose their serialized classifier so it can
be stored or exchanged with compatible tools.
Library training discards progress and diagnostic output without opening a
temporary file. Text and dense in-memory operations do not require filesystem
access. The command-line program retains its diagnostic and progress files.

The native interface is C++ only. The former C header, handles, status codes,
reserved ABI fields, and header-only facade are removed. Native callers must
rebuild with a compatible C++ toolchain. This API change does not change model
formats, classifier construction, predictions, or the command-line interface.
Python callers retain their existing interface.

Split evaluation can use 1 through 8 workers for a node with at least 10,000
rows and multiple eligible attributes. The default remains one worker. The
experimental parallel path is disabled for verbose diagnostics and
legacy split-value subsampling. Attribute results are published in serial
queue order before selection. The cross-worker workload test checks exact
serialized classifier digests at the 10,000-row boundary. Training-row
sampling remains eligible; other training phases remain serial.

Parallel training must reproduce the classifier produced by the reference
GPL C5.0 implementation, except for explicitly documented floating-point
tie-breaking differences.

## Input validation and failure handling

This project adds checks to the imported parsers, loaders, and allocation
paths. They change how malformed input and allocation failures end, not the
classifiers or predictions for accepted input. The subsections describe each
group of checks.

### Names and data tokens

Malformed names and data tokens are rejected at the same length limit whether
or not diagnostics are printed. Oversized model-property diagnostics are
bounded. These safety fixes change rejection behavior for malformed input, not
classifiers or predictions for accepted input. The same bound applies to class
names generated from continuous-target thresholds. A `discrete N` declaration
must contain a complete integer from 2 through `INT_MAX - 3`, reserving space
for the parser's internal entries without signed overflow.

### Implicit definitions

Implicit definitions reject missing and not-applicable literals without a
preceding operand that determines their type. They also reject expressions
nested beyond 100 levels. Token matching and date and time recognition remain
within the definition buffer. These checks make extreme or malformed
definitions reject instead of exhausting resources or invoking undefined
behavior. Accepted definitions within these limits retain their existing
evaluation behavior.

### Model loading

Serialized properties must use the quoted syntax emitted by C5.0. Unquoted
values, incomplete escapes, and trailing property text produce parse errors.
Short model identifiers remain accepted without date recovery.

Model loading rejects inconsistent branch counts, invalid attribute kinds,
missing required classes or rule fields, nonfinite numeric properties, and
frequency vectors that disagree with the class schema. Dynamic attribute
lists must fit their declared capacity. A tree root must have enough total
class frequency to satisfy the predictor's `1e-4` case threshold; unlike child
nodes, it has no parent distribution to use below that threshold. Zero-case
child nodes remain valid and retain their parent-based prediction behavior.
These checks reject malformed artifacts before prediction can index their
internal structures.

A rule condition must have an outcome that its type has, whatever the order of
its properties. `result` is valid only on a threshold condition that has
`cut`. A threshold has either `val="N/A"` or a `cut` with its `result`, not
both. A discrete condition names a declared value, and a subset condition has
a single outcome. `model::load` rejects any other text with
`error_code::parse_error`. Release 2.07's loader accepts such text, such as a
discrete condition with `result=">"` or a subset condition with a `result`,
and never fires the rule that holds it. The rulesets that the learner writes
are unchanged and load with the same predictions.

The loader accepts split thresholds (`cut`, `low`, `mid`, and `high`) and rule
statistics (`cover`, `ok`, and `lift`) that round to a finite `float` and satisfy
the property's other bounds. The largest positive value that rounds to
`FLT_MAX` is `3.4028235677973362e+38`. The loader once compared the decimal text
with `FLT_MAX` as a `double`, so it rejected `cut="-3.4028235e+38"`, the text
that Release 2.07 and this project write for a cut at the lowest `float`.
Training with such data succeeded, and `predict` then threw
`error_code::parse_error` for the model it had just written. The same check
rejected models with that cut from Release 2.07. The entries in a tree's
`freq` vector must be between zero and `FLT_MAX` when parsed as doubles.

### Costs

Costs must be complete finite nonnegative numbers representable by the native
cost type, including nonzero subnormal values in decimal or hexadecimal
notation. Each actual class requires a finite positive total error cost.
Binary training requires finite positive normalized weights because pruning
and tree construction divide by these weights. Costs that round to zero during
binary normalization raise a parse error.

Cost-based prediction now compares all finite expected costs, including values
above the former `1e38` initial bound. Such models select the least-cost class
instead of accidentally retaining the default class.

Expected costs are computed in single precision, as in Release 2.07. A
product of a class score and a cost that falls below the smallest `float`
rounds to zero or loses most of its digits. With costs near the bottom of the
`float` range, such as nonzero subnormal values, the comparison can then select
a class that is not the least costly, and the confidence can be `NaN` when
every product rounds to zero. Only the ratios between costs decide the
selection, so multiply all costs by a common factor to move them into the
ordinary range. Include the pairs that the file omits, whose cost is 1.

Costs text that sets no cost other than the default of 1 counts as missing.
That includes empty text, text with only comments, text whose entries all have
cost 1, and text whose entries all name one class twice. Loading a model that
requires costs with such text throws `invalid_argument`, or raises `ValueError`
in Python. Release 2.07 ignores a missing or empty costs file, builds no cost
matrix, and predicts without costs. The library reports the error at load
instead, because a cost model without its costs would otherwise fail on every
later prediction. A comment beside a real entry is valid.

### Failure cleanup

Implicit-attribute parsing keeps scratch buffers and pending string literals
owned during exception unwinding. Partially constructed definitions always
have a terminator, including when an allocation fails. Allocation failures
therefore raise `std::bad_alloc` without invalid cleanup reads or leaks, and
the context remains reusable. Accepted expressions and classifier output are
unchanged.

Rule construction retains ownership of incomplete conditions, rulesets, and
rule-tree nodes until publication. Cleanup also releases partially allocated
rule scratch buffers and normalized costs. Allocation failures during rule
training, loading, and prediction leave the context reusable without leaks.
These changes do not alter successful rule selection or classifier output.

Subset pruning releases partially allocated per-attribute value sets and local
scratch arrays if allocation fails. This affects failure cleanup only. Subset
selection, rule contents, and successful predictions are unchanged.

Branch compression completes its replacement-array allocations before changing
child ownership or branch counts. Allocation failure previously let cleanup
scan a smaller array using the original count and leaked recursive scratch.
The repaired failure path raises `std::bad_alloc` and permits context reuse.
The merge order and floating-point arithmetic of successful runs are unchanged.

## Command-line failure messages

The command-line program exits with status 1 after a failure and prints a
message on the output stream, standard output or the `-o` file. `Error`
and the option checks print their own text, as in C5.0 Release 2.07. The
program now also prints the message of every other failure that the library
raises, in the form `*** message`. These failures include a classifier that
cannot be written or closed, an internal error, and an allocation failure that
`Error` did not report.

Release 2.07 ignored the result of writing and closing a `.tree` or `.rules`
file, so a write failure such as a full disk left a truncated model and exit
status 0. This project reports `*** could not close classifier` or
`*** could not write classifier` and exits 1. This difference is deliberate.

## Pruning with two-class costs

With two classes and a costs file, C5.0 weights each training case by a
multiplier for its class. The pessimistic error estimate of a leaf scales with
the other class's multiplier, so a subtree's estimate can exceed the number of
training cases. When Release 2.07 decides whether to replace a subtree with a
leaf or with its largest branch, it gives a missing branch an estimate of the
number of training cases. If no branch qualifies, because each is a leaf,
holds less than 10% of the cases, or tests the subtree's continuous attribute
again, and the subtree's estimate reaches that number, Release 2.07 replaces
the subtree with branch 0, a null pointer, and crashes with a segmentation
fault. Few training cases, a low confidence factor
(`-c`), and a high cost ratio make this likely. Winnowing's trial tree reaches
the same step.

This project compares the branch only when there is one, so such a subtree
becomes a leaf or stays. The change affects only runs that crashed: every
subtree that Release 2.07 prunes without crashing is pruned as before. The fix
was developed in this project, and the C50 R package has the same code as
Release 2.07. The `costs-pruning` and `winnow-costs-pruning` fixtures record
this project's output, because Release 2.07 has none.

## License and affiliation

The project is licensed under GPL-3.0-or-later. C5.0 and RuleQuest are
associated with RuleQuest Research Pty Ltd. This project is not an official
RuleQuest distribution.
