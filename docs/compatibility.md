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

## Stable tie order

The library option `ties` selects how continuous split evaluation orders equal
values. The default of the C++ library, `c50.train`, and the command-line
program, `reference`, uses the RuleQuest order. `stable` keeps equal values in
case order and sorts with a radix sort. `C50Classifier` defaults to `stable`.
Pass `ties="reference"` to select the RuleQuest order. The stable order is
defined without reference to the sorting algorithm, so training remains
deterministic across platforms, standard libraries, and split-worker counts.
Soft-threshold bounds and the final cut values always use the reference
order. The command-line program always uses the reference order, so
`C50Classifier` with its default can train a different classifier than `c5.0`
from the same data.

The stable order may produce a classifier that differs from the reference
learner. Two mechanisms are known. The number of candidate cuts, which sets
the threshold cost, can differ by one when the minimum-split boundary falls on
the first case of a group of equal values. Sums of fractional case weights can
also round differently. Either changes a split only when attribute gains are
nearly tied. In 38,800 randomized trainings with ties, case weights, missing
values, boosting, soft thresholds, winnowing, subsets, sampling, and rules,
both orders produced identical classifiers. That evidence does not establish
equality for all data. Use `ties="reference"` when a classifier must match the
reference learner.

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
experimental parallel path is disabled for verbose diagnostics. Attribute
results are published in serial queue order before selection. The cross-worker
workload test checks exact serialized classifier digests at the 10,000-row
boundary. Training-row sampling remains eligible; other training phases remain
serial.

Parallel training must reproduce the classifier produced by the reference
GPL C5.0 implementation, except for explicitly documented floating-point
tie-breaking differences.

Each training operation starts from the state of a fresh C5.0 process, so
reusing a context does not change the classifier.

## Sampling text data

The sampling prescan treats escaped non-whitespace characters as part of a
value and ignores carriage returns as whitespace. Equivalent records with
escaped values or CRLF blank lines now select the same rows as their LF
counterparts at the same sample fraction and seed. In Release 2.07 those
spellings could change the estimated population and the rows selected for
training or evaluation.

The prescan counts records by lines: one record for each line that has a
value and does not end in a comma. Release 2.07 counts the same way. Training
reads records by fields and treats a line break between values as white space.
The two counts agree for one record per line with no trailing comma. They
differ for the layouts below, which the reader accepts. The sample is then
sized from the prescan count, so it does not follow `sample_fraction`
over the records that training reads.

- A line that ends in a comma after its last value counts no record.
- Two records on one line, joined by a period and a space, count one.
- A line break inside a record that does not follow a comma counts an extra
  record.
- A file that mixes these layouts combines their effects.

For a file of 200 records, sampling with `c5.0 -f t -S 50 -I 7` or
`sample_fraction=0.5` and `random_seed=7` reads these cases:

| Layout | Cases read |
| --- | --- |
| One record per line | 100 |
| Every line ends in a comma | 0 |
| Every other line ends in a comma | 50 |
| Two records per line | 50 |
| A line break after the first value of every record | 103 |

Without sampling, every layout trains on all 200 records and gives the same
classifier. When no line counts, the library raises `parse_error` with
`training data contains no cases`, and `c5.0` reads 0 cases and exits with
status 0. Write one record per line, without a trailing comma, to sample
a file.

With a list of class names and no physical attribute fields, each class token
forms one case, including when the schema defines only implicit attributes.
Sampling counts the same class tokens that training reads, and text prediction
returns one result per token. Release 2.07 consumed the first token without
using it, then read a second token as the class, dropping alternate labels.

## Order of discrete values

The order in which a `.names` file declares the values of a discrete attribute
can change the classifier, in this library and in C5.0 Release 2.07. C5.0
partitions cases among the branches of a discrete test in declaration order.
Cases with a missing value contribute fractional weights to every branch, and
the declaration order sets the order of the single-precision sums of those
weights. When two class frequencies at a leaf are equal apart from rounding,
the order decides which class the leaf predicts. Branch compression then groups
that branch with different values.

On the OpenML adult data, the same cases with two declaration orders produced
trees that predicted 2 of 48,842 training cases differently. Three random
permutations of the data rows, with the declaration order fixed, produced
identical classifiers. Keep the `.names` file unchanged when a classifier must
be reproduced.

## Winnowing with case weights

This project deliberately differs from C5.0 Release 2.07 when it winnows data
with a case-weight attribute and no two-class costs file. The imported program
computes the average case weight only after winnowing, so winnowing divides
every positive case weight by zero. Its trial tree then makes no split, and
winnowing discards every attribute, which leaves a single-leaf classifier. The
command-line program and library compute the average before winnowing in that
case and use the relative case weights of classifier construction.

A two-class costs file sets the average to one before winnowing in the
imported program, which then winnows with unnormalized case weights. That
behavior is preserved. Classifiers without winnowing or without a case-weight
attribute are unchanged.

The fix was developed in this project. The C50 R package keeps the imported
order and does not reset the average between calls, so its winnowing result
also depends on the previous training in the same R session. The
`winnow-case-weights` fixture records output from the imported program with
only the average computed before winnowing. The `winnow-case-weight-costs`
fixture records unmodified imported output for the preserved costs case.

## Input validation and failure handling

This project adds checks to the imported parsers, loaders, and allocation
paths. They change how malformed input and allocation failures end, not the
classifiers or predictions for accepted input. The subsections describe each
group of checks.

### Bad values in text input

The C++ and Python text interfaces end a call at the first bad value. This
covers training and prediction data, such as a discrete value that the names
file does not declare, and a continuous value that is not finite. The call
throws `c50::exception` with `error_code::parse_error` in C++ and raises
`ValueError` in Python. The message names the line and the attribute. For an
unreadable token it also names the value, as in ``line 2 of `cases': bad value
of `abc' for attribute `x'``. For a continuous value that is not finite, such
as `nan`, `-inf`, or `1e300`, which overflows `float`, it names the
replacement and not the value: ``line 2 of `cases': value of `x' changed to
`?'``. The same text appears for training data, with `training data` in place
of `cases`.

The `c5.0` program behaves as Release 2.07 does. It prints each bad value with
its line number, uses `?` in its place, and continues. After ten errors it
prints `Error limit exceeded` and stops. It reports a nonfinite continuous
value as a change to `?` and also continues. The program exits 0 when it
continued past fewer than ten errors, and exits 1 at the error limit and on
failures that cannot continue. A library caller that needs the
program's behavior must replace bad values with `?` before the call. The
library has no option that returns the diagnostics and continues.

### Names and data tokens

Malformed names and data tokens are rejected at the same length limit whether
or not diagnostics are printed. Oversized model-property diagnostics are
bounded. These safety fixes change rejection behavior for malformed input, not
classifiers or predictions for accepted input. The same bound applies to class
names generated from continuous-target thresholds. A `discrete N` declaration
must contain a complete integer from 2 through `INT_MAX - 3`. Dynamic value
dictionaries grow with the values read instead of reserving `N` pointer slots
from the declaration. Input lines may exceed the legacy 9,999-byte read
buffer. Per-token length checks still apply.

The line number in a diagnostic of the names, data, cases, and costs readers
has 64 bits, where Release 2.07 holds it in an `int`. Text of more than
2,147,483,647 lines overflowed that counter, so a diagnostic printed a negative
line number, and a build with `-fsanitize=undefined` stopped. The line number
is now correct. The counts of cases and of retained label bytes remain
`int`, as in Release 2.07, and the readers now test them before the addition.
A text of more than `INT_MAX` cases, or whose count of case records or label
bytes would pass `INT_MAX`, ends with the out-of-memory error in place of
wrapping into a negative size. With `sample_fraction` set, Release 2.07 counts
the cases of such a text in the same `int`, wraps, and trains on a sample of a
wrong size. For example, 2,148,483,648 cases with a fraction of 0.001 trained
on 1,014 cases. Both the library and `c5.0` now end that run with the
out-of-memory error.

A name that appears more than once in an `attributes included:` or
`attributes excluded:` list means what one occurrence means. This project
clears the exclusion bit once, whatever the count.

Release 2.07 behaves differently in an `attributes included:` list. It
subtracts the bit once for each occurrence, so `k` occurrences change the
status byte by `2 - 2k`, starting from the declared type. Each subtraction
past zero borrows from the higher type bits. An even count leaves the
exclusion bit set, so the attribute is dropped if reading and training
complete. An odd count of 3 or more clears the bit. With either count, the
borrowed bits can retype the attribute, make every value invalid, or crash
Release 2.07. The outcome depends on the declared type and the count:

- Continuous, date, time, and timestamp attributes crash the reader at 2 and
  3 occurrences. At 4 and 5, every value of the attribute is invalid, so
  Release 2.07 rejects each one. With 10 or more such values it stops with
  `Error limit exceeded` and exit status 1. With fewer, it trains with the
  attribute entirely unknown, which is the classifier without it.
- A `discrete N` attribute has every value invalid at 2 and 3 occurrences, as
  a continuous attribute does at 4 and 5. It is dropped at 4 and becomes
  ordered at 5.
- An explicit discrete attribute is dropped at 2 and 4, and becomes ordered
  at 3 and 5. An ordered attribute is dropped at 2 and 4, and becomes
  unordered at 3 and 5. A retyped attribute can change splits, leaf counts, and
  confidences.
- An attribute with a definition can be dropped, retyped, or crash training,
  depending on the type that the definition yields.

Any such text that Release 2.07 accepts can therefore train a different
classifier from the one that this project trains. A class attribute that the
schema declares and the list names twice or three times is rejected by Release
2.07 with ``target attribute `cls' must be specified by a list of discrete
values``. This project accepts it. Release 2.07 also accepts the class named 4
or 5 times.

An `attributes excluded:` list is not affected. Release 2.07 sets the bit
there, which is idempotent, so both programs give the one-occurrence model for
every type and count.

### Implicit definitions

Implicit definitions reject missing and not-applicable literals without a
preceding operand that determines their type. They also reject nonfinite
numeric literals and expressions nested beyond 100 levels. Token matching and
date and time recognition remain within the definition buffer. These checks
make extreme or malformed definitions reject instead of exhausting resources or
invoking undefined behavior. Accepted definitions within these limits retain
their existing evaluation behavior.

A definition whose value is a string is rejected with the diagnostic
for a bad definition, `value must be a number or a logical value`. Such a
definition is a literal such as `x := "abc".`, or the name of a discrete
attribute, including an ordered attribute, a `discrete N` attribute, and a
Boolean attribute that another definition defines. A string has no case value,
so the imported implementation read the low 32 bits of the address of the
value's name as a `float`. The learner split on those bits, so the
classifier differed between runs and between contexts, predictions did not
match the training cases, and training sometimes failed or crashed. The
library throws `error_code::parse_error` (`ValueError` in Python) and `c5.0`
exits 1. Comparisons that yield a logical value, aliases of continuous, date,
and time attributes, and numeric formulas are unchanged. The only definition
that Release 2.07 handles meaningfully and this project now rejects is one
that stays inert: a literal, or an alias that `attributes excluded:` lists.

The evaluator's operand stack grows with the definition, so every definition
within the nesting limit evaluates, including definitions that leave several
operands pending at each level, such as `1 + 1 * 1 ^ (` repeated. Release 2.07
evaluates with a fixed stack. A definition of 34 levels of that pattern
overflows it, and the reference build used for this repository's comparisons
terminates with a stack-smashing report.

Division rounds its quotient to a precision that Release 2.07 keeps in a
32-bit `int` multiplier. The multiplier starts at 10^p, where p is the number
of decimals that the numerator needs up to a tolerance, at most 6, and gains a
factor of 10 for each digit that scaling strips from the divisor's magnitude
above 1. Once the product passes 2^31 - 1, Release 2.07's `int` wraps, which
is undefined behavior in C, and every compiler and optimization level tried
gives the two's-complement result. This project reproduces that result with
unsigned arithmetic, so a numerator that needs six decimals divided by more
than 1,000, or an integer divided by more than 10^9, rounds to a coarser grid
than the exact quotient needs, and trees, rules, and predictions match
Release 2.07. A multiplier that wraps to negative rounds as its magnitude
does. A multiplier that wraps to 0 yields a not-a-number value, as in Release
2.07. A top-level result is reported as a bad value that changes to `?`, and a
nested one propagates through the enclosing operators.

The multiplier is 10^(p + q) modulo 2^32, where p is the number of decimals
needed to represent the numerator to within 2e-6 of its magnitude, up to 6, and
q is the number of times that the divisor, stored as a 32-bit `float`, divides
by 10 before its magnitude is at most 1. The multiplier is 0 exactly when
p + q is at least 32, because 2^32 divides 10^n only for n of at least 32, and
the quotient is then not a number.

The tolerance scales with the numerator, so a numerator of 1 or more can have
a smaller p than the decimals it has. `123456.25` has two decimals but p = 1,
because rounding it to one decimal errs by 0.05, below the tolerance of 0.247.
`123456.25 / 1.1e29` therefore has p + q = 31 and a finite quotient, while
`0.25 / 1.1e29` has p = 2 and q = 30 and is not a number.

A numerator of six decimals below 1 over a divisor with q = 26 gives a
not-a-number quotient, as in `0.123456 / 1.1e25`, and so does an integer over
a divisor with q = 32, as in `3 / 1.1e31`. A sum of 31 wraps to -2^31 instead
and gives a finite quotient, as in `0.123456 / 1e25` and `3 / 1e31`, because
the nearest `float` to each of those literals lies below the power of ten, so
that q is one less than the literal suggests.

Division by an infinite value, which finite literals can produce through
exponentiation overflow, yields an unknown value, as division by zero does.
The imported implementation never finished evaluating such a definition, so
this change affects no definition that previously completed.

Only `/` by zero or by an infinite value yields an unknown value. A definition
whose value is not finite for a case otherwise, such as `%` by zero, which
gives not-a-number, or an overflowing `exp`, `*`, or `^`, gives a bad value of
that case, as a nonfinite number in a data file does. `c5.0` reports it as
changed to `?` and counts it toward the ten errors that end the run, as
Release 2.07 does. A library call ends at the first such case and throws
`error_code::parse_error` with the line number.

### Continuous target class names

Continuous target intervals retain their Release 2.07 names when those names
are distinct. If two interval names collide at the original precision, C5.0
prints their schema's bounds with enough digits to distinguish the classes.
Models and cost files may use an original name when it identifies one
class. An ambiguous name produces a parse error. Release 2.07 may reject a
model that uses the higher-precision names.

The names reader rejects a defined target with `cannot define target
attribute` according to the number of class thresholds, as Release 2.07 does.
A discrete target, or a continuous target with one threshold, as in `y: 10.`,
is rejected. A continuous target with two or more thresholds, as in
`y: 10, 30.`, is accepted, and the classifier computes each case's class from
the definition. The library and `c5.0` behave alike. This project keeps the
rule, because rejecting those schemas would change which schemas load.

### Model loading

Serialized properties must use the quoted syntax emitted by C5.0. Unquoted
values, incomplete escapes, and trailing property text produce parse errors.
Short model identifiers remain accepted without date recovery.
Recovered timestamp base years must lie between 0 and 9999. Timestamp
conversion uses checked arithmetic and rejects offsets outside the native
integer range or at least one billion minutes after the base. Representable
timestamps retain their existing rounded-minute values.

Model records may end in LF or CRLF. The reader preserves both bytes of a
CRLF inside a quoted property. C5.0 writes model records with LF.

Model loading rejects inconsistent branch counts, invalid attribute kinds,
missing required classes or rule fields, nonfinite numeric properties, and
frequency vectors that disagree with the class schema. Dynamic attribute lists
must fit their declared capacity. Serialized rule and condition arrays grow as
records are read instead of reserving space from untrusted declared counts.
Rules with duplicate conditions are rejected before rule-tree construction can
exhaust its distinct tests. A tree root must have enough total class frequency
to satisfy the predictor's `1e-4` case threshold; unlike child nodes, it has no
parent distribution to use below that threshold. Zero-case child nodes remain
valid and retain their parent-based prediction behavior. These checks reject
malformed artifacts before prediction can index their internal structures.

A rule condition must have an outcome that its type has, whatever the order of
its properties. `result` is valid only on a threshold condition that has
`cut`. A threshold has either `val="N/A"` or a `cut` with its `result`, not
both. A discrete condition names a declared value, and a subset condition has
a single outcome. `model::load` rejects any other text with
`error_code::parse_error`. Release 2.07's loader accepts such text, such as a
discrete condition with `result=">"` or a subset condition with a `result`,
and never fires the rule that holds it. Inspection of such a rule named a value
that does not exist. The rulesets that the learner writes are unchanged and
load with the same predictions.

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

`model::load` rejects a serialized tree of more than `max_tree_depth` levels
with `error_code::parse_error` (`ValueError` in Python), to bound the stack
that parsing needs for untrusted text. The root is level 1, and the default is
1,024 levels. Release 2.07 has no such limit. Pass `std::nullopt` (`None` in
Python) to load deeper trees from text that you trust. The library applies no
limit to text that it wrote: a model from `model::train`, and a model that
unpickling restores, parse any depth that the learner can produce. A tree that
deep still needs stack in proportion to its depth to parse and to predict, as
in Release 2.07. See {doc}`ownership-concurrency` for the stack that each level
needs. A later 1.x release may raise the default limit but never lowers it.
Name it through `c50::default_max_tree_depth`.

Rule indexes are limited to 512 levels. Deeper rulesets use iterative rule
matching, which preserves their predictions without recursive index traversal.
Internal tree nodes must have at least `1e-4` total class frequency. Empty
leaves remain valid and use their parent's distribution. If matching rules
have zero votes and the default class has no matching rule, prediction uses
the default class with confidence `0.5`, as it does when no rules match.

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

## Held-out cases with sampling

With `-S` below 50 percent, the command-line program evaluates a random subset
of the cases that sampling did not select for training. C5.0 Release 2.07 draws
that subset with the C library's `drand48()` without seeding it. The GNU C
library starts that generator from state zero, but BSD C libraries, including
macOS, start from the POSIX default seed, so the evaluated cases and the
printed test results differed between Linux and macOS. The classifier does not
depend on this subset.

This project reproduces the GNU C library sequence on every platform and keeps
the generator state in each context. It resets the state before each read of
held-out cases, which matches the single read of the imported program. The
`multiclass` `sample` fixture was captured on Linux with the GNU C library.

## Timestamp base near New Year

This project deliberately differs from C5.0 Release 2.07 in the model text
that it writes for a `timestamp` attribute within a few hours of New Year.
The imported program takes the base year of the timestamp cuts from the UTC
calendar and writes the `id` date of the model file from the local calendar.
Reading a model takes the base from the year of the `id`. Outside UTC, the two
years differ for up to 14 hours around New Year. A classifier trained then
prints correct results, but its file holds cuts relative to one year and an
`id` that names another, so its cuts shift by a year when the file is read.

The command-line program and the library read the clock once per operation
and take both the base year and the `id` date from the local calendar of that
reading. A model trained in the window now carries cuts consistent with its
`id`. Model text differs from the imported program's only in that window,
in the `cut` values of `timestamp` attributes. The fix was developed in this
project.

## Command-line option values

The command-line program parses numeric option values with `strtod` and
`strtol`, as C5.0 Release 2.07 does, and checks them more strictly. Integer
options (`-v`, `-t`, `-I`, `-u`, `-X`) accept a decimal integer within the
range of `int`. Floating-point options (`-m`, `-c`, `-S`) accept any text that
`strtod` reads in full, such as `1e2` or `0x10`, if the value is finite and
within the range of `float`.

An empty value is the number 0, as in Release 2.07, which only tests that
`strtod` or `strtol` stopped at the terminating null. `-I ''` sets seed 0 and
`-c ''` sets confidence 0, and an empty value for an option with a range that
excludes 0, such as `-m ''`, gets the "illegal value" diagnostic below. A value
that underflows is its rounded value, as in Release 2.07: `-c 1e-400` and the
subnormal `-c 1e-320` train with confidence 0.

A value that overflows its type or is not finite gets the diagnostic that
Release 2.07 prints for a value outside an option's range:
`** illegal value V -- should be between L and H`. This covers `-c inf`,
`-m nan`, `-c 1e999`, `-I 99999999999`, and `-t 99999999999`. The range
printed for `-I` and `-v`, which have no documented range, is that of `int`.
Release 2.07 converted such values without an overflow check. It truncated
`-I 99999999999` to the seed 1215752191, accepted `-m nan`, and reported
`-t 99999999999` as the wrapped value 1.21575e+09. The program now stops with
status 1 for all of them. It prints `Unrecognised option` followed by the
option summary only for a value that is not a number or has trailing text, such
as `-c 25x`, as Release 2.07 does.

## Command-line failure messages

The command-line program exits with status 1 after a failure and prints a
message on the output stream, standard output or the `-o` file, except for a
failure of that stream itself, which goes to standard error. `Error` and the
option checks print their own text, as in C5.0 Release 2.07. The program now
also prints the message of every other failure that the library raises, in the
form `*** message`. These failures include a classifier that cannot be written
or closed, an internal error, and an allocation failure that `Error` did not
report.

Release 2.07 ignored the result of writing and closing a `.tree` or `.rules`
file, so a write failure such as a full disk left a truncated model and exit
status 0. This project reports `*** could not close classifier` or
`*** could not write classifier` and exits 1. This difference is deliberate.

Release 2.07 also ignored the result of opening the `-o` file and of writing
the report. When the file could not be opened, it printed the report on
standard output, created no file, and exited with status 0. When a write to the
`-o` file or to standard output failed, such as a write to a full device, it
lost the report and exited with status 0. This project reports these failures
on standard error, because the report stream is not available, and exits with
status 1:

```text
*** could not open <path>: <reason>
*** could not write <path>: <reason>
*** could not write standard output: <reason>
```

`<reason>` is the operating system's description of the error that the final
flush or close reports. When an earlier write failed and the final flush
succeeds, the C library keeps the error state of the stream but not the error
number, so `<reason>` is `write error`. The program opens the `-o` file before
it prints anything, so a failed open prints no report. It checks the final
flush and close of the `-o` file and the final flush and error state of
standard output, and it does not close standard output. Runs that succeed print
the same output and exit with the same status as before. This difference is
deliberate.

## Read errors

Release 2.07 also treats a failed open of an optional `.test` or `.costs`
file as if the file were absent. An unreadable `.costs` file can therefore
change the classifier while the command reports success. This project treats
only a missing optional file as absent. A file that exists but cannot be
opened produces `*** cannot open file <path>: <reason>` and exits with status
`1`. The `-e` option still ignores a costs file explicitly. A failed reopen of
the required `.data` file during sampled evaluation also ends the run with
that diagnostic. This difference is deliberate.

Release 2.07 treats a failed read of a `.names`, `.data`, `.test`, or
`.costs` file as the end of the input. A `basic.test` that is a directory, for
example, evaluates 0 cases and the program exits with status 0. This project
reports the failure. The command-line program prints
`*** could not read <file>: <reason>` on the output stream, where `<reason>`
is the operating system's description of the error, and exits with status 1.
An ordinary end of file and the limit of 10 data errors are unchanged. This
difference is deliberate.

The C++ and Python entry points read text from memory, so they do not read
files and cannot reach this failure. A read error in the library raises
`c50::exception` with `c50::error_code::io_error`, which Python raises as
`OSError`.

## Training on no cases

When the training data holds no cases, `c5.0` trains a classifier that has a
single leaf of the first class, as Release 2.07 does, and evaluates the test
cases with it. Release 2.07 crashes with a segmentation fault when a tree
classifier, trained on no cases, classifies a case. It dereferences the parent
of the root leaf, which is a null pointer. The same crash occurs with
boosting, winnowing, and subset tests. Rules classifiers and runs without test
cases do not crash.

This project returns no class distribution for that leaf, so every case is
classified as the first class, as the rule classifier does, and the program
exits with status 0. The change affects only runs that crashed. Rules
classifiers with a costs file also train on no cases, and on data in which
every case has one class, as Release 2.07 does. The rule cost normalization
skips the terms that divide by zero, which occur with no cases or when one
class has every case, and the program forms no rules. The library and Python
entry points still reject zero training cases with `ValueError`. Release 2.07
also copies zero bytes through null pointers in this case, which is undefined
behavior but has no visible effect. This project skips those copies.

Cross-validation (`-X`) is different when fewer than two cases remain to
validate: the data file holds none or one case, every case but one has an
unknown class, or `-S` selects none or one case. The attributes do not matter.
The option accepts at least two folds, and each fold needs a case to hold out
and a case to train on. Release 2.07 divides by zero while it sizes the folds
for no case and dies from `SIGFPE` (status 136). For one case, it reduces the
folds to one, trains on no case, prints a standard error of `-nan`, and exits
with status 0, or crashes when the tree classifies the held-out case. `c5.0`
instead prints `cannot cross-validate with no cases` for no case and
`cannot cross-validate with one case` for one, before any fold trains, and
exits with status 1. Runs with two or more remaining cases are unchanged. This
difference is deliberate.

## Cross-validation summaries

`c5.0 -X` and `report` compute the summary of a cross-validation in `float`, as
Release 2.07 does. The program adds the fold values and their squares and takes
the standard error from the difference of the sum of squares and the square of
the sum. The fold cost is also a `float` sum, divided by the fold size. The
output matches Release 2.07, including three inherited limitations:

- A fold value above about 1.8e19 makes the sum of squares infinite. The cost
  file accepts such costs, and the standard error prints as `inf` or `nan`.
- Fold values whose sum exceeds the largest `float` print a mean of `inf`.
  Error costs that sum past the largest `float` print a fold cost of `inf`
  although the cost per case is finite.
- The difference of two nearly equal sums can be negative. Equal fold values
  trigger this in ordinary runs, for example three folds of the same error
  rate, and some such columns print a standard error of `nan`.

The spelling of `nan` and `inf` depends on the C library, for example `nan`,
`-nan`, or `nan(ind)`. The summary arithmetic is not corrected, because the
printed numbers of a run would then differ from those of Release 2.07 for
ordinary inputs as well.

Release 2.07's `report` exited with status 0 when it could not write the
summary, for example to a full device, and `xval` then deleted the fold
results. This project's `report` prints `Cannot write the summary` on standard
error and exits with status 1.

Each `xval` invocation stages its fold rows, learner output, and candidate
summary in a private `.xval.*` directory beside the final summary. After
`report` succeeds, `xval` atomically replaces `<filestem>.res[+label]` with
the complete summary and removes the staging directory. An existing regular
summary keeps its permission bits. A symbolic link to a file at the summary
path is replaced and its target stays intact. With `+d`, a successful run
also publishes `<filestem>.o<repetition>[+label]` files, starting at
repetition 0. It completes every detail copy in the private directory before
replacing any detail path by rename. A failed copy leaves prior details and
the summary intact. Each rename replaces one detail atomically, so a later
rename failure can leave earlier details replaced while retaining the prior
summary. Existing regular details keep their permission bits. A symbolic
link to a file at a detail path is replaced without changing its target.
Without `+d`, a run leaves previously published detail files in place.
Different labels have independent summary and detail files. Overlapping
learners on the same filestem still share the learner's `.tmp` progress file.

If the learner, fold collection, or report fails, `xval` prints the path of
the private directory and preserves any previous summary. The directory
contains the available learner output in `o0`, `o1`, and so on, collected
fold rows in `folds.xsum`, and any output produced by `report` in `report`.
Remove the directory after inspecting these files.

`xval` accepts a quoted filestem containing spaces in both the separate
`-f "trial two"` and attached `"-ftrial two"` forms. When there are fewer cases
than requested folds, the learner reduces the fold count to the number of
cases. `xval` counts the completed hold-out evaluations and adds their case
counts for its summary. It exits with status 1 if fold output is incomplete,
the case count or effective fold count varies across repetitions, or the
report fails. `xval` reports rule counts when `-u` selects rules.

`xval -h` prints help and exits with status 0. An unrecognized option prints a
diagnostic and exits with status 1. If `c5.0` fails, `xval` stops before invoking
`report` and returns the learner's exit status.

Release 2.07's `report` also accepted a fold line with a negative error count,
an error count above the number of cases in the fold, or a negative size, and
included it in the mean. A fold of ten cases with `-1` or `11` errors printed
`-10.0%` or `110.0%`. This project rejects such a line as it rejects a line
that does not parse, with `Cannot parse line` and status 1. It rejects a
negative cost per case in the same way, although `c5.0 -X` cannot write one,
because the costs file rejects a negative cost. Every composite fold line
must start with `composite ruleset`. `report` rejects a malformed header and
reports the required line count when fold lines are missing or surplus. The
output for valid lines is unchanged.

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

## Thresholds near the limits of `float`

A continuous cut lies halfway between two neighboring attribute values. Release
2.07 scores the split between the two values by the case counts on each side,
and only then computes the cut from the `float` sum of the values. When both
values are large and negative, for example `-3e38` and `-2e38`, the sum
overflows to `-inf` and so does the cut. The split that `Divide` then performs
is not the split that was scored: every applicable case is above `-inf`, so
the `<=` branch is empty. Release 2.07 then does one of three things.

- It repeats the node on the same cases, which recurses until the stack
  overflows, and dies from a segmentation fault. This is the usual outcome,
  with trees and with rules.
- It completes because the node has not-applicable cases for the attribute.
  They form a branch of their own and stay out of the `>` branch, so the node
  is not repeated. The cases `-3e38` and `-3e38` of class `a`, `-2e38` of class
  `b`, `0` and `0` of class `a`, and two `N/A` cases of class `b` give
  `x <= -3e+38: a (0)`, `x = N/A: b (2)`, and `x > -3e+38: a (5/1)`.
- It completes after a rounding drift. The weights of the unknown cases change
  by rounding with each repetition of the node. After many repetitions, 1,133
  in one input, the branch of not-applicable cases reaches its minimum weight
  or another test wins. The tree that results can test another attribute.

In the runs that complete with the overflowed cut in the tree, the pruned tree
writes a cut that disagrees with its counts. `AdjustAllThresholds` moves each
cut to the greatest training value at or below it, and `-inf` has none, so it
becomes the smallest value. The tree above writes `x <= -3e+38` over an empty
leaf. The drift outcome has no test on the attribute, so it writes no such cut.

This project uses the lower value for every midpoint that is not in
`[LowVal, HighVal)`. Release 2.07 already does so for a midpoint at or above
the upper value, which is the positive overflow. The partition then matches
the scored split and growth makes progress at every node. A run whose sum
overflows therefore differs from Release 2.07 where Release 2.07 completes,
and this is deliberate, because the result of Release 2.07 there depends on a
rounding path or on how a recursion happens to end. For the cases above, the
tree is `x = N/A: b (2)`, `x <= -3e+38: a (2)`, and `x > -3e+38: a (3/1)`. A
run whose midpoint sum is finite is unchanged. The `float-overflow-cut`
fixture records this project's output for a tree, for rules, and for soft
thresholds, because Release 2.07 crashes. The
`float-overflow-cut-not-applicable` and `float-overflow-cut-weight-sum`
fixtures hold this project's output for runs that Release 2.07 completes with
another tree, and `float-overflow-cut-drift` holds it for a run that completes
after a rounding drift. The library and Python tests train on the same values
with text and dense input.

Soft thresholds (`-p`) compute the same midpoint to place the lower and upper
bounds of a cut. When the `float` sum of the two values around the cut
overflows, in either direction, Release 2.07 writes `inf` or `-inf` for the
midpoint and for a bound. For two cases at `3e38` and `2e38`, `c5.0 -p` then
classifies every training case above the cut by the lower branch and reports
5 errors in 10 cases, and the classifier file holds `mid="inf" high="inf"`.
This project halves each value before it adds them when the sum is not finite,
so the midpoint and both bounds are finite and the same case set has no
errors. A sum that is finite gives the midpoint of Release 2.07 unchanged. The
change alters the classifier only for training values whose `float` sum
overflows, and it is deliberate: this project's model parser rejects a
nonfinite property, so a model with such bounds could not be loaded or used
for prediction. The `float-overflow-bounds` fixture records this project's
output.

## Soft thresholds and values that read as unknown

A continuous value that is stored as the unknown marker is known to the split
search and to the grouping of cases, because they test the flag that a missing
value sets, and that flag is clear. Two kinds of value do this. A token that is
not a number is stored as unknown without setting the flag, in `c5.0` and in
Release 2.07. A number whose `float` has the bits of the unknown marker, such
as `1.5777218104420236e-30`, or of the not-applicable marker, such as `1e-45`,
reaches the same state, in text and in dense input. The threshold adjustment
tests the stored value, so it skips such a case and can move the cut to the
smallest known value of the node. Every case of the node is then at or below
the cut.

Soft thresholds (`-p`) read the case after the last one at the cut to place the
bounds. When the cut is at the last case of the node, that case lies past the
node, and Release 2.07 reads the slot of the case array after it. The slot
holds the first case of a sibling node, a case that cross-validation holds out,
a case that the loader parsed and then discarded or that the end of the file
cut short, or nothing that was written. When nothing was written there, Release
2.07 crashes with a segmentation fault or reads a stray pointer. The `-p`
option with trees, rules, and boosting crashes this way on two cases with `-m
1`, and on four cases, two at `5` and two at one such value, with the default
minimum cases. The C++ dense interface, `c50.train_dense`, and
`C50Classifier(probabilistic_thresholds=True)` reach the same read on finite
input.

This project uses the cut for the midpoint and for both bounds whenever the cut
is at the last case of the node, and does not read the next case. The result of
Release 2.07 there depends on memory outside the node, so a run with such a cut
can differ from Release 2.07. The difference starts at the bounds of that cut.
The bounds change how the training cases classify, so the error counts of a
single tree can differ even when its model file is the same. With boosting,
every later trial can differ as well, in its structure, its leaf classes, the
in-node bounds of its cuts, and its predictions, because boosting reweights the
cases by classifying them through the softened tree. Release 2.07 can also
write a bare cut to the model file while it classified with bounds from a case
outside the node, so the model file alone can hide the difference. For a single
tree without boosting, the bounds of a cut whose next case lies in the node are
the same as before, by reading the code. The trees that Release 2.07 trains
without `-p` are unchanged, including a tree that misclassifies every training
case, because those runs do not read the case. The `soft-threshold-bad-value`,
`soft-threshold-unknown-bits`, and `soft-threshold-smallest-denormal` fixtures
record this project's output, because Release 2.07 has none. The
`soft-threshold-next-case`, `soft-threshold-held-out-case`,
`soft-threshold-discarded-case`, and `soft-threshold-sampled-case` fixtures
record this project's bare cut where Release 2.07 writes bounds from a sibling
node, from a held-out case, and from a discarded case. The library and Python
tests train on the same values with text and dense input.

## Soft thresholds and missing values

Before it places soft bounds (`-p`), C5.0 recomputes the errors of each node.
It sends the cases that lack the tested value down every branch, weighted by
the share of the known cases that follow the branch. Release 2.07 takes that
share from a count of known cases that it never sets when costs do not weight
the cases: the count starts at zero, and the missing cases are subtracted from
it. With missing values the share is negative, so both the weights of the
missing cases and the test of whether a branch keeps enough cases are wrong.
The errors, and the bounds that depend on them, then come out wrong too.

This project counts the known cases of the node, as the weighted path already
does. The change applies only when `-p` is set, costs do not weight the cases,
and cases of a node lack the value that it tests. It can change the `low` and
`high` bounds of a cut, and so the model file and the predictions between the
old and the new bounds. A run without `-p`, and a run whose cases all have
known values, are unchanged. In the `soft-threshold-missing` fixture of 60
cases with six missing values, the root cut is `2.5` in both programs. Release
2.07 writes `low="2.5" mid="2.55" high="2.6"`, and this project writes
`low="2.4" mid="2.55" high="3.2"`. A case with `x` of `2.6` is class `b` with
score 0.82 in Release 2.07 and class `a` with score 0.51 here.

The [comparison with Release 2.07](building-testing.md) checks that this
count is the only difference. It requires the cases that it affects to match a
build of Release 2.07 in which that one statement is corrected.

## Evaluation percentages above 21 million cases

`c5.0` prints a percentage beside each error count and attribute usage in its
evaluation report. Release 2.07 computes each from 100 times a case count in
`int`, which overflows above 21,474,836 cases. The overflow is undefined
behavior. A build with `-fsanitize=undefined` stops at the first product, and
an optimized build prints wrapped values. With 21,500,000
training cases that all use an attribute, Release 2.07 prints `-99%` for its
usage. With 22,000,000 test cases that the tree misclassifies, it prints
`(-95.2%)` for the error rate. From 42,949,673 cases the wrapped product is
positive again, so 44,000,000 errors print a plausible but wrong percentage.
The counts printed beside the percentages are correct.

This project forms the product in 64 bits, so `c5.0` prints `100%` and
`(100.0%)` for those runs. The division and its rounding are those of Release
2.07, and the output below the limit is byte-identical. The utility bands of
`-u` take `SNRules * u` in `int`, which overflows for about 215,000 rules,
and `report` takes the line counts of its `Expecting` messages in `int`. This
project widens both. The library and the Python bindings do not print these
lines and are not affected. The `report-percent-large` target runs the
two cases above, and it is not part of the default tests.

## Class count

The number of classes is not limited, as in C5.0 Release 2.07. The
`many-classes` fixture trains a schema of 4,097 classes and compares its trees,
rules, and console output with Release 2.07.

Memory grows with the square of the class count, as it does in Release 2.07.
Evaluation allocates a confusion matrix of `(classes + 1)^2` integers, and
other per-class arrays add a term linear in the class count. The address space
that the program needed was measured with a Release build on x86-64 Linux, a
12-case training set of one continuous attribute, default options, and
`ulimit -v` bisection. It was about 744 MB for 8,000 classes, 2.9 GB for
16,000 classes, and 11.8 GB for 32,000 classes. That is about 12 bytes per
squared class, or four times the memory for twice the classes. Rule-based
classifiers with `-r` needed more resident memory than trees did, 176 MB
against 114 MB at 4,000 classes. Peak resident memory is lower than the
address space because the program does not touch every page. Plan for the
address-space figure.

When memory is not available, the command-line program reports
`*** unable to allocate sufficient memory` and exits 1, and the library
entry points raise `std::bad_alloc`. The program prints the message for every
allocation failure, including those in storage that Release 2.07 did not
allocate.

Release 2.07 counts the elements of these tables in `int`. For a schema of
46,340 to 65,534 classes, `(classes + 1)^2` exceeds `INT_MAX` but stays below
2^32, the count wraps negative, and Release 2.07 reports out of memory
regardless of the memory available. At 65,535 classes, `(classes + 1)^2` is
exactly 2^32, so the count wraps to 0. Release 2.07 then receives a null
pointer for the zero-element allocation and can crash with a segmentation fault
instead of reporting out of memory. It crashed under a 60 GB address-space
limit and reported out of memory under a smaller one, so the outcome depends on
the available address space. The same wrap applies to boost votes (cases times
classes plus one) and discrete frequencies (attribute values times classes)
whose element counts lie in `[2^31, 2^32)`. This project counts and indexes
these tables in `size_t`, so such inputs train when memory allows. From 65,536
classes, Release 2.07 allocates a wrapped, too-small confusion matrix and
writes out of bounds. This project does not.

## License and affiliation

The project is licensed under GPL-3.0-or-later. C5.0 and RuleQuest are
associated with RuleQuest Research Pty Ltd. This project is not an official
RuleQuest distribution.
