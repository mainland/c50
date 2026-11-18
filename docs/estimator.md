# Scikit-learn estimator

The optional `C50Classifier` adapts dense array-like data to the native dense
C5.0 interface. Install it with NumPy and scikit-learn support:

```sh
python -m pip install 'c50[sklearn]'
```

On Windows, the wheels require the latest supported Microsoft Visual C++
Redistributable (x64) and do not include it. An older runtime is unsupported.
See {ref}`the Windows runtime requirement <windows-runtime>`.

Importing `c50` does not import NumPy or scikit-learn. Applications that use
the estimator import it from the optional module:

```python
import numpy as np

from c50.sklearn import C50Classifier

X = np.asarray([[0.0], [0.5], [2.5], [3.0]])
y = np.asarray(["low", "low", "high", "high"])

classifier = C50Classifier(minimum_cases=1).fit(X, y)
labels = classifier.predict([[0.25], [2.75]])
probabilities = classifier.predict_proba([[0.25], [2.75]])
```

`C50Classifier` follows the scikit-learn estimator protocol. Constructor
arguments remain unchanged until `fit`, learned public attributes use trailing
underscores, and fitted instances work with cloning, pipelines, grid search,
and pickling.

## Input contract

`X` must be a dense, two-dimensional array-like object. Sparse matrices are not
supported: a SciPy sparse matrix or array as `X` or `y`, and a `numpy.matrix`,
raise `TypeError`, as does a categorical value that cannot be hashed, such as a
list, a dict, or a set. `y` must be a one-dimensional classification target
containing at least two classes. `classes_` lists the labels in the same order
as the columns returned by `predict_proba`. It holds the labels as
scikit-learn's input check returns them. NumPy, polars, pyarrow, and PyTorch
labels keep their type, while scikit-learn converts the labels of a pandas
nullable or Arrow-backed dtype, such as `boolean`, `Int64`, `UInt8`,
`bool[pyarrow]`, or `int64[pyarrow]`, to `float64`. As with
`DecisionTreeClassifier`, `classes_` and `predict` then hold floats. Distinct
large integer labels can round to the same float. To preserve all nonmissing
integer labels, convert a nullable `Series` to the corresponding NumPy
integer dtype with `y.to_numpy(dtype=np.int64)` or
`y.to_numpy(dtype=np.uint64)` before fitting.

With `categorical_features=None`, numeric columns are continuous, and Boolean
or non-numeric columns are categorical. For a data frame other than a pandas
`DataFrame`, the library's conversion decides the column types first (see
{ref}`data frames other than pandas <data-frames-other-than-pandas>`). Set
`categorical_features` to a sequence of zero-based indices to override
inference. String column names may also be used when scikit-learn reads string
feature names from the input (see
{ref}`pandas and Array API support <pandas-and-array-api-support>`). A name
must label exactly one column: a name that labels several raises `ValueError`
and lists their positions, so select such a column by index. When an
explicit sequence is present, every unlisted column is continuous. Set
`categorical_features="from_dtype"` to treat exactly the DataFrame columns with
a pandas `category` dtype as categorical, as `HistGradientBoostingClassifier`
does. Every other column, and every column of non-DataFrame input, is then
continuous. `categorical_features` raises `TypeError` when it is a string other
than `"from_dtype"` or another value that is not a sequence, and when an entry
is neither a name nor an integer index, and `ValueError` for an unknown name, an
index outside the columns, or a repeated column.

A categorical column with an ordered pandas `category` dtype becomes a C5.0
ordered discrete attribute. Its categories keep the dtype's order, and C5.0
tests it with one three-way split at a cut between consecutive categories
instead of one branch per category. Use an unordered dtype to treat the
categories as unordered. C5.0 treats an ordered attribute with fewer than three
categories in the training data as unordered.

`None`, numeric NaN, `pd.NA`, and `pd.NaT` represent missing feature values.
`pd.NA` means missing, not not applicable. To mark a value as not applicable,
use `c50.NOT_APPLICABLE` (see
{ref}`Not-applicable values <not-applicable-values>`). A `Decimal` NaN, quiet
or signaling, is missing like any other numeric NaN. Infinite continuous
values, and finite values beyond the single-precision range of about 3.4e38,
are rejected with a `ValueError` that names the feature and, for numeric
columns, the first row. C5.0 stores continuous values as single-precision
floats. An unseen prediction-time category raises `ValueError` by default. Set
`unknown_categories="missing"` to pass unseen categories to C5.0 as missing
values. A category that a pandas `category` dtype declared during fitting, but
that no training row used, is always passed as a missing value, as in
`HistGradientBoostingClassifier`. Such categories are not in `categories_` and
do not change the classifier, so a filtered DataFrame that keeps unused
categories trains the same classifier as one without them.

Real numbers match by value, and other values match only equal values of
their own type. An integer category matches an equal float, so a model fitted
on an integer column accepts the float column that results when a missing
value promotes the column to `float64`, and the reverse. An object column that
holds `1` and `1.0` declares one category, and `categories_` keeps the `int`
form. `Fraction(1)` joins them, because `Fraction` is a real number. `True`
and `1` stay distinct, as do strings and numbers. `Decimal` and `complex` are
not real numbers in this sense, so `Decimal(1)` is a separate category from
`1`, and a model fitted on the integers 1 and 2 rejects `Decimal(1)` as unseen
under `unknown_categories="error"`. Equal `Decimal` values, and equal `complex`
values, form one category whose `categories_` entry has a canonical form, such
as `Decimal("1")` for `Decimal("1.0")`. A `float32` value converts to the
double with the same value, so it matches a fitted `float64` category only
when the two are equal as doubles. `0.5` matches, while `float32(0.1)` does not
match `0.1`. A model fitted on `float32` data matches `float32` values and the
equal doubles.

A `numpy.longdouble` also matches by its exact value, without rounding to a
double. Where it is wider than `float64`, `numpy.longdouble(2**53 + 1)` matches
the integer `2**53 + 1` and not `2**53`. A finite value outside the `float64`
range matches an equal integer, `Fraction`, or long double, and never an
infinity.

Values of any other type keep the form of their first occurrence in
`categories_`. Equal aware `datetime` values in different time zones, such as
12:00 UTC and 14:00 at UTC+2, are one category, and `categories_` and the value
names in `export_text` show the form that occurs first in the training rows.
The same holds for the tuples `(1,)` and `(1.0,)`. The classifier and its
predictions do not depend on the form.

Dates and durations are categorical when NumPy converts them to
`datetime.date`, `datetime.datetime`, or `datetime.timedelta`, or when their
unit is in the scalar group described below. NumPy converts most units to
Python objects when it converts an array to `object`, and the categories are
those objects: `datetime.date` for `datetime64` in `Y`, `M`, `W`, and `D`,
`datetime.datetime` for `datetime64` in `h`, `m`, `s`, `ms`, and `us`, and
`datetime.timedelta` for `timedelta64` in `W`, `D`, `h`, `m`, `s`, `ms`, and
`us`. NumPy converts `datetime64` in `ns`, `ps`, `fs`, and `as`, and
`timedelta64` in `Y`, `M`, `ns`, `ps`, `fs`, and `as`, to `int`. The estimator
keeps those values, which form the scalar group, as `numpy.datetime64` and
`numpy.timedelta64` scalars, so they stay categories. The two forms are
different types, so they never match. A model fitted on `datetime64[ns]` data
rejects the same instants in `datetime64[us]` as unseen under
`unknown_categories="error"`, and the reverse.

Within the scalar group, a value's unit and step are part of its category, so
equal values in two units, such as `ns` and `ps`, or `Y` and `M`, are different
categories on every NumPy release. A model fitted on one rejects the other as
unseen, and a column that mixes them has one category for each unit. Cast the
data to the unit of the training data first.

NumPy also converts some values to `int` in the other units, for reasons that
depend on the value: dates outside the years 1 to 9999, durations outside the
range of `datetime.timedelta`, and generic `timedelta64` values, which carry no
unit. Those values stay integers. A column in which every value converts to
`int` trains as continuous, and a column that mixes such values with dates or
durations is categorical, with the integers as categories of their own. Cast
the data to a unit and a range that avoid them to keep the feature categorical.
NumPy releases before 2.2 convert some durations in `W`, `D`, `h`, `m`, `s`,
and `ms` longer than about 9 million years, positive or negative, to a wrong
`datetime.timedelta` instead of an `int`. Such a value can equal another value
of the column and share its category, as the `int64` maximum in days becomes
`timedelta(days=-1)`. Keep durations within the range of `datetime.timedelta`.

Arrays, lists or object arrays of scalars, and polars and pyarrow tables whose
columns are all nanosecond dates or durations give the same classifier and the
same `categories_`. A pandas `datetime64` column is not equivalent to them: its
values are `pandas.Timestamp` categories, which match only other
`pandas.Timestamp` values. The same instants from `X.to_numpy()` are
`datetime.datetime` values with current pandas and `numpy.datetime64` values
with pandas 2.2, so a model fitted on the data frame raises `ValueError` for an
unseen category when it predicts from the array, and the reverse. Predict with
the same kind of container that you fit with. `NaT` is missing in every unit.

(data-frames-other-than-pandas)=

Except for the tables whose columns are all nanosecond dates or durations, a
data frame other than a pandas `DataFrame` reaches the estimator as its own
library converts the whole table. That conversion may change the type of any
column, for example by turning dates, durations, or Boolean values into
numbers, which train as continuous, or raise. To control the type of each
column, pass a pandas `DataFrame`, for example through `X.to_pandas()`.
Converting a polars table with `to_pandas()` needs pyarrow.

(not-applicable-values)=

## Not-applicable values

C5.0 distinguishes a missing value, which exists but is unknown, from a
not-applicable (N/A) value, which the case has no basis to hold, such as the
number of doors of a case that is not a car. C5.0 spreads a missing value over
the branches of a split and sends an N/A value down a branch of its own, so the
two can train different classifiers.

Mark an N/A cell of `X` with the object `c50.NOT_APPLICABLE`, also importable
as `c50.sklearn.NOT_APPLICABLE`. `fit`, `predict`, `predict_proba`, and
`predict_log_proba` pass the cell to C5.0 as `N/A`, for continuous and
categorical features alike, and the estimator trains the classifier that
`c50.train` trains from text input with `N/A` in those places. A classifier
fitted without N/A values may still predict for cases that have them.

```python
import numpy as np
import c50
from c50.sklearn import C50Classifier

NA = c50.NOT_APPLICABLE
X = np.array([[1.5, "a"], [NA, "b"], [2.5, NA], [0.5, "a"]] * 5, dtype=object)
y = ["u", "v", "u", "v"] * 5
classifier = C50Classifier(minimum_cases=1).fit(X, y)
```

The marker is a singleton. It equals only itself, is hashable, is not a number,
and is not missing to `pandas.isna`. `repr` returns `c50.NOT_APPLICABLE`.
Copying returns the same object, and a pickle names `c50.NOT_APPLICABLE`, not a
private module, so unpickling returns the same object.

- Type inference ignores the marker. A column whose other values are numbers is
  continuous, and a column that holds only the marker and missing values is
  continuous, like a column of only missing values. The marker is never a
  category and never appears in `categories_`.
- A pandas `category` column may list the marker among its categories. The
  estimator treats that category as N/A, leaves it out of `categories_`, and
  keeps the order of the other categories, including the order of an ordered
  dtype.
- A continuous column, whether inferred or set through `categorical_features`,
  accepts the marker. Any other non-number still raises `TypeError`.
- `y` cannot hold the marker: `fit` raises `ValueError`. `sample_weight` has no
  N/A value: a weight that is the marker raises `TypeError`, as any other
  non-numeric weight does (see {ref}`Sample weights <sample-weights>`).
- `unknown_categories`, and categories that a dtype declared but training did
  not use, behave as before. A category named `"N/A"` is an ordinary level.
- `export_text` and `export_json` show N/A branches, such as `'x' is N/A`.

A column that holds the marker has object dtype, which the estimator encodes
one value at a time, more slowly than a `float64` column. Input without the
marker takes the same path and costs as before. A transformer that converts
object columns to numbers, such as `SimpleImputer`, rejects or drops the marker
as it does any other non-number, so apply it only to columns without the
marker.

The adapter maps class labels and categorical values to internal tokens before
constructing the C5.0 names buffer and dense feature matrix. Delimiters and
punctuation in Python values therefore cannot change the generated input
grammar. The original labels and categories remain available through
`classes_` and `categories_`. C5.0 rejects a discrete attribute with one
value, so the buffer declares at least two values for every categorical
feature. A feature with fewer than two categories therefore has branches named
`<unused>` in `export_text` and `export_json`, which no training case reaches.

Prediction is processed in batches of 65,536 rows by default so native case
storage and conversion scratch space do not grow with the complete prediction
input. Set `prediction_batch_size` to a different positive integer, or to
`None` for one batch. Training remains in-memory and retains both the encoded
float64 matrix and native case data while the classifier is built. See
{doc}`large-datasets` for the scale target, limitations, and benchmark.

(pandas-and-array-api-support)=

## pandas and Array API support

DataFrames with string column names preserve `feature_names_in_`. Numeric,
Boolean, string, and categorical columns use the same encoding rules as NumPy
arrays. Prediction requires the fitted column names in their original order.
Nullable pandas columns need no conversion because `pd.NA` is a missing value.

The estimator converts a DataFrame one column at a time. Numeric and Boolean
columns with NumPy dtypes keep those dtypes, so numeric columns are encoded as
quickly as a numeric NumPy array. Nullable numeric columns, such as `Int64` and
`Float64`, are encoded the same way when their features are continuous.
`category` and `string` columns are encoded from their codes, so each distinct
value is examined once. Prediction matches values rather than codes, so a
prediction frame may order or extend its categories differently. Other columns,
including object columns, become object arrays and are encoded one value at a
time. Empty and all-sparse DataFrames are converted as whole arrays. A
DataFrame without rows raises `ValueError` from the scikit-learn input check,
which requires at least one sample. A DataFrame without columns raises
`ValueError` from NumPy, whose message reads "at least one array or dtype is
required". A DataFrame whose columns are all sparse raises `TypeError` and asks
for dense data. When a DataFrame mixes sparse and other columns, the estimator
warns with `UserWarning` and converts each sparse column to a dense array. The
other columns keep their dtypes. `fit` and `predict` raise the same exceptions.

The order in which categories are declared to C5.0 can change the classifier,
as {doc}`compatibility` describes. The estimator therefore derives the order
from the training values, not from the order of the rows. A pandas `category`
column keeps its dtype's order, without unused categories. Other categorical
values are grouped by type, with types ordered by module and name, and sorted
within each type. All real numbers other than `bool` form one group, so `int`
and `float` values sort together. `categories_` lists each feature's categories
in this order. NumPy dates and durations in the scalar group sort by unit, from
`Y` to `as`, then by step, then by count. Other values are put in the order of
their `repr` and then sorted, so that a type with only a partial order, such as
`frozenset`, gets the same order for every order of the rows. Values of any
other type that cannot be sorted keep their order of first occurrence. On the
OpenML adult data, four random permutations of the training rows each trained
the same classifier as the original order.

pandas is a test dependency, not a runtime requirement. The estimator uses CPU
NumPy arrays and returns NumPy arrays. It declares `array_api_support=False`.
It does not promise preservation of another array namespace, device, or dtype.

C5.0 runs on the CPU. The estimator reads `X`, `y`, `sample_weight`, and
`cost_matrix` in `fit`, and `X` in `predict`, `predict_proba`, and `score`, in
the same order for every input:

1. NumPy arrays, including masked arrays, NumPy and Python scalars, strings,
   bytes, lists, tuples, and `None` are used as they are. A masked array keeps
   its data values, and its mask is ignored.
2. pandas objects (`DataFrame`, `Series`, `Index`, and extension arrays) are
   used as they are, with the column-wise conversion described above.
3. Objects with `__dataframe__` or a `columns` attribute, such as polars and
   pyarrow tables, are used as they are, so that scikit-learn reads their
   feature names. scikit-learn reads the names
   of pyarrow tables and polars 1.x frames in every supported version, and
   those of polars 2 frames from version 1.9.0 on. With polars 2 on an earlier
   scikit-learn, the estimator has no `feature_names_in_`: prediction does not
   check the order of the columns, and names in `categorical_features` raise
   `ValueError`. Pass `X` as a NumPy array, or pass indices, in that case.
4. Arrays from an Array API library are converted with `numpy.asarray`, with or
   without `array_api_dispatch`.
5. Any other object that implements an array protocol is converted with
   `numpy.asarray`. That includes PyTorch CPU tensors, polars and pyarrow
   arrays, and objects that implement `__array__`, `__array_interface__`,
   `__array_struct__`, or the buffer protocol. The result has the dtype that
   the array's library hands to NumPy, which the checks in
   {ref}`Sample weights <sample-weights>` judge as they judge a NumPy array. A
   polars or pyarrow array of nanosecond dates or durations raises `TypeError`
   as a weight, as a NumPy array does.

An object that implements none of these protocols, such as a sparse matrix,
goes to scikit-learn unchanged. Results are NumPy arrays. The array's library
decides whether it can be converted. An array in GPU or other device memory, a
tensor that requires gradients, a `bfloat16` tensor, and a polars array of
128-bit integers raise `ValueError` that names the input and chains the
library's exception, as does an object whose protocol probe raises. Any
`Exception` gives the `ValueError`, whatever its type, except `MemoryError`. A
`MemoryError`, and a `BaseException` that is not an `Exception`, such as the
`PanicException` of polars 2.0, propagate. So does an error that scikit-learn's
own conversion of a data frame of step 3 raises. The estimator first converts
such a data frame, other than a pandas one, with `numpy.asarray` to find out
whether it holds dates or durations. A `MemoryError` from that conversion
propagates. After any other exception, scikit-learn's conversion decides the
result. Move an array to CPU memory, detach it, or convert its dtype first.
See the
[scikit-learn Array API contract](https://scikit-learn.org/stable/modules/array_api.html).

With `array_api_dispatch=True`, scikit-learn checks that its inputs belong to
one supported namespace, and that check applies to what step 4 does not
convert: inputs that reach scikit-learn unchanged, and the `y` and
`sample_weight` of `score`, which scikit-learn reads itself. It raises
`TypeError` for them, as it does for `DecisionTreeClassifier`. scikit-learn
1.6 raises it for lists, pandas `Series`, `Index`, and extension arrays, and
polars and pyarrow tables, and for an Array API `y` or `sample_weight` in
`score`. scikit-learn 1.9 raises it for a pandas extension array or `Index` as
`y` and for an xarray `DataArray` as the `y` of `score`. Leave the setting off
for such inputs, or convert them to NumPy arrays first.

CI installs pandas and sets `SCIPY_ARRAY_API=1` before importing SciPy or
scikit-learn so the available NumPy Array API estimator checks run as well.

## Native options and costs

The estimator exposes the low-level training options as cloneable constructor
parameters. `model_kind="tree"` builds a tree, and `model_kind="rules"` builds
a rule set. The remaining parameters control boosting, subset splits,
winnowing, pruning, probabilistic thresholds, sampling, and their corresponding
native numeric settings. `subset_splits` needs memory that grows with the
square of the largest number of categories in any categorical feature, and its
search can take time that grows with the cube of the number of categories of
the feature under test. See {doc}`large-datasets`.

`n_jobs` sets the maximum number of native split-evaluation workers. `None`
means one worker unless a `joblib.parallel_config` context sets another value,
and negative values count back from the number of processors, so `-1` uses all
of them. At most 8 workers are used, and only eligible large nodes use more
than one. The worker count does not change the classifier.

`trials`, `n_jobs`, and `prediction_batch_size` accept instances of
`numbers.Integral`, which include Python and NumPy integers, except `bool`,
`np.bool_`, and `np.timedelta64`. `n_jobs` and `prediction_batch_size` also
accept `None`. `fit` raises `ValueError` for every other value, whatever its
type: `True`, `np.True_`, `np.timedelta64`, a float, a 0-d integer array, and
an object that defines only `__index__`, as well as an out-of-range integer.
This follows scikit-learn's parameter validation, where an invalid parameter
raises at `fit` and not at construction. A parameter that `set_params` changes
after `fit` is validated again where the estimator uses it, so an invalid
`prediction_batch_size` also raises `ValueError` at `predict`, `predict_proba`,
and the other prediction methods. The estimator converts each accepted value to
a Python `int` where it uses it, and leaves the parameter unchanged. The
estimator's annotations for these parameters remain `int`. The low-level count
arguments and the `max_depth` of `export_text` follow a different rule, which
the {doc}`Python API reference <api/python>` states.

`ties` selects the order of equal continuous values when the learner evaluates
splits. The estimator's default, `"stable"`, is faster than `"reference"` and
is deterministic on every platform, but may build a classifier that differs
from the one that Release 2.07 builds from the same data. Pass
`ties="reference"` for Release 2.07's order. `c50.train`, the C++ options, and
`c5.0` default to the reference order. See {doc}`compatibility`.

`random_state` controls training-row sampling, which is the only native use
of randomness. When `sample_fraction` is positive, the estimator draws the
native seed, an integer from 0 through 4095, from
`check_random_state(random_state)`. An integer therefore gives reproducible
sampling, and `None` draws from NumPy's global random state. Without sampling,
no seed is drawn, and a supplied `RandomState` is not advanced.

`cost_matrix` accepts an optional square array in predicted-by-actual order.
Entry `[predicted, actual]` is the cost of predicting the row class when the
column class is correct. The array is converted like `X`, and it must hold real
numbers. A data frame other than a pandas `DataFrame` is converted by its own
library, as `X` is, so its date or duration columns may become counts. An array
of complex, date, or duration dtype raises `ValueError`. So does an object
element that is a NumPy or Python complex, date, or duration value, or an array
of such a dtype, and any object that does not convert to `float`, such as a
`dict`, a generator, or `pandas.NA`. Entries must be finite and nonnegative,
and diagonal entries must be zero. Each entry has the value of its `float64`
conversion, so an entry below the `float64` range, such as `Decimal("1e-400")`,
is a zero cost. A negative zero, `-0.0`, is a valid zero cost. `cost_matrix_`
holds the same converted `float64` values that train the model, in a new array.
Costs must fit the native single-precision representation. Each actual-class
column must have a positive, representable sum of error costs. Consequently,
binary off-diagonal costs must be positive. Individual zero costs are supported
in multiclass matrices whose columns satisfy this requirement.

`ignore_costs=True` ignores costs during both training and prediction. The
model retains no costs data in this mode.

## Class probabilities

`predict_proba` returns rows that sum to one. C5.0's native class scores need
not: a ruleset averages the Laplace accuracies of the rules that match a case,
so its scores sum to less than one, and soft thresholds drop branches that
receive less than 1% of a case. The estimator divides each row by its sum,
which keeps the order of the classes. `predict` returns a class with the
highest probability unless a cost matrix is in use. Under an exact tie
between the highest scores, C5.0 keeps its default class when that class is
among the tied ones. Otherwise it chooses the tied class that comes first in
`classes_`. A single tree starts from the first class, so it always chooses
the first tied class. A ruleset starts from its default class, and a boosted
model starts from the default class of its first trial, which is that
trial's ruleset default or the leading class at the root of its first tree.
The default can be a later class, so the class that `predict` returns may
differ from the one that `classes_[predict_proba(X).argmax(axis=1)]` selects,
because `argmax` always returns the first tied class. A case with no score at
all receives probability one for its predicted class. The low-level
`Model.predict_details` and `predict_details_dense` methods return the native
scores. See {doc}`algorithm` for how C5.0 computes them.

## Feature importances

After `fit`, `attribute_usage_` holds, for each feature, the fraction of
training samples whose classification tests that feature with a known value.
These are the values of C5.0's "Attribute usage" report divided by 100. The
root attribute of a tree has usage one, and the values need not sum to one.
Samples with zero weight are not counted.

`feature_importances_` divides `attribute_usage_` by its sum, so it sums to
one, or is all zeros when the classifier tests no feature. It measures how
often C5.0 consults a feature, not how much the feature reduces impurity, so
it is not comparable with the impurity-based importances of scikit-learn
trees. Tools such as `SelectFromModel` use it for relative ranking. Usage is
computed after training on the training rows, in batches of
`prediction_batch_size`.

(sample-weights)=

## Sample weights

`fit` accepts `sample_weight`, either one finite, nonnegative weight per sample
or a scalar. A weight is a `bool`, `int`, or `float`, a NumPy boolean, integer,
or floating-point number (including `numpy.longdouble`), a `decimal.Decimal`,
a `fractions.Fraction`, or a string or bytes that parses as a number. The
estimator checks the type before it converts any weight to `float64`:

- Arrays of boolean, integer, unsigned, and floating-point kinds are accepted,
  as are objects of the types above in lists, object arrays, and pandas
  columns.
- A string that parses as a number is accepted, and one that does not raises
  `ValueError`.
- The type of each element must be exactly one of those above. A subclass, such
  as an `enum.IntEnum` member or a user subclass of `int`, `float`, `str`, or
  `numpy.float64`, raises `TypeError`. Convert it with `int`, `float`, or `str`
  first. NumPy's own scalar types, such as `numpy.float64`, `numpy.str_`, and
  `numpy.bool_`, are accepted.
- Anything else raises `TypeError`: arrays of datetime, timedelta, complex, and
  structured kinds, and in an object array `None`, `pandas.NA`, `pandas.NaT`,
  `c50.NOT_APPLICABLE`, dates, times, timedeltas, complex numbers, and any
  other object. This includes a real number of another type, such as a gmpy2
  `mpfr`, an mpmath `mpf`, or a SymPy `Float`, even when it is registered as a
  `numbers.Real`. Convert it with `float` first.
- A weight element that is a 0-d array is judged by its dtype. The element
  check comes first, before the shape check. Sequence or array elements of one
  common length whose items are of accepted types make a weight array with more
  than one dimension, which raises `ValueError`. Items of any other type, such
  as `None`, raise `TypeError`. A list, tuple, range, `pandas.Series`, or array
  with one or more dimensions as an element also raises `TypeError`, in a
  ragged list or in an object array.
- A NaN or infinite number, including a `decimal.Decimal`, raises `ValueError`.
  A missing value in an array from another library raises the error for the
  value that the conversion produces. A null in a polars or pyarrow integer or
  floating-point array becomes NaN and raises `ValueError`. A null in a string,
  Boolean, or decimal array, such as a polars `Decimal` or a pyarrow
  `decimal128` array, becomes `None` and raises `TypeError`.
- A negative weight raises `ValueError`.
- The estimator rounds each weight to the nearest `float64`. A finite weight
  that rounds to infinity, or a nonzero weight that rounds to zero, raises
  `ValueError`. This applies to a Python `int`, a `decimal.Decimal`, a
  `fractions.Fraction`, a `numpy.longdouble`, a string, and bytes, which can
  hold values outside the range of `float64`. The other accepted types cannot
  leave it. A `numpy.longdouble` can leave the range only where it is wider
  than `float64`, which excludes Windows and macOS on ARM64.

A `numpy.ma.MaskedArray` of weights is read without its mask, as scikit-learn
reads it, so a masked weight keeps its data value. Set a weight to zero to
remove its sample. A masked `X` is read the same way, by its data values and
without its mask, so a masked cell is not a missing value. Set a missing cell
to `NaN` or `None` instead.

The estimator passes the weights to C5.0 as its case-weight attribute. C5.0
uses case weights when it counts cases but never tests them in a classifier.
The native names buffer includes the case-weight attribute when either
`sample_weight` or `class_weight` supplies weights.

C5.0 divides each case weight by the mean weight, so only the ratios between
weights matter. Multiplying every weight by a constant does not change the
classifier, provided that every weight stays within the range of `float64`
after rounding. A weight outside that range raises `ValueError` instead of
changing the ratios. The estimator divides the weights by their mean before
training. The resulting ratios must fit C5.0's single-precision case weights.

A weight of 2 is therefore not equivalent to repeating a sample. Repetition
increases the total weight, while C5.0 rescales the weights to the number of
samples. Case-count thresholds such as `minimum_cases` and pruning estimates
see different totals. For this reason, scikit-learn's
`check_sample_weight_equivalence_on_dense_data` check fails with the default
options.

C5.0 counts a zero or negative case weight as a weight of one. The estimator
instead follows scikit-learn and removes samples with zero weight before
fitting, so their labels and categories do not appear in `classes_` or
`categories_`. Negative weights are rejected.

`class_weight` weights samples by class. It accepts a mapping from class label
to weight, in which unlisted classes have weight one, or `"balanced"`, which
gives each class the weight `n_samples / (n_classes * n_class_samples)`. As in
scikit-learn, a mapping may name a label that is not a class of `y` only if it
lists every class, and otherwise `fit` raises `ValueError` and names the
unlisted classes. The
estimator applies the type and `float64` conversion rules above to each weight
in the mapping before expanding the weights with scikit-learn's
`compute_sample_weight`. If both weighting parameters are supplied, it
multiplies the factors before dividing by the mean. The products can fall
outside the range of `float64` as long as the normalized ratios fit C5.0's
single-precision case weights. A zero factor removes its samples. Class
weights change the training distribution, while `cost_matrix` changes the
cost of each error. Both may be used together.

Cloning and grid search require constructor parameters that can be deep
copied, and pickling requires serializable parameters. Pass
`class_weight=dict(weights)` to use a read-only mapping such as
`types.MappingProxyType` with those workflows.

## Scikit-learn workflows

Tests fit the estimator in pipelines with a pandas `ColumnTransformer`, grid
search, cross-validation with worker processes, permutation importance,
probability calibration, and bagging, AdaBoost, and stacking ensembles.

With metadata routing enabled, request `sample_weight` for fitting with
`set_fit_request(sample_weight=True)`. Search and cross-validation tools also
pass `sample_weight` to scoring, so request or decline it there with
`set_score_request`. Without routing, pass weights to a pipeline step as
`step__sample_weight`.

`BaggingClassifier` passes each bootstrap sample to estimators that accept
`sample_weight` as weights, the number of times each sample was drawn. C5.0
rescales those weights to their mean, so a sample drawn twice is not the same
as a repeated sample, as described above. `AdaBoostClassifier`
rejects missing values in its own input validation, before C5.0 receives them.

## Split selection and evaluation scoring

`C50Classifier` uses the native C5.0 split-selection policy: gain ratio with
minimum-gain filtering, the native MDL adjustment, and C5.0 tie handling. It
has no `criterion` parameter. The C++ and Python interfaces use the same
learner and preserve the reference classifier behavior, except that `ties`
defaults to `"stable"` for `C50Classifier`, which may build a different
classifier than the reference learner. Pass `ties="reference"` for Release
2.07's order.

Scikit-learn compatibility does not require the parameters accepted by
`DecisionTreeClassifier`. Alternative split criteria would define different
training modes. A future alternative must be implemented and validated in the
C++ core before it is exposed through Python. Reference C5.0 split selection
must remain the only criterion. No alternative criterion is implemented.

Choose an evaluation metric through scikit-learn's `scoring` interface. For
example, reuse `X` and `y` from the example above to select native training
parameters by balanced accuracy while also recording macro-averaged F1:

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    C50Classifier(),
    {"minimum_cases": [1, 2], "confidence_factor": [0.1, 0.25]},
    scoring={"balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"},
    refit="balanced_accuracy",
    cv=2,
)
search.fit(X, y)
classifier = search.best_estimator_
```

The scores evaluate predictions on held-out folds. `refit` chooses the metric
used to select the parameters and refit the estimator on all supplied data.
These settings do not change split selection within a fit. Without an explicit
scorer, the estimator's `score` method reports classification accuracy. See
[scikit-learn's scoring documentation](https://scikit-learn.org/stable/modules/model_evaluation.html#scoring-parameter)
for named metrics and custom scorers.

## Ownership and concurrency

`fit` stores the low-level immutable model in `model_`. Prediction delegates to
that model and creates independent native operation state. Independent fitted
estimators and concurrent prediction operations may run in different threads.
A failed `fit` clears all learned attributes and leaves the estimator unfitted,
including when it previously held a fitted model. A later successful `fit` may
reuse the estimator.

Do not call `fit` on an estimator while another thread is using the same
estimator.
