# Model inspection

C++ and Python expose owned tree, ruleset, and ensemble snapshots with
deterministic text and JSON exports.

## Ownership and operation boundary

`model.inspect(context)` returns an owned, copyable `model_inspection` value.
It parses the model through the same validated native loader used by
prediction. The snapshot owns its strings, vectors, and scalar data and remains
valid after the context or model is destroyed. Editing a snapshot cannot change
the model. Inspection uses an exclusive context and leaves it reusable after
failures. Separate contexts may inspect the same immutable model concurrently.

The snapshot describes the retained serialized classifier. Its counts and
thresholds therefore reflect serialization precision, including for newly
trained models. It does not reconstruct unavailable training history or expose
private parser, tree, rule, or allocator structures.

## Trees and metadata

The snapshot contains class names and attribute names in schema order.
All class, feature, child, and ensemble indices are zero-based. Attribute names
include ignored and derived attributes in their original schema positions.

Each tree contains a flat preorder node vector with root index zero. Each node
reports its kind, stored class, weighted case count, and class distribution.
Internal nodes identify the tested feature and ordered outgoing branches.
Branches report an explicit not-applicable, category-equality, less-or-equal,
greater-than, or subset condition and their child index. Subsets preserve
not-applicable membership separately from ordinary category names. Missing
values do not become a fictitious extra branch: the learner distributes their
weight according to its native prediction policy.

Continuous nodes retain the cutoff and lower, middle, and upper soft-threshold
points. Tree statistics distinguish all leaves from leaves with positive
training support. Depth is measured in edges from the root, with separate
maximum depths for all nodes and supported leaves. Per-feature counts count
split nodes in trees and conditions in rulesets. They are not statistical
feature importance. Stored node classes do not replace cost-sensitive or
missing-value prediction.

## Rules and ensembles

Ruleset snapshots preserve serialized rule and condition order, default class,
covered and correctly classified case weights, derived prior, and integer vote
in thousandths. A rules model stores each rule's lift, the ratio of its Laplace
accuracy to its class's prior probability, to six significant digits, and not
the prior. The loader derives the prior from the lift, so rules of the same
class can report priors that differ in about the sixth significant digit.
Predictions do not use the prior or the lift. Conditions use the same public
representation as tree branches. Tree and ruleset ensembles preserve serialized
component order. Exactly one of `trees` and `rulesets` is populated, according
to the model kind. C5.0 combines per-case component confidences, so inspection
does not invent fixed boosting weights or represent the ensemble as an additive
weighted-tree predictor.

## Attribute usage

`model.attribute_usage(context, cases)` classifies each case and counts, for
every attribute, the cases whose classification tests that attribute with a
known value. For an implicit attribute, the attributes used by its definition
also count. The result has one count per attribute in schema order, like the
snapshot's feature names. Both data-file and dense overloads are available.
Python exposes them as `Model.attribute_usage` and
`Model.attribute_usage_dense`.

These are the counts behind the command-line program's "Attribute usage"
report, which divides them by the number of training cases and omits
attributes below one percent. A test trains the regression fixtures through
the library and requires the same report as the imported program for trees,
rules, subsets, winnowing, soft thresholds, boosting, implicit attributes,
case weights, and costs. Like prediction, the operation uses an exclusive
context, and separate contexts may run it on one model concurrently.

## Python and readable output

Python exposes the same native snapshot and deterministic text and JSON
exports. Optional feature and class display names allow an estimator to show
original labels instead of its generated encoding tokens. Exports describe the
model but are not an alternate predictor or a replacement for legacy model
serialization. The snapshot supports node counts, depth limits, and feature-use
reports without application-side parsing of `.tree` or `.rules` files.

## JSON export format

`export_json` writes `format_version` 1 and takes no argument that selects
another version. The document is an object with the fields below. Every index
is zero-based. The output is deterministic, with two-space indentation, ASCII
escapes, and a final newline.

A release that removes or renames a field, or changes the type or the meaning
of one, increments `format_version`. A test lists every path of the export and
fails when a field disappears, changes its name, or changes its type, so that
this section and the output stay equal.

Top-level fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `format_version` | integer | The version of this format, 1. |
| `kind` | string | `tree` or `rules`, the kind of the model. |
| `feature_names` | array of strings | Attribute names in schema order, or the supplied display names. |
| `class_names` | array of strings | Class names in score order, or the supplied display names. |
| `trees` | array | One tree object per ensemble member. Empty for rules. |
| `rulesets` | array | One ruleset object per member. Empty for trees. |

Each tree object has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `nodes` | array | Node objects in preorder. The root is index 0. |
| `leaf_count` | integer | Number of leaves. |
| `supported_leaf_count` | integer | Leaves with positive training support. |
| `depth` | integer | Greatest depth of a node, in edges from the root. |
| `supported_depth` | integer | Greatest depth of a supported leaf. |
| `feature_use` | array of integers | Split nodes that test each attribute. |

Each node object has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `kind` | string | `leaf`, `discrete`, `threshold`, or `subset`. |
| `feature` | integer or null | The tested attribute, null for a leaf. |
| `predicted_class` | integer | The stored class of the node. |
| `case_weight` | number | The weighted count of cases at the node. |
| `class_weights` | array of numbers | The weighted cases of each class. |
| `threshold` | object or null | The soft thresholds of a continuous test. |
| `branches` | array | Branch objects in order, empty for a leaf. |

A threshold object has `cut`, the cutoff, and `lower`, `midpoint`, and `upper`,
the points of the soft threshold. Each branch object has `child`, the index of
the child node, and `condition`, a condition object.

Each ruleset object has `default_class`, the class that applies when no rule
does, `feature_use`, the conditions that test each attribute, and `rules`.
Each rule object has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `conditions` | array | Condition objects that all must hold. |
| `predicted_class` | integer | The class that the rule predicts. |
| `cover` | number | The weighted cases that the rule covers. |
| `correct` | number | The weighted covered cases of the predicted class. |
| `prior` | number | The prior derived from the stored lift. |
| `vote` | integer | The rule's vote in thousandths. |

A condition object, in a branch or a rule, has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `feature` | integer | The tested attribute. |
| `kind` | string | `not_applicable`, `equals`, `less_equal`, `greater`, or `in_subset`. |
| `cut` | number | The cutoff of `less_equal` and `greater`, otherwise 0.0. |
| `values` | array of strings | The category or subset, otherwise empty. |
| `includes_not_applicable` | boolean | Whether an `in_subset` condition includes the not-applicable value, otherwise false. |

The export writes `cut` and `includes_not_applicable` for every condition, as
the C++ condition record does, so `kind` tells which fields apply. A condition
that is not a threshold has `cut` 0.0, and one that is not a subset has
`includes_not_applicable` false. The category names in `values` are the display
names that `value_names` supplies, or the native names.

## Inspect a model

```python
from c50 import Model, export_json, export_text

model = Model.train(
    "low, high.\nsignal: continuous.\n",
    "0, low\n1, low\n2, low\n3, high\n4, high\n5, high\n",
)
snapshot = model.inspect()
tree = snapshot.trees[0]
assert tree.supported_leaf_count == 2
print(export_text(snapshot, include_empty=False))
metadata = export_json(snapshot)
```

`export_text` prints thresholds, which C5.0 stores in single precision, with
the fewest digits that read back as the stored value. For rules it prints the
lift to the six significant digits that the model stores, as the command-line
program reports rules, rather than the derived prior. JSON exports keep the
full double-precision values of the snapshot, including the prior.
`export_text` accepts `max_depth` to truncate display and `include_empty=False`
to omit zero-support tree leaves. These two options do not filter rules. Both
exports accept `feature_names` and `class_names` sequences in schema order.
They also accept `value_names`, one mapping or `None` per schema attribute,
from native categorical value names to display names. Native tokens remain
available in the snapshot. Python fields are read-only, and list accessors
return copies.

A fitted estimator encodes names, labels, and categories as internal tokens.
Its `export_text()` and `export_json()` methods supply the original feature
names, class labels, and categories as display names. Features without string
names are shown as `feature_<index>`.

The estimator's `export_json()` lists `n_features_in_` entries in each
per-feature list, with or without `sample_weight`. It omits the case-weight
attribute that a weighted fit adds to the native schema, which no condition
tests. `c50.export_json` applied to `model_.inspect()` keeps that entry,
because the native schema includes it.
