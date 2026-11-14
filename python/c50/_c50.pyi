# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

from typing import Any, ClassVar, SupportsIndex, final

import numpy as np
from numpy.typing import NDArray

class C50Error(RuntimeError): ...

@final
class ModelKind:
    """A pybind11 enumeration, not an ``enum.Enum``.

    It cannot be iterated or subscripted. Use the members, ``__members__``,
    ``name``, and ``value``.
    """

    TREE: ClassVar[ModelKind]
    """A decision tree or boosted tree ensemble."""
    RULES: ClassVar[ModelKind]
    """A ruleset or boosted ruleset ensemble."""
    __members__: ClassVar[dict[str, ModelKind]]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class TieOrder:
    """A pybind11 enumeration, not an ``enum.Enum``.

    It cannot be iterated or subscripted. Use the members, ``__members__``,
    ``name``, and ``value``.
    """

    REFERENCE: ClassVar[TieOrder]
    """Reproduce the tie order of the reference C5.0 learner."""
    STABLE: ClassVar[TieOrder]
    """Keep equal values in case order with a faster sort.

    Classifiers are deterministic on every platform but may differ from the
    reference learner.
    """
    __members__: ClassVar[dict[str, TieOrder]]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class NodeKind:
    """A pybind11 enumeration, not an ``enum.Enum``.

    It cannot be iterated or subscripted. Use the members, ``__members__``,
    ``name``, and ``value``.
    """

    LEAF: ClassVar[NodeKind]
    """Terminal class distribution."""
    DISCRETE: ClassVar[NodeKind]
    """One branch per categorical value, including N/A."""
    THRESHOLD: ClassVar[NodeKind]
    """Continuous cutoff, possibly with soft thresholds."""
    SUBSET: ClassVar[NodeKind]
    """Branches containing subsets of categorical values."""
    __members__: ClassVar[dict[str, NodeKind]]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class ConditionKind:
    """A pybind11 enumeration, not an ``enum.Enum``.

    It cannot be iterated or subscripted. Use the members, ``__members__``,
    ``name``, and ``value``.
    """

    NOT_APPLICABLE: ClassVar[ConditionKind]
    """The feature has the distinct N/A value."""
    EQUALS: ClassVar[ConditionKind]
    """The feature equals the one named category."""
    LESS_EQUAL: ClassVar[ConditionKind]
    """The feature is at or below the cutoff."""
    GREATER: ClassVar[ConditionKind]
    """The feature is above the cutoff."""
    IN_SUBSET: ClassVar[ConditionKind]
    """The feature belongs to the named subset."""
    __members__: ClassVar[dict[str, ConditionKind]]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class SplitCondition:
    @property
    def feature(self) -> int: ...
    @property
    def kind(self) -> ConditionKind: ...
    @property
    def cut(self) -> float: ...
    @property
    def values(self) -> list[str]: ...
    @property
    def includes_not_applicable(self) -> bool: ...

@final
class ContinuousThreshold:
    @property
    def cut(self) -> float: ...
    @property
    def lower(self) -> float: ...
    @property
    def midpoint(self) -> float: ...
    @property
    def upper(self) -> float: ...

@final
class TreeBranch:
    @property
    def condition(self) -> SplitCondition: ...
    @property
    def child(self) -> int: ...

@final
class TreeNode:
    @property
    def kind(self) -> NodeKind: ...
    @property
    def feature(self) -> int | None: ...
    @property
    def predicted_class(self) -> int: ...
    @property
    def case_weight(self) -> float: ...
    @property
    def class_weights(self) -> list[float]: ...
    @property
    def threshold(self) -> ContinuousThreshold | None: ...
    @property
    def branches(self) -> list[TreeBranch]: ...

@final
class TreeInspection:
    @property
    def nodes(self) -> list[TreeNode]: ...
    @property
    def leaf_count(self) -> int: ...
    @property
    def supported_leaf_count(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def supported_depth(self) -> int: ...
    @property
    def feature_use(self) -> list[int]: ...

@final
class RuleInspection:
    @property
    def conditions(self) -> list[SplitCondition]: ...
    @property
    def predicted_class(self) -> int: ...
    @property
    def cover(self) -> float: ...
    @property
    def correct(self) -> float: ...
    @property
    def prior(self) -> float: ...
    @property
    def vote(self) -> int: ...

@final
class RulesetInspection:
    @property
    def default_class(self) -> int: ...
    @property
    def rules(self) -> list[RuleInspection]: ...
    @property
    def feature_use(self) -> list[int]: ...

@final
class ModelInspection:
    @property
    def kind(self) -> ModelKind: ...
    @property
    def class_names(self) -> list[str]: ...
    @property
    def feature_names(self) -> list[str]: ...
    @property
    def trees(self) -> list[TreeInspection]: ...
    @property
    def rulesets(self) -> list[RulesetInspection]: ...

@final
class Options:
    def __init__(self) -> None: ...
    @property
    def trials(self) -> int: ...
    @trials.setter
    def trials(self, value: SupportsIndex) -> None: ...
    subset_splits: bool
    winnow: bool
    global_pruning: bool
    probabilistic_thresholds: bool
    ignore_costs: bool
    minimum_cases: float
    confidence_factor: float
    sample_fraction: float
    @property
    def random_seed(self) -> int: ...
    @random_seed.setter
    def random_seed(self, value: SupportsIndex) -> None: ...
    ties: TieOrder

@final
class Predictions:
    def __len__(self) -> int: ...
    @property
    def class_names(self) -> list[str]: ...
    @property
    def class_indices(self) -> list[int]: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def confidences(self) -> list[float]: ...
    @property
    def scores(self) -> list[list[float]]: ...

@final
class Predictor:
    def predict_details(self, cases: str) -> Predictions: ...
    def predict_details_dense(
        self, values: NDArray[np.float64]
    ) -> Predictions:
        """Predict a dense matrix.

        Args:
            values: Dense feature matrix in case-by-attribute order.

        Returns:
            Predicted labels, confidences, and class scores for each input row.

        Raises:
            C50Error: If the model's schema has an implicit, ignored, label,
                date, time, or timestamp attribute, a class attribute, or a
                discrete attribute without explicit values, which the dense
                interface does not support. The number of columns does not
                matter.
        """

@final
class Model:
    @staticmethod
    def train(
        names: str,
        training_data: str,
        kind: ModelKind = ModelKind.TREE,
        options: Options = ...,
        costs: str = "",
        split_workers: SupportsIndex = 1,
    ) -> Model: ...
    @staticmethod
    def train_dense(
        names: str,
        values: NDArray[np.float64],
        class_indices: NDArray[np.integer[Any]],
        kind: ModelKind = ModelKind.TREE,
        options: Options = ...,
        costs: str = "",
        split_workers: SupportsIndex = 1,
        copy: bool = True,
    ) -> Model: ...
    @staticmethod
    def load(
        names: str,
        serialized_data: str,
        kind: ModelKind = ModelKind.TREE,
        costs: str = "",
        *,
        max_tree_depth: SupportsIndex | None = 1024,
    ) -> Model: ...
    @property
    def kind(self) -> ModelKind: ...
    @property
    def names_data(self) -> str: ...
    @property
    def serialized_data(self) -> str: ...
    @property
    def costs_data(self) -> str: ...
    @property
    def class_names(self) -> list[str]: ...
    def prepare_predictor(self) -> Predictor: ...
    def inspect(self) -> ModelInspection: ...
    def predict_details(self, cases: str) -> Predictions: ...
    def predict_details_dense(
        self, values: NDArray[np.float64]
    ) -> Predictions:
        """Predict a dense matrix.

        Args:
            values: Dense feature matrix in case-by-attribute order.

        Returns:
            Predicted labels, confidences, and class scores for each input row.

        Raises:
            C50Error: If the model's schema has an implicit, ignored, label,
                date, time, or timestamp attribute, a class attribute, or a
                discrete attribute without explicit values, which the dense
                interface does not support. The number of columns does not
                matter.
        """
    def attribute_usage(self, cases: str) -> list[int]: ...
    def attribute_usage_dense(self, values: NDArray[np.float64]) -> list[int]:
        """Count attribute usage for a dense matrix.

        Args:
            values: Dense feature matrix in case-by-attribute order.

        Returns:
            Per-attribute counts of cases that use the attribute in prediction.

        Raises:
            C50Error: If the model's schema has an implicit, ignored, label,
                date, time, or timestamp attribute, a class attribute, or a
                discrete attribute without explicit values, which the dense
                interface does not support. The number of columns does not
                matter.
        """
    def predict(self, cases: str) -> list[str]: ...
    def predict_scores(self, cases: str) -> list[list[float]]: ...

def train(
    names: str,
    training_data: str,
    kind: ModelKind = ModelKind.TREE,
    options: Options = ...,
    costs: str = "",
    split_workers: SupportsIndex = 1,
) -> Model: ...
def train_dense(
    names: str,
    values: NDArray[np.float64],
    class_indices: NDArray[np.integer[Any]],
    kind: ModelKind = ModelKind.TREE,
    options: Options = ...,
    costs: str = "",
    split_workers: SupportsIndex = 1,
    copy: bool = True,
) -> Model: ...
def load(
    names: str,
    serialized_data: str,
    kind: ModelKind = ModelKind.TREE,
    costs: str = "",
    *,
    max_tree_depth: SupportsIndex | None = 1024,
) -> Model: ...
def _count_index(value: object, name: str) -> int: ...
