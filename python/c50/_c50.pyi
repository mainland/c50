import enum
from typing import Any, SupportsIndex, final

import numpy as np
from numpy.typing import NDArray

class C50Error(RuntimeError): ...

class ModelKind(enum.IntEnum):
    """Serialized classifier representations supported by C5.0."""

    TREE = 0
    """A decision tree or boosted tree ensemble."""
    RULES = 1
    """A ruleset or boosted ruleset ensemble."""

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
    ) -> Model: ...
    @staticmethod
    def load(
        names: str,
        serialized_data: str,
        kind: ModelKind = ModelKind.TREE,
        costs: str = "",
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
            ValueError: If the array is not two-dimensional, has the wrong
                number of columns, or holds a value that is out of range for
                its feature, or if ``not_applicable`` does not have a bool
                dtype or the shape of ``values``.
            C50Error: If the model's schema has an implicit, ignored, label,
                date, time, or timestamp attribute, a class attribute, or a
                discrete attribute without explicit values, which the dense
                interface does not support. The number of columns does not
                matter.
            MemoryError: If memory is exhausted.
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
) -> Model: ...
def load(
    names: str,
    serialized_data: str,
    kind: ModelKind = ModelKind.TREE,
    costs: str = "",
) -> Model: ...

_MAX_SPLIT_WORKERS: int
_MAX_TRIALS: int
_SEED_COUNT: int
