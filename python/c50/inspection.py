"""Readable exports of owned native model-inspection snapshots."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import SupportsIndex

from ._c50 import (
    ConditionKind,
    ModelInspection,
    NodeKind,
    SplitCondition,
    _count_index,
)


def _depth_limit(max_depth: object) -> int | None:
    """Convert ``export_text``'s depth argument to an int or ``None``.

    The extension decides which objects a count argument accepts, as the
    :mod:`c50` documentation describes, so that every count argument follows
    one rule.

    Args:
        max_depth: Maximum displayed depth, or None for all levels.

    Returns:
        Validated depth limit, or None for unlimited depth.

    Raises:
        TypeError: If the argument is not ``None`` or a count.
        ValueError: If the argument is negative.
    """  # noqa: DOC503
    if max_depth is None:
        return None
    limit: int = _count_index(max_depth, "max_depth")
    if limit < 0:
        raise ValueError("max_depth must be nonnegative or None")
    return limit


def _names(supplied: Sequence[str] | None, native: list[str]) -> list[str]:
    names = native if supplied is None else list(supplied)
    if len(names) != len(native) or any(
        not isinstance(name, str) for name in names
    ):
        raise ValueError(
            "display names must be strings matching the schema length"
        )
    return names


def _condition_data(condition: SplitCondition) -> dict[str, object]:
    return {
        "feature": condition.feature,
        "kind": condition.kind.name.lower(),
        "cut": condition.cut,
        "values": condition.values,
        "includes_not_applicable": condition.includes_not_applicable,
    }


def export_json(
    snapshot: ModelInspection,
    *,
    feature_names: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
) -> str:
    """Export structural metadata as deterministic JSON, not a loadable model.

    Args:
        snapshot: Owned result of ``Model.inspect()``.
        feature_names: Optional display names in schema order.
        class_names: Optional display names in class-score order.

    Returns:
        Versioned JSON containing all nodes, branches, and structural
        statistics.

    Raises:
        ValueError: If supplied display names do not match the schema.
    """  # noqa: DOC502
    features = _names(feature_names, snapshot.feature_names)
    classes = _names(class_names, snapshot.class_names)
    trees = []
    for tree in snapshot.trees:
        nodes = []
        for node in tree.nodes:
            threshold = node.threshold
            nodes.append(
                {
                    "kind": node.kind.name.lower(),
                    "feature": node.feature,
                    "predicted_class": node.predicted_class,
                    "case_weight": node.case_weight,
                    "class_weights": node.class_weights,
                    "threshold": None
                    if threshold is None
                    else {
                        "cut": threshold.cut,
                        "lower": threshold.lower,
                        "midpoint": threshold.midpoint,
                        "upper": threshold.upper,
                    },
                    "branches": [
                        {
                            "child": branch.child,
                            "condition": _condition_data(branch.condition),
                        }
                        for branch in node.branches
                    ],
                }
            )
        trees.append(
            {
                "nodes": nodes,
                "leaf_count": tree.leaf_count,
                "supported_leaf_count": tree.supported_leaf_count,
                "depth": tree.depth,
                "supported_depth": tree.supported_depth,
                "feature_use": tree.feature_use,
            }
        )
    return (
        json.dumps(
            {
                "format_version": 1,
                "kind": snapshot.kind.name.lower(),
                "feature_names": features,
                "class_names": classes,
                "trees": trees,
                "rulesets": [
                    {
                        "default_class": ruleset.default_class,
                        "feature_use": ruleset.feature_use,
                        "rules": [
                            {
                                "predicted_class": rule.predicted_class,
                                "cover": rule.cover,
                                "correct": rule.correct,
                                "prior": rule.prior,
                                "vote": rule.vote,
                                "conditions": [
                                    _condition_data(test)
                                    for test in rule.conditions
                                ],
                            }
                            for rule in ruleset.rules
                        ],
                    }
                    for ruleset in snapshot.rulesets
                ],
            },
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    )


# The context under which `_single` computes. A caller's context can limit the
# exponent range, trap inexact results, or clamp, and the arithmetic would then
# fail or change the digits. Every setting is explicit, so that neither the
# caller's context nor ``decimal.DefaultContext`` reaches it. The precision
# holds every digit of a binary32 value.
_RENDER_CONTEXT = Context(
    prec=200,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[],
)


def _single(value: float) -> str:
    """Return the shortest text that reads back as the same float32 value.

    C5.0 stores thresholds in single precision, so printing the widened double
    would show digits that the model does not hold.

    Args:
        value: Value to convert or inspect.

    Returns:
        Decimal representation for a single-precision round trip.
    """
    bits = struct.pack("f", value)
    stored = struct.unpack("f", bits)[0]
    if not math.isfinite(stored):
        return str(stored)

    # Decimal neighbors at a given precision can straddle an asymmetric
    # binary32 rounding interval. The nearest decimal alone may miss a shorter
    # spelling that still reads back to the stored value.
    with localcontext(_RENDER_CONTEXT):
        exact = Decimal.from_float(stored)
        exponent = exact.adjusted()
        for digits in range(1, 10):
            shift = exponent - digits + 1
            nearest = exact.scaleb(-shift).to_integral_value(
                rounding=ROUND_HALF_EVEN
            )
            matches: list[tuple[Decimal, int, str]] = []
            for offset in (-1, 0, 1):
                candidate = (nearest + offset).scaleb(shift)
                text = format(candidate.normalize(), "g").lower()
                try:
                    same = struct.pack("f", float(text)) == bits
                except OverflowError:
                    same = False
                if same:
                    matches.append((abs(candidate - exact), len(text), text))
            if matches:
                return min(matches)[2]

    # Nine significant digits identify every finite binary32 value.
    return f"{stored:.9g}"


def _lift(cover: float, correct: float, prior: float) -> str:
    """Return a rule's lift as C5.0 serializes it, to six significant digits.

    The model stores lift rather than the prior, which the loader derives from
    it, so lift is the quantity that the model holds.

    Args:
        cover: Total training weight covered by the rule.
        correct: Training weight correctly covered by the rule.
        prior: Prior probability of the predicted class.

    Returns:
        Formatted lift for use in the rule description.
    """
    return f"{(correct + 1) / ((cover + 2) * prior):.6g}"


def _condition_text(condition: SplitCondition, names: list[str]) -> str:
    feature = repr(names[condition.feature])
    if condition.kind == ConditionKind.NOT_APPLICABLE:
        return f"{feature} is N/A"
    if condition.kind == ConditionKind.EQUALS:
        return f"{feature} == {condition.values[0]!r}"
    if condition.kind == ConditionKind.IN_SUBSET:
        values = [repr(value) for value in condition.values]
        if condition.includes_not_applicable:
            values.insert(0, "N/A")
        return f"{feature} in {{{', '.join(values)}}}"
    comparison = "<=" if condition.kind == ConditionKind.LESS_EQUAL else ">"
    return f"{feature} {comparison} {_single(condition.cut)}"


def export_text(
    snapshot: ModelInspection,
    *,
    feature_names: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
    max_depth: SupportsIndex | None = None,
    include_empty: bool = True,
) -> str:
    """Render an inspected tree, ruleset, or ensemble as text.

    The rendering does not parse serialized text.

    Args:
        snapshot: Owned result of ``Model.inspect()``.
        feature_names: Optional display names in schema order.
        class_names: Optional display names in class-score order.
        max_depth: Maximum displayed edge depth, or ``None`` for all nodes.
        include_empty: Whether to display leaves with zero training support.

    Returns:
        Deterministic text with conditions, stored classes, and weighted
        support. Soft-threshold bounds are reported at their split nodes.

    Raises:
        ValueError: If display names are invalid or the depth limit is
            negative.
        TypeError: If the depth limit is neither ``None`` nor a count, as the
            :mod:`c50` documentation defines it.
    """  # noqa: DOC502
    features = _names(feature_names, snapshot.feature_names)
    classes = _names(class_names, snapshot.class_names)
    limit = _depth_limit(max_depth)
    lines = []
    for number, tree in enumerate(snapshot.trees):
        nodes = tree.nodes
        lines.append(
            f"tree {number}: {len(nodes)} nodes, "
            f"{tree.supported_leaf_count} supported leaves, "
            f"{tree.leaf_count - tree.supported_leaf_count} empty leaves, "
            f"depth {tree.depth}"
        )
        pending = [(0, 0, "")]
        while pending:
            index, depth, condition = pending.pop()
            node = nodes[index]
            if (
                not include_empty
                and node.kind == NodeKind.LEAF
                and node.case_weight == 0
            ):
                continue
            prefix = "  " * depth + (condition + " -> " if condition else "")
            description = (
                f"[{index}] class={classes[node.predicted_class]!r}, "
                f"support={node.case_weight:g}"
            )
            if node.threshold is not None:
                t = node.threshold
                if t.lower != t.upper:
                    description += (
                        f", soft=({_single(t.lower)}, {_single(t.midpoint)}, "
                        f"{_single(t.upper)})"
                    )
            lines.append(prefix + description)
            if limit is not None and depth >= limit:
                if node.branches:
                    lines.append("  " * (depth + 1) + "... children omitted")
                continue
            for branch in reversed(node.branches):
                pending.append(
                    (
                        branch.child,
                        depth + 1,
                        _condition_text(branch.condition, features),
                    )
                )
    for number, ruleset in enumerate(snapshot.rulesets):
        lines.append(
            f"ruleset {number}: {len(ruleset.rules)} rules, "
            f"default={classes[ruleset.default_class]!r}"
        )
        for index, rule in enumerate(ruleset.rules):
            conditions = (
                " and ".join(
                    _condition_text(test, features) for test in rule.conditions
                )
                or "always"
            )
            lines.append(
                f"  rule {index}: {conditions} -> "
                f"{classes[rule.predicted_class]!r} "
                f"(cover={rule.cover:g}, correct={rule.correct:g}, "
                f"lift={_lift(rule.cover, rule.correct, rule.prior)}, "
                f"vote={rule.vote}/1000)"
            )
    return "\n".join(lines) + "\n"
