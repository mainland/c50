"""Python interface to the C5.0 GPL core."""

from ._c50 import (
    C50Error,
    Model,
    ModelKind,
    Options,
    Predictions,
    load,
    train,
    train_dense,
)

# Version of the state that ``Model`` pickles. Increase it when the state
# changes, and keep ``_restore_model`` loading every earlier version.
_MODEL_PICKLE_VERSION = 1


def _restore_model(
    version: int, kind: str, names: str, serialized: str, costs: str
) -> Model:
    """Rebuild a pickled ``Model`` from its serialized text.

    Pickles name this function, not ``c50._c50``, so that they do not depend on
    the extension module's layout or on the enumerations.

    Args:
        version: The pickle format version.
        kind: ``"tree"`` or ``"rules"``.
        names: The retained names-file contents.
        serialized: The retained tree or rules-file contents.
        costs: The retained costs-file contents, or an empty string.

    Returns:
        The reconstructed model.

    Raises:
        ValueError: If the version or kind is unknown, or the text is not a
            valid classifier.
        TypeError: If an element has the wrong type.
    """
    if type(version) is not int:
        raise TypeError("model pickle version must be an integer")
    if version != _MODEL_PICKLE_VERSION:
        raise ValueError(
            f"unsupported model pickle version {version}; "
            f"this version of c50 reads version {_MODEL_PICKLE_VERSION}"
        )
    for name, value in (
        ("kind", kind),
        ("names", names),
        ("serialized model", serialized),
        ("costs", costs),
    ):
        if not isinstance(value, str):
            raise TypeError(f"model pickle {name} must be a string")
    if kind == "tree":
        model_kind = ModelKind.TREE
    elif kind == "rules":
        model_kind = ModelKind.RULES
    else:
        raise ValueError(f"unknown model pickle kind {kind!r}")
    return load(names, serialized, model_kind, costs)


_ENUMERATIONS: dict[str, type[ModelKind]] = {
    enumeration.__name__: enumeration for enumeration in (ModelKind,)
}


def _restore_enum(type_name: str, member: str) -> ModelKind:
    """Return an enumeration member from its type name and member name.

    Pickles of the enumerations name this function, not ``c50._c50``, and
    identify the member by name, so that they do not depend on the extension
    module's layout or on the integer values of the members. Unpickling returns
    the member itself.

    Args:
        type_name: ``"ModelKind"``.
        member: The name of a member of that enumeration.

    Returns:
        The member.

    Raises:
        ValueError: If the enumeration or the member is unknown.
        TypeError: If an argument is not a string.
    """
    # The annotations describe valid arguments, and a pickle may hold others.
    supplied: tuple[object, object] = (type_name, member)
    if not all(isinstance(name, str) for name in supplied):
        raise TypeError("enumeration pickle names must be strings")
    enumeration = _ENUMERATIONS.get(type_name)
    if enumeration is None:
        raise ValueError(f"unknown enumeration {type_name!r} in pickle")
    try:
        return enumeration.__members__[member]
    except KeyError:
        raise ValueError(
            f"{type_name} has no member {member!r}; the pickle comes from a "
            "different version of c50"
        ) from None


__all__ = [
    "C50Error",
    "Model",
    "ModelKind",
    "Options",
    "Predictions",
    "load",
    "train",
    "train_dense",
]
