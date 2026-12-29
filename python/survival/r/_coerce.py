"""Input coercion, option normalisation, and small shared numeric helpers."""

from __future__ import annotations

import math
import numbers
import os
import struct
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import compress
from operator import index
from typing import Any, cast

import numpy as np

from .. import _survival as _core
from .._factor import Factor
from ._types import _MISSING

_SURV_TYPES = ("right", "left", "interval", "counting", "interval2", "mstate")
_SURV_RESPONSE_TYPES = (*_SURV_TYPES[:-1], "mright", "mcounting")
_PACKAGE_PREFIX = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_NA_REAL = struct.unpack("=d", struct.pack("=Q", 0x7FF80000000007A2))[0]
_MASKED_FLOAT_WARNING = "Warning: converting a masked element to nan."


def _asarray_with_na(values: Any) -> np.ndarray:
    """An ndarray that keeps masked entries missing at native boundaries.

    ``np.asarray`` discards a masked array's mask and exposes its backing values.
    Ordinary arrays keep its no-copy path; masked entries become R's NA payload
    without changing the original data or mask. Nonnumeric arrays retain an
    object dtype so the caller can still validate or convert them.
    """
    if isinstance(values, np.ma.MaskedArray):
        if np.ma.is_masked(values):
            dtype = np.float64 if values.dtype.kind in "biuf" else object
            return np.ma.filled(values.astype(dtype, copy=False), _NA_REAL)
    elif isinstance(values, list | tuple) and any(
        isinstance(value, np.ma.MaskedArray) for value in values
    ):
        # A sequence of masked rows also loses its masks under np.asarray.
        values = [_asarray_with_na(value) for value in values]
    return np.asarray(values)


def _numeric_design_matrix(
    x: Any, n: int, *, vector: bool = False, empty: bool = False, invalid: str = "Invalid X matrix"
) -> np.ndarray:
    """Prepared numeric columns without per-row lists at the native boundary."""
    if isinstance(x, Mapping):
        values = (
            np.column_stack([_asarray_with_na(column) for column in x.values()])
            if x
            else np.empty((n, 0))
        )
    else:
        values = x.to_numpy() if hasattr(x, "to_numpy") else x
    matrix = _asarray_with_na(values)
    if matrix.ndim == 1 and matrix.size == 0 and empty:
        matrix = np.empty((n, 0))
    elif matrix.ndim == 1 and vector:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(invalid)
    if matrix.shape[0] != n:
        raise ValueError("x and y have different numbers of rows")
    if matrix.dtype.kind not in "biuf":
        raise TypeError("x must be a numeric matrix")
    return matrix.astype(np.float64, copy=False)


def _coerce_mapping_rows(values: Mapping[Any, Any], name: str) -> list[list[Any]]:
    keys = tuple(values)
    if not keys:
        return []

    columns: list[list[Any]] = []
    row_count: int | None = None
    for key in keys:
        column = _coerce_array_like(values[key], f"{name}[{key!r}]")
        if column and isinstance(column[0], list | tuple):
            raise ValueError(f"{name} columns must be one-dimensional")
        if row_count is None:
            row_count = len(column)
        elif len(column) != row_count:
            raise ValueError(f"{name} columns must have the same length")
        columns.append(column)

    n_rows = row_count or 0
    return [[column[row_idx] for column in columns] for row_idx in range(n_rows)]


def _coerce_array_like(values: Any, name: str) -> list[Any]:
    if values is None:
        raise ValueError(f"{name} is required")
    if isinstance(values, Mapping):
        return _coerce_mapping_rows(values, name)
    if isinstance(values, _core.TcutResult):
        return list(values.values)
    if hasattr(values, "to_list"):
        values = values.to_list()
    elif hasattr(values, "to_numpy"):
        values = values.to_numpy().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()

    if isinstance(values, str | bytes):
        raise TypeError(f"{name} must be array-like, not a string")

    try:
        result = list(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be array-like") from exc

    return result


class _RFactorVector(Sequence[Any]):
    """Iterable factor values that carry their level metadata."""

    def __init__(self, values: Any, levels: Any, ordered: bool = False, contrast: Any = None):
        self._values = tuple(values)
        self.categories = tuple(levels)
        self.ordered = bool(ordered)
        self.contrast = contrast

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, item: int | slice) -> Any:
        return self._values[item]


def _curve_matrix(values: list[float] | list[list[float]]) -> list[list[float]]:
    """View homogeneous curve columns as a matrix, wrapping a vector as one column.

    Result containers declare either a vector or a matrix. The first row chooses
    that shape; no matrix copy is needed at the native read-only boundary.
    """
    if values and isinstance(values[0], list):
        return cast(list[list[float]], values)
    return [[value] for value in cast(list[float], values)]


def _r_factor(
    values: Any, levels: Any, ordered: bool = False, contrast: Any = None
) -> _RFactorVector:
    return _RFactorVector(values, levels, ordered, contrast)


def _materialize_1d(values: Any, name: str) -> list[Any]:
    result = _coerce_array_like(values, name)
    if result and isinstance(result[0], list | tuple):
        raise ValueError(f"{name} must be one-dimensional")
    return result


_PLAIN_SCALARS = frozenset({float, int, str, bool, type(None)})
# Exact Python types (compared with ``type(value)``, so ``bool`` is not an ``int``)
# whose values a fast path may convert or compare without a call per value.
_PLAIN_REALS = frozenset({float, int})
_PLAIN_REALS_OR_BOOL = _PLAIN_REALS | {bool}
_PLAIN_REALS_BOOL_OR_NONE = _PLAIN_REALS_OR_BOOL | {type(None)}
# Integers up to this magnitude are exact as doubles.
_EXACT_INTEGER = 2**53


def _materialize_labels(values: Any, name: str) -> list[Any]:
    result = _coerce_array_like(values, name)
    types = set(map(type, result))
    if not types <= _PLAIN_SCALARS and any(issubclass(kind, list) for kind in types):
        raise ValueError(f"{name} must be one-dimensional")
    return result


def _missing_flags(values: Sequence[Any]) -> list[bool]:
    """:func:`_is_missing_value` of each value, without a call per value for plain
    Python numbers, strings and ``None``."""

    if set(map(type, values)) <= _PLAIN_SCALARS:
        return [value is None or value != value for value in values]
    return [_is_missing_value(value) for value in values]


def _float_vector(values: Any, name: str) -> list[float]:
    return [float(value) for value in _materialize_1d(values, name)]


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _start_time_value(start_time: Any | None, *, allow_infinite: bool = False) -> float | None:
    """The ``start.time`` argument: one number, finite unless a method opts in."""

    if start_time is None:
        return None
    if isinstance(start_time, bool | str):
        raise ValueError("start.time must be a single numeric value")
    try:
        value = float(start_time)
    except (TypeError, ValueError) as exc:
        raise ValueError("start.time must be a single numeric value") from exc
    if math.isnan(value) or (not allow_infinite and not math.isfinite(value)):
        raise ValueError("start.time must be a single numeric value")
    return value


def _int_vector(values: Any, name: str) -> list[int]:
    return [int(value) for value in _materialize_1d(values, name)]


def _integer_scalar(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(numeric)


def _mstate_categories(values: Any) -> Any | None:
    return _categories(values)


def _r_factor_levels(values: Sequence[Any]) -> list[Any]:
    """The levels ``as.factor`` gives ``values``: R factor levels when present, else sorted."""

    categories = _mstate_categories(values)
    present = {value for value in set(values) if not _is_missing_value(value)}
    if categories is not None:
        return [level for level in _materialize_1d(categories, "levels") if level in present]
    try:
        return sorted(present)
    except TypeError:
        return sorted(present, key=str)


def _optional_float_vector(values: Any | None, name: str, n: int) -> list[float] | None:
    if values is None:
        return None
    result = _float_vector(values, name)
    if len(result) != n:
        raise ValueError(f"{name} must have length {n}")
    return result


def _quantile_vector(values: Any, name: str) -> list[float]:
    try:
        return [float(values)]
    except (TypeError, ValueError):
        return _float_vector(values, name)


_DEFAULT_NA_ACTION = "na.omit"


def _normalize_na_action(na_action: str | None) -> str:
    """``"fail"``, ``"omit"``, ``"exclude"`` or ``"pass"`` for an R na.action name;
    ``None`` is R's ``na.action = NULL``, which applies none.  ``exclude`` drops rows
    exactly as ``omit`` does; ``naresid``/``napredict`` pad them back as ``NA``."""

    if na_action is None:
        return "pass"
    if not isinstance(na_action, str):
        raise TypeError("na_action must be a string or None")
    action = na_action.strip().lower().replace(".", "_")
    aliases = {
        "fail": "fail",
        "na_fail": "fail",
        "omit": "omit",
        "na_omit": "omit",
        "exclude": "exclude",
        "na_exclude": "exclude",
        "pass": "pass",
        "na_pass": "pass",
    }
    try:
        return aliases[action]
    except KeyError as exc:
        raise ValueError(
            "na_action must be 'fail', 'omit', 'pass', 'na.fail', "
            "'na.omit', 'na.exclude', or 'na.pass'"
        ) from exc


def _is_missing_value(value: Any) -> bool:
    # Exact Python scalars first: a float is missing only as NaN, and an int, a string or
    # a bool never is. Subclasses and numpy scalars take the general test below.
    value_type = type(value)
    if value_type is float:
        return value != value
    if value_type is int or value_type is str or value_type is bool:
        return False
    if value is None or value_type.__name__ in {"NAType", "NaTType"}:
        return True
    if isinstance(value, np.ma.MaskedArray) and value.size == 1 and np.ma.is_masked(value):
        return True
    try:
        return bool(value != value)
    except Exception:
        return False


def _float_or_nan(value: Any) -> float:
    """``float(value)``, with NaN for a missing value (R's ``NA``)."""

    if isinstance(value, np.ma.MaskedArray) and value.size == 1 and np.ma.is_masked(value):
        return _NA_REAL
    if _is_missing_value(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return _NA_REAL
    return float(value)


def _floats_or_nan(values: Sequence[Any], *, _masked_warning_guard: bool = True) -> list[float]:
    """:func:`_float_or_nan` of each value, as fast as ``float`` when none is missing."""

    if type(values) is np.ndarray and values.dtype.kind in "biuf":
        return values.astype(np.float64, copy=False).tolist()
    if isinstance(values, np.ma.MaskedArray):
        values = values.tolist()
    if not _masked_warning_guard:
        try:
            return list(map(float, values))
        except TypeError:
            return list(map(_float_or_nan, values))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=r"^Warning: converting a masked element to nan\.$",
            category=UserWarning,
        )
        try:
            return list(map(float, values))
        except TypeError:
            return list(map(_float_or_nan, values))
        except UserWarning as warning:
            if str(warning) != _MASKED_FLOAT_WARNING:
                raise
            return list(map(_float_or_nan, values))


def _row_has_missing(value: Any) -> bool:
    value_type = type(value)
    if value is None:
        return True
    if value_type is float:
        return math.isnan(value)
    if value_type is int or value_type is bool or value_type is str:
        return False
    if isinstance(value, list | tuple) or isinstance(value, np.ndarray) and value.ndim > 0:
        return any(_row_has_missing(item) for item in value)
    return _is_missing_value(value)


def _numeric_ndarray(values: Any, *, ndim: int = 1, preserve_na: bool = False) -> np.ndarray | None:
    """*values* as an array of *ndim* dimensions (one by default), from a plain ndarray or column
    whose dtype kind is logical, integer or double, else ``None``.

    Masked arrays, object, string, datetime and nullable extension columns (which
    ``to_numpy`` turns into object arrays) and factor-like columns get ``None``: they keep
    the per-element paths that know masks, ``None``, ``pd.NA``, ``NaT`` and declared levels
    (datetime columns can get their ``NaT`` flags from :func:`_datetime_missing_mask`).
    With ``preserve_na``, extensions that can distinguish nulls from numerical NaN
    retain R's NA payload at their null positions.
    """

    null_mask = None
    if isinstance(values, np.ndarray):
        if isinstance(values, np.ma.MaskedArray):
            return None
        array = values
    elif hasattr(values, "to_numpy") and hasattr(values, "dtype"):
        if _categories(values) is not None:
            return None
        if preserve_na and not isinstance(values.dtype, np.dtype):
            null_count = getattr(values, "null_count", None)
            if callable(null_count):
                if null_count():
                    return None
            elif hasattr(values, "isna"):
                null_mask = np.asarray(values.isna(), dtype=bool)
            else:
                return None
        array = values.to_numpy()
        if not isinstance(array, np.ndarray):
            return None
    else:
        return None
    if array.ndim != ndim or array.dtype.kind not in "biuf":
        return None
    if null_mask is not None and null_mask.any():
        array = array.astype(np.float64, copy=True)
        array[null_mask] = _NA_REAL
    return array


def _datetime_missing_mask(values: Any) -> Any | None:
    """``NaT`` flags of a one-dimensional datetime or timedelta array, Series or Index,
    else ``None``.

    ``NaT`` is the only missing value these dtypes hold, so the flags equal the
    per-element scan, which would first build a ``Timestamp`` for every row.
    """

    kind = getattr(getattr(values, "dtype", None), "kind", None)
    if kind not in ("M", "m") or getattr(values, "ndim", None) != 1:
        return None
    if isinstance(values, np.ma.MaskedArray):
        return None
    return values.isna() if hasattr(values, "isna") else np.isnat(values)


def _missing_row_indices(columns: list[tuple[str, Any]], n: int) -> set[int]:
    from ._surv import Surv, Surv2, _missing_rows

    missing: set[int] = set()
    for name, values in columns:
        if isinstance(values, Surv | Surv2):
            # A survival object (a stored response) is one column, missing where
            # is.na() is.
            if len(values) != n:
                raise ValueError(f"{name} must have length {n}")
            missing.update(np.flatnonzero(_missing_rows(values)).tolist())
            continue
        nat = _datetime_missing_mask(values)
        if nat is not None:
            if len(values) != n:
                raise ValueError(f"{name} must have length {n}")
            missing.update(np.flatnonzero(np.asarray(nat)).tolist())
            continue
        array = _numeric_ndarray(values)
        if array is None:
            array = _numeric_ndarray(values, ndim=2)
        if array is not None:
            if len(array) != n:
                raise ValueError(f"{name} must have length {n}")
            if array.dtype.kind == "f":
                mask = np.isnan(array)
                if array.ndim == 2:
                    mask = mask.any(axis=1)
                missing.update(np.flatnonzero(mask).tolist())
            continue
        materialized = _coerce_array_like(values, name)
        if len(materialized) != n:
            raise ValueError(f"{name} must have length {n}")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r"^Warning: converting a masked element to nan\.$",
                category=UserWarning,
            )
            try:
                missing.update(compress(range(n), map(math.isnan, materialized)))
            except (TypeError, OverflowError):
                types = set(map(type, materialized))
                if not types <= {str, int, bool}:
                    missing.update(
                        idx for idx, value in enumerate(materialized) if _row_has_missing(value)
                    )
            except UserWarning as warning:
                if str(warning) != _MASKED_FLOAT_WARNING:
                    raise
                missing.update(
                    idx for idx, value in enumerate(materialized) if _row_has_missing(value)
                )
    return missing


def _keep_rows_after_na_action(
    missing: set[int],
    n: int,
    na_action: str | None,
    context: str,
) -> list[int] | None:
    action = _normalize_na_action(na_action)
    if action == "pass" or not missing:
        return None
    if action == "fail":
        raise ValueError(f"missing values in {context}")
    return [idx for idx in range(n) if idx not in missing]


def _warn_outside_package(message: str, category: type[Warning] = UserWarning) -> None:
    """``warnings.warn(message, category)`` reported at the first caller outside this
    package.

    Shared helpers run at a different depth under each public function, so no fixed
    ``stacklevel`` fits them all (``skip_file_prefixes`` needs Python 3.12).
    """

    frame = sys._getframe(1)
    level = 2
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_PACKAGE_PREFIX):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)


def _is_bool_like(value: Any) -> bool:
    value_type = type(value)
    return isinstance(value, bool) or (
        value_type.__module__ == "numpy" and value_type.__name__ in {"bool", "bool_"}
    )


class _RTermSubscript(list[Any]):
    """An R terms vector retaining its type when NA values cross Python."""

    def __init__(self, values: Any, kind: str, levels: Any = None):
        super().__init__(values)
        self.kind = kind
        self.categories = levels


def _r_term_subscript(values: Any, kind: str, levels: Any = None) -> _RTermSubscript:
    return _RTermSubscript(values, kind, levels)


def _term_subscript(terms: Any) -> tuple[list[Any], str]:
    if isinstance(terms, _RTermSubscript):
        return list(terms), terms.kind
    if _categories(terms) is not None:
        return _materialize_1d(terms, "terms"), "factor"
    if getattr(terms, "ndim", None) == 0 and hasattr(terms, "item"):
        terms = terms.item()
    values = (
        [terms]
        if isinstance(terms, str | numbers.Number) or _is_bool_like(terms)
        else _materialize_1d(terms, "terms")
    )
    if any(isinstance(value, str) for value in values):
        kind = "character"
    elif all(_is_bool_like(value) or value is None for value in values):
        kind = "logical"
    elif all(isinstance(value, numbers.Real) or _is_missing_value(value) for value in values):
        kind = "double"
    else:
        raise TypeError("terms must contain names, numeric indices or logical values")
    return values, kind


def _term_subscript_name(value: Any) -> str | None:
    if _is_missing_value(value):
        return None
    if _is_bool_like(value):
        return "TRUE" if value else "FALSE"
    if isinstance(value, numbers.Real):
        return _r_format_number(float(value))
    return str(value)


def _matrix_term_selection(
    terms: Any, names: Sequence[str], *, warn_overflow: bool = True, warning_repeats: int = 1
) -> list[int | None] | None:
    """R's matrix column subscript used by predict.survreg, retaining NA columns."""
    if terms is None:
        return None
    values, kind = _term_subscript(terms)
    if kind == "NULL":
        return None
    if kind == "factor":
        levels = _categories(terms) or []
        values = [None if _is_missing_value(value) else levels.index(value) + 1 for value in values]
        kind = "integer"
    if kind == "character":
        lookup = {name: i for i, name in reversed(list(enumerate(names)))}
        requested = [_term_subscript_name(value) for value in values]
        if any(value not in lookup for value in requested):
            raise ValueError("subscript out of bounds")
        return [lookup[value] for value in requested if value is not None]
    if kind == "logical":
        if len(values) > len(names):
            raise ValueError("(subscript) logical subscript too long")
        if not values:
            return []
        selected: list[int | None] = []
        for i in range(len(names)):
            value = values[i % len(values)]
            if _is_missing_value(value):
                selected.append(None)
            elif value:
                selected.append(i)
        return selected
    if kind not in {"integer", "double"}:
        raise TypeError(f"invalid subscript type '{kind}'")
    indices: list[int | None] = []
    overflow = False
    for value in values:
        if value is None or _is_missing_value(value):
            indices.append(None)
        else:
            numeric = float(value)
            if not math.isfinite(numeric) or numeric >= 2147483648 or numeric <= -2147483648:
                overflow = True
                indices.append(None)
            else:
                indices.append(math.trunc(numeric))
    if overflow and warn_overflow:
        _warn_outside_package("NAs introduced by coercion to integer range", UserWarning)
    if any(value is not None and value < 0 for value in indices):
        if any(value is None or value > 0 for value in indices):
            raise ValueError("only 0's may be mixed with negative subscripts")
        excluded = {-value - 1 for value in indices if value is not None and value < 0}
        return [i for i in range(len(names)) if i not in excluded]
    if any(value is not None and value > len(names) for value in indices):
        raise ValueError("subscript out of bounds")
    if overflow and warn_overflow:
        for _ in range(warning_repeats - 1):
            _warn_outside_package("NAs introduced by coercion to integer range", UserWarning)
    return [
        None if value is None else value - 1 for value in indices if value is None or value != 0
    ]


def _subset_indices(subset: Any, n: int) -> list[int]:
    values = _materialize_1d(subset, "subset")
    if values and all(_is_bool_like(value) for value in values):
        if len(values) != n:
            raise ValueError("subset mask must have the same length as the Surv response")
        indices = [idx for idx, value in enumerate(values) if bool(value)]
    else:
        indices = []
        for value in values:
            try:
                idx = index(value)
            except TypeError as exc:
                raise TypeError("subset must contain booleans or integer row indices") from exc
            if idx < 0 or idx >= n:
                raise ValueError("subset row indices must be between 0 and n - 1")
            indices.append(idx)

    if not indices:
        raise ValueError("subset selects no rows")
    return indices


def _rows_of(source: Any, kept: list[Any]) -> Any:
    """``source[rows]`` from the values at the kept rows, with what R's ``[`` methods
    keep: a factor's levels, and a ``tcut``'s cutpoints and labels (``[.tcut``)."""

    if isinstance(source, _core.TcutResult):
        return _core.tcut(kept, list(source.cutpoints), list(source.labels), 1.0)
    categories = _mstate_categories(source)
    return (
        kept
        if categories is None
        else _RFactorVector(
            kept,
            categories,
            ordered=bool(
                getattr(
                    source, "ordered", getattr(getattr(source, "dtype", None), "ordered", False)
                )
            ),
            contrast=getattr(source, "contrast", None),
        )
    )


def _select_rows(values: Any, rows: Sequence[int]) -> Any:
    """``values[rows]`` as a list, keeping a factor's levels as R's ``[.factor`` does, and
    a ``Surv`` or ``Surv2`` object whole."""

    from ._surv import Surv, Surv2, _subset_surv

    if isinstance(values, Surv | Surv2):
        return _subset_surv(values, list(rows))
    # The factor classes' own __getitem__ is Python code; their storage's is not.
    if type(values) is _RFactorVector:
        getter = values._values.__getitem__
    elif type(values) is Factor:
        getter = list.__getitem__.__get__(values)
    else:
        getter = values.__getitem__
    selected = list(map(getter, rows))
    categories = _categories(values)
    if categories is None:
        return selected
    ordered = getattr(values, "ordered", getattr(getattr(values, "dtype", None), "ordered", False))
    return Factor(selected, categories, bool(ordered))


def _subset_sequence(values: Any, indices: list[int], name: str) -> Any:
    from ._surv import Surv, Surv2, _subset_surv

    if isinstance(values, Surv | Surv2):
        if indices and max(indices) >= len(values):
            raise ValueError(f"{name} must have enough rows for subset")
        return _subset_surv(values, indices)
    materialized = _coerce_array_like(values, name)
    if indices and max(indices) >= len(materialized):
        raise ValueError(f"{name} must have enough rows for subset")
    return _rows_of(values, [None if idx < 0 else materialized[idx] for idx in indices])


def _subset_optional_sequence(
    values: Any | None,
    indices: list[int],
    name: str,
) -> list[Any] | None:
    if values is None:
        return None
    return _subset_sequence(values, indices, name)


def _as_rows(values: Any, name: str) -> list[list[float]]:
    return _as_matrix_rows(values, name, allow_empty_columns=False)


def _matrix_input_column_names(values: Any) -> tuple[str, ...] | None:
    if isinstance(values, Mapping):
        return tuple(str(key) for key in values) or None
    columns = getattr(values, "columns", None)
    if columns is None:
        return None
    try:
        names = tuple(str(column) for column in columns)
    except TypeError:
        return None
    return names or None


def _as_matrix_rows(
    values: Any,
    name: str,
    *,
    allow_empty_columns: bool,
    convert: Callable[[Any], float] = float,
) -> list[list[float]]:
    rows = _coerce_array_like(values, name)
    if not rows:
        raise ValueError(f"{name} must not be empty")
    if not isinstance(rows[0], list | tuple):
        return [[convert(value)] for value in rows]

    width = len(rows[0])
    if width == 0 and not allow_empty_columns:
        raise ValueError(f"{name} must have at least one column")
    matrix = [[convert(value) for value in row] for row in rows]
    if any(len(row) != width for row in matrix):
        raise ValueError(f"{name} must be rectangular")
    return matrix


def _label_levels(values: Sequence[Any], name: str) -> tuple[Any, ...]:
    labels: dict[Any, None] = {}
    for value in values:
        try:
            labels.setdefault(value, None)
        except TypeError as exc:
            raise TypeError(f"{name} contains unhashable labels") from exc
    return tuple(labels)


def _encode_labels(values: Sequence[Any], name: str) -> list[int]:
    """Zero-based codes in order of first appearance (the codes of ``_label_levels``),
    found in one pass over ``values``."""

    codes: dict[Any, int] = {}
    try:
        return [codes.setdefault(value, len(codes)) for value in values]
    except TypeError as exc:
        raise TypeError(f"{name} contains unhashable labels") from exc


_GROUP_NAN = object()


def _rowsum_groups(
    source: Any,
    n: int,
    message: str = "Wrong length for 'collapse'",
    *,
    levels: Sequence[Any] | None = None,
) -> tuple[list[int], list[str | None]]:
    """R rowsum groups: observed factor levels, else sorted values, then NaN/NA."""
    values = _materialize_labels(source, "collapse")
    if len(values) != n:
        raise ValueError(message)
    declared = _categories(source) if levels is None else levels
    if declared is None and values and set(map(type, values)) == {int}:
        # Plain integer labels (cluster or id codes): numpy's sorted unique values
        # are the ascending order below, and ``str`` is their ``as.character``.
        labels = np.asarray(values)
        if labels.dtype.kind in "iu":
            distinct, inverse = np.unique(labels, return_inverse=True)
            return inverse.tolist(), [str(value) for value in distinct.tolist()]
    unique = _label_levels(values, "collapse")
    keys = {
        value: _GROUP_NAN
        if declared is None and isinstance(value, float) and math.isnan(value)
        else None
        if _is_missing_value(value)
        else value
        for value in unique
    }
    present = set(keys.values())
    ordinary = present - {None, _GROUP_NAN}
    if declared is None:
        order = sorted(ordinary, key=lambda value: (isinstance(value, str), value))
    else:
        order = [value for value in declared if value in ordinary]
        if len(order) != len(ordinary):
            raise ValueError("collapse contains values outside its declared factor levels")
    if _GROUP_NAN in present:
        order.append(_GROUP_NAN)
    if None in present:
        order.append(None)
    if _GROUP_NAN in present or None in present:
        _warn_outside_package("missing values for 'group'", RuntimeWarning)
    position = {value: code for code, value in enumerate(order)}
    codes = [position[keys[value]] for value in values]
    names = [
        None if value is None else "NaN" if value is _GROUP_NAN else _as_character(value)
        for value in order
    ]
    return codes, names


def _cox_tie_method(method: str | None, ties: str | None) -> str:
    choices = ("efron", "breslow", "exact")
    message = "coxph ties must be 'efron', 'breslow', or 'exact'"
    if method is not None and ties is not None:
        method_name = _match_string_arg(method, "method", choices, message)
        ties_name = _match_string_arg(ties, "ties", choices, message)
        if method_name != ties_name:
            raise ValueError("use only one of method or ties")
        return method_name

    return _match_string_arg(
        ties if ties is not None else method or "efron", "ties", choices, message
    )


def _match_string_arg(
    value: Any,
    name: str,
    choices: Sequence[str],
    message: str,
) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    normalized = value.strip().lower().replace("_", "-")
    if normalized in choices:
        return normalized
    matches = [choice for choice in choices if choice.startswith(normalized)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"{name} is ambiguous; use a full value")
    raise ValueError(message)


def _categories(values: Any) -> list[Any] | None:
    """The declared levels of a factor-like column, or ``None``.

    A pandas ``Categorical`` (``dtype.categories``), the test suite's ``RFactor`` and
    ``_RFactorVector`` all expose ``categories``; R keeps the level order they declare,
    so every level helper starts here.
    """

    categories = getattr(values, "categories", None)
    if categories is None:
        categories = getattr(getattr(values, "dtype", None), "categories", None)
    if categories is None:
        return None
    return list(_coerce_array_like(categories, "categories"))


def _category_codes(values: Any, categories: Sequence[Any]) -> np.ndarray | None:
    """The codes (-1 for ``NA``) of a pandas categorical *values* whose *categories* are
    distinct plain Python scalars, else ``None``.

    Each value of such a column is its category at the code, so the codes are what a
    lookup of every value in the categories finds, without materializing the values.
    """

    if type(getattr(values, "dtype", None)).__name__ != "CategoricalDtype":
        return None
    if (
        not set(map(type, categories)) <= _PLAIN_SCALARS
        or len(set(categories)) != len(categories)
        or any(_missing_flags(categories))
    ):
        return None
    codes = getattr(getattr(values, "cat", values), "codes", None)
    if codes is None:
        return None
    array = np.asarray(codes)
    return array if array.ndim == 1 and array.dtype.kind == "i" else None


def _r_scientific(value: float, digits: int) -> tuple[bool, int, int]:
    """R's ``scientific()`` (format.c): sign, decimal exponent and significant digits."""

    mantissa, exponent = f"{abs(value):.{digits - 1}e}".split("e")
    significant = mantissa.replace(".", "").rstrip("0") or "0"
    return value < 0.0, int(exponent), len(significant)


def _r_format_numbers(values: Sequence[Any], digits: int = 7) -> list[str]:
    """R's ``formatReal``: a numeric vector in a common fixed or scientific layout.

    Every finite element shares the decimals (``format(c(1.5, 10))`` is
    ``" 1.5"``, ``"10.0"``) and the layout is fixed unless scientific notation is
    narrower; missing values print as ``NA`` and the infinities as ``Inf``.  ``as.character``
    formats each value on its own with 15 significant digits, ``format`` and
    ``print`` a whole vector with 7.
    """

    numbers = [None if _is_missing_value(value) else float(value) for value in values]
    finite = [number for number in numbers if number is not None and math.isfinite(number)]
    negative = any(number < 0.0 for number in finite)
    rgt = mxsl = mxns = -(10**9)
    mxl = -(10**9)
    mnl = 10**9
    for finite_number in finite:
        neg, kpower, nsig = (
            _r_scientific(finite_number, digits) if finite_number != 0.0 else (False, 0, 1)
        )
        left = kpower + 1
        sleft = int(neg) + (left if left > 0 else 1)
        rgt = max(rgt, nsig - left)
        mxl, mnl = max(mxl, left), min(mnl, left)
        mxsl = max(mxsl, sleft)
        mxns = max(mxns, nsig)
    fixed, decimals = True, 0
    if finite:
        if mxl < 0:
            mxsl = 1 + int(negative)
        rgt = max(rgt, 0)
        fixed_width = mxsl + rgt + (1 if rgt else 0)
        exponent_width = 2 if mxl > 100 or mnl <= -99 else 1
        sci_decimals = mxns - 1
        scientific_width = (
            int(negative) + (1 if sci_decimals else 0) + sci_decimals + 4 + exponent_width
        )
        fixed = fixed_width <= scientific_width
        decimals = rgt if fixed else sci_decimals
    out: list[str] = []
    for number in numbers:
        if number is None or math.isnan(number):
            out.append("NA")
        elif math.isinf(number):
            out.append("Inf" if number > 0.0 else "-Inf")
        elif fixed:
            out.append(f"{number:.{decimals}f}")
        else:
            mantissa, exponent = f"{number:.{decimals}e}".split("e")
            out.append(f"{mantissa}e{'-' if int(exponent) < 0 else '+'}{abs(int(exponent)):02d}")
    width = max((len(label) for label in out), default=0)
    return [label.rjust(width) for label in out]


def _r_format_number(value: Any, digits: int = 7) -> str:
    """R's ``formatReal`` for one number (``as.character`` with ``digits=15``)."""

    if _is_missing_value(value):
        return "NA"
    return _r_format_numbers([value], digits)[0]


def _as_character(value: Any) -> str:
    """R's ``as.character`` of one atomic value (``"TRUE"``, ``"1"`` not ``"1.0"``, ``"NA"``)."""

    if _is_bool_like(value):
        return "TRUE" if bool(value) else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float | np.floating):
        return "0" if value == 0.0 else _r_format_number(float(value), 15)
    if _is_missing_value(value):
        return "NA"
    return str(value)


def _r_sort_key(value: Any) -> tuple[Any, ...]:
    """R's ``sort`` order for factor levels: numbers (and logicals) before strings,
    which sort as strings even when they look like numbers."""

    if isinstance(value, tuple):
        return tuple(_r_sort_key(part) for part in value)
    if _is_bool_like(value):
        return (0, int(value))
    if isinstance(value, str):
        return (1, value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return (1, str(value))
    if math.isnan(numeric):
        return (1, str(value))
    return (0, numeric)


def _factor_levels(values: Any, name: str = "values") -> list[Any]:
    """R's ``levels(factor(x))``: the declared categories, else the sorted unique values.

    Missing values never form a level; the returned levels are the raw values so
    that codes can be looked up, ``_as_character`` renders them as R labels them.
    """

    declared = _categories(values)
    if declared is not None:
        return [level for level in declared if not _is_missing_value(level)]
    array = _numeric_ndarray(values)
    if array is not None:
        return _numeric_factor(array)[1].tolist()
    return _observed_factor_levels(_materialize_labels(values, name), name)


def _observed_factor_levels(values: Iterable[Any], name: str) -> list[Any]:
    """Infer levels from prepared labels without consuming the source a second time."""

    try:
        unique = dict.fromkeys(values)
    except TypeError as exc:
        raise TypeError(f"{name} contains unhashable labels") from exc
    return _r_sorted_levels([value for value in unique if not _is_missing_value(value)])


def _r_sorted_levels(present: Sequence[Any] | set[Any]) -> list[Any]:
    """The distinct non-missing values *present* in R's level order. Plain floats,
    and ints of at most 2**53 in magnitude, sort as their exact float values, which
    is that order, so they need no key per level."""

    if set(map(type, present)) <= _PLAIN_REALS and all(
        abs(value) <= _EXACT_INTEGER for value in present if type(value) is int
    ):
        return sorted(present)
    return sorted(present, key=_r_sort_key)


def _present_values(values: Any, materialized: Sequence[Any]) -> set[Any]:
    """The distinct non-missing values of *values*, whose elements are *materialized*.
    A numeric column without NaN has no missing value, so its set is built in C."""

    array = _numeric_ndarray(values)
    if array is not None and not (array.dtype.kind == "f" and np.isnan(array).any()):
        return set(materialized)
    flags = _missing_flags(materialized)
    return {value for value, missing in zip(materialized, flags, strict=True) if not missing}


_BINCOUNT_SPAN_LIMIT = 65536


def _numeric_factor_arrays(array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """``factor(x)`` of a numeric or logical array as ``(codes_i32, levels, counts, has_na)``.

    Missing values (``NaN``) receive code ``-1``. Uses O(n) bincount for booleans and
    bounded-range integers instead of O(n log n) ``np.unique`` sorting.
    """

    n = len(array)
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=array.dtype),
            np.empty(0, dtype=np.int64),
            False,
        )
    kind = array.dtype.kind
    if kind == "b":
        n_true = int(np.count_nonzero(array))
        if n_true == 0 or n_true == n:
            return (
                np.zeros(n, dtype=np.int32),
                np.array([n_true == n], dtype=np.bool_),
                np.array([n], dtype=np.int64),
                False,
            )
        return (
            array.astype(np.int32),
            np.array([False, True], dtype=np.bool_),
            np.array([n - n_true, n_true], dtype=np.int64),
            False,
        )
    if kind in "iu":
        lo = int(array.min())
        hi = int(array.max())
        span = hi - lo
        if span == 0:
            return (
                np.zeros(n, dtype=np.int32),
                np.array([lo], dtype=array.dtype),
                np.array([n], dtype=np.int64),
                False,
            )
        if span <= _BINCOUNT_SPAN_LIMIT:
            if lo == 0:
                shifted = array if array.dtype == np.intp else array.astype(np.intp)
            elif kind == "u":
                shifted = (array - array.dtype.type(lo)).astype(np.intp)
            else:
                shifted = array.astype(np.intp) - lo
            bc = np.bincount(shifted)
            nz = np.flatnonzero(bc)
            counts = bc[nz].astype(np.int64, copy=False)
            levels = (
                (nz.astype(array.dtype) + array.dtype.type(lo))
                if kind == "u"
                else (nz + lo).astype(array.dtype)
            )
            if len(nz) == len(bc):
                codes = shifted.astype(np.int32, copy=False)
            else:
                lut = np.empty(len(bc), dtype=np.int32)
                lut[nz] = np.arange(len(nz), dtype=np.int32)
                codes = lut[shifted]
            return codes, levels, counts, False
        levels, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
        return (
            inverse.astype(np.int32, copy=False),
            levels,
            counts.astype(np.int64, copy=False),
            False,
        )

    nan_mask = np.isnan(array)
    has_na = bool(nan_mask.any())
    observed = array[~nan_mask] if has_na else array
    levels, inverse, counts = np.unique(observed, return_inverse=True, return_counts=True)
    if levels.dtype.kind == "f":
        levels = levels + 0.0
    if not has_na:
        return (
            inverse.astype(np.int32, copy=False),
            levels,
            counts.astype(np.int64, copy=False),
            False,
        )
    codes = np.full(n, -1, dtype=np.int32)
    codes[~nan_mask] = inverse.astype(np.int32, copy=False)
    return codes, levels, counts.astype(np.int64, copy=False), True


def _numeric_factor(array: np.ndarray) -> tuple[list[int | None], np.ndarray]:
    """``factor(x)`` of a numeric or logical array: codes (``None`` where NaN) and the
    sorted distinct values, which is R's ``sort(unique(x))`` level order."""

    codes_arr, levels, _counts, has_na = _numeric_factor_arrays(array)
    codes = cast(list[int | None], codes_arr.tolist())
    if has_na:
        for row in np.flatnonzero(codes_arr < 0).tolist():
            codes[row] = None
    return codes, levels


def _factor_codes(
    values: Any, name: str = "values"
) -> tuple[np.ndarray | list[int | None], list[str]]:
    """Like :func:`_factor`, returning an ``int32`` ndarray (``-1`` for ``NA``) when possible
    for direct zero-boxing transfer to native kernels."""

    declared = _categories(values)
    if declared is not None:
        levels = [level for level in declared if not _is_missing_value(level)]
        category_codes = _category_codes(values, declared)
        if category_codes is not None:
            return (
                np.asarray(category_codes, dtype=np.int32),
                [_as_character(level) for level in levels],
            )
    else:
        array = _numeric_ndarray(values)
        if array is not None:
            codes_arr, numeric_levels, _counts, _has_na = _numeric_factor_arrays(array)
            return codes_arr, [_as_character(level) for level in numeric_levels.tolist()]
    return _factor(values, name)


def _factor(
    values: Any, name: str = "values", *, levels: Iterable[Any] | None = None
) -> tuple[list[int | None], list[str]]:
    """R's ``factor(x)`` as zero-based codes (``None`` for ``NA``) and level labels."""

    materialized: list[Any] | None = None
    if levels is None:
        declared = _categories(values)
        if declared is not None:
            levels = [level for level in declared if not _is_missing_value(level)]
            category_codes = _category_codes(values, declared)
            if category_codes is not None:
                coded = cast(list[int | None], category_codes.tolist())
                for row in np.flatnonzero(category_codes < 0).tolist():
                    coded[row] = None
                return coded, [_as_character(level) for level in levels]
        else:
            array = _numeric_ndarray(values)
            if array is not None:
                numeric_codes, numeric_levels = _numeric_factor(array)
                return numeric_codes, [_as_character(level) for level in numeric_levels.tolist()]
            materialized = _materialize_labels(values, name)
            levels = _observed_factor_levels(materialized, name)
    else:
        levels = tuple(levels)
    index = {level: code for code, level in enumerate(levels)}
    if materialized is None:
        materialized = _materialize_labels(values, name)
    codes: list[int | None] = list(map(index.get, materialized))
    if None in codes:
        for value, code in zip(materialized, codes, strict=True):
            if code is None and not _is_missing_value(value):
                raise ValueError(f"{name} contains a value outside the declared categories")
    return codes, [_as_character(level) for level in levels]


_strata_value_label = _as_character
_strata_level_sort_key = _r_sort_key
_mstate_event_label = _as_character


def _normalize_positive_scale(value: Any) -> float:
    scale = _finite_float(value, "scale")
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    return scale


def _scalar_or_vector_with_flag(values: Any, name: str) -> tuple[list[Any], bool]:
    try:
        return _materialize_1d(values, name), False
    except TypeError:
        if isinstance(values, str | bytes):
            raise
        return [values], True


def _scalar_or_vector(values: Any, name: str) -> list[Any]:
    values, _is_scalar = _scalar_or_vector_with_flag(values, name)
    return values


def _hashable_group_value(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        if isinstance(value, Mapping):
            return tuple(
                sorted(
                    (_hashable_group_value(key), _hashable_group_value(item))
                    for key, item in value.items()
                )
            )
        if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
            return tuple(_hashable_group_value(item) for item in value)
        return repr(value)
    return value


def _normalize_conf_level(conf_level: Any, name: str = "conf_level") -> float:
    try:
        value = float(conf_level)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


def _coefficient_selection(parm: Any, names: list[str]) -> list[int]:
    """``confint``'s ``parm``: coefficient names or 1-based positions, as 0-based indices
    (every coefficient when ``None``)."""

    if parm is None:
        return list(range(len(names)))
    values = [parm] if isinstance(parm, str | int) else list(_materialize_1d(parm, "parm"))
    indices: list[int] = []
    for value in values:
        if isinstance(value, str):
            if value not in names:
                raise ValueError(f"unknown coefficient name {value!r}")
            indices.append(names.index(value))
        else:
            idx = _integer_scalar(value, "parm") - 1
            if idx < 0 or idx >= len(names):
                raise IndexError("parm index out of range")
            indices.append(idx)
    return indices


def _pop_dotted_keyword(
    kwargs: dict[str, Any],
    dotted: str,
    canonical: str,
    current: Any,
    default: Any,
) -> Any:
    if dotted not in kwargs:
        return current
    value = kwargs.pop(dotted)
    if current != default:
        raise ValueError(f"use only one of {canonical} or {dotted}")
    return value


def _first_argument(
    value: Any, kwargs: dict[str, Any], name: str, r_name: str, function: str
) -> Any:
    """A function's first argument, given positionally, as ``name=`` or under R's name
    ``r_name=`` (removed from *kwargs*)."""

    if r_name in kwargs:
        if value is not _MISSING:
            raise TypeError(f"{function}() got multiple values for argument {r_name!r}")
        return kwargs.pop(r_name)
    if value is _MISSING:
        raise TypeError(f"{function}() missing required argument: {r_name!r}")
    return value


def _normalize_bool_option(value: Any | None, name: str) -> bool:
    if value is None:
        return False
    if not _is_bool_like(value):
        raise TypeError(f"{name} must be True or False")
    return bool(value)


def _normalize_bool_option_with_default(value: Any | None, name: str, default: bool) -> bool:
    if value is None:
        return default
    return _normalize_bool_option(value, name)


def _normalize_numeric_sequence_or_none(value: Any, name: str) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, str | bytes):
        raise TypeError(f"{name} must be numeric or array-like")
    try:
        return [_finite_float(value, name)]
    except TypeError:
        pass
    return [_finite_float(item, name) for item in _materialize_1d(value, name)]


def _normalize_optional_bool_option(value: Any | None, name: str) -> bool | None:
    if value is None:
        return None
    return _normalize_bool_option(value, name)


def _control_mapping(control: Any | None, name: str) -> dict[str, Any]:
    if control is None:
        return {}
    if isinstance(control, Mapping):
        items = control.items()
    else:
        items_method = getattr(control, "items", None)
        if callable(items_method):
            items = items_method()
        elif hasattr(control, "__dict__"):
            items = vars(control).items()
        else:
            raise TypeError(f"{name} must be a mapping")
    try:
        return {str(key): value for key, value in items}
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a mapping") from exc
