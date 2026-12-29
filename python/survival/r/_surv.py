"""``Surv``/``Surv2`` responses, ``strata``/``cluster``, and the timeline conversions.

Ports of ``R/Surv.R``, ``R/Surv2.R``, ``R/strata.R``, ``R/cluster.R`` and ``totimeline``
of ``R/fromtimeline.R``: the Python layer builds the response columns the way R's
``Surv`` does (status coding, ``origin``, the ``interval2`` to ``interval``
conversion, multi-state factors) and hands every kernel (``strata``, ``totimeline``)
R's inputs.  The ``Surv2`` formulas of the model functions and ``fromtimeline`` are
converted in :mod:`survival.r._formula`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast, overload

import numpy as np

from .. import _survival as _core
from ._coerce import (
    _SURV_RESPONSE_TYPES,
    _SURV_TYPES,
    _as_character,
    _categories,
    _category_codes,
    _factor,
    _factor_codes,
    _finite_float,
    _first_argument,
    _is_bool_like,
    _is_missing_value,
    _keep_rows_after_na_action,
    _match_string_arg,
    _materialize_1d,
    _materialize_labels,
    _missing_row_indices,
    _normalize_na_action,
    _numeric_factor_arrays,
    _numeric_ndarray,
    _r_factor,
    _r_format_numbers,
    _subset_sequence,
    _warn_outside_package,
)
from ._surv_ops import _index_rows, _SurvivalOperations
from ._types import _MISSING, StrataFactor


def _normalize_surv_type(value: Any) -> str:
    """R's ``match.arg(type)`` for ``Surv`` (``"mstate"`` accepted, deprecated in R)."""

    return _match_string_arg(
        value,
        "type",
        _SURV_TYPES,
        "Surv type must be 'right', 'left', 'counting', 'interval', 'interval2', or 'mstate'",
    )


def _formula_response_argument_name(name: str) -> str | None:
    """The canonical ``Surv`` argument for a named formula argument (R's names only)."""

    key = name.strip()
    return key if key in {"time", "time2", "event"} else None


def _ordered_named_response_arguments(named_arguments: dict[str, Any]) -> list[Any]:
    """Positional order of ``time=``, ``time2=``, ``event=`` arguments.

    As in R, ``Surv(time, event)`` matches the second argument to ``event``, so a
    call without ``time2`` keeps the two-argument form.
    """

    if "time" not in named_arguments:
        raise ValueError("Must have a time argument")
    arguments = [named_arguments["time"]]
    if "time2" in named_arguments:
        arguments.append(named_arguments["time2"])
    if "event" in named_arguments:
        arguments.append(named_arguments["event"])
    return arguments


def _match_response_arguments(positional: Sequence[Any], named: dict[str, Any]) -> list[Any]:
    """R's matching of ``Surv(time, time2, event)``: the named arguments first, then the
    positional ones fill the remaining formals in order."""

    remaining = [name for name in ("time", "time2", "event") if name not in named]
    if len(positional) > len(remaining):
        raise TypeError("Surv expects (time), (time, event), or (time, time2, event)")
    matched = dict(zip(remaining, positional, strict=False))
    return _ordered_named_response_arguments({**named, **matched})


def _time_column(values: Any, name: str, message: str) -> list[float]:
    """A numeric time column with ``NaN`` for missing values."""

    array = _numeric_ndarray(values)
    if array is not None:
        if array.dtype.kind == "b":
            raise ValueError(message)
        return array.astype(np.float64).tolist()
    raw = _materialize_1d(values, name)
    types = set(map(type, raw))
    if types <= {float, int}:
        return list(map(float, raw))
    if types <= {float, int, type(None)}:
        return [math.nan if value is None else float(value) for value in raw]
    result: list[float] = []
    for value in raw:
        if _is_missing_value(value):
            result.append(math.nan)
            continue
        if isinstance(value, str) or _is_bool_like(value):
            raise ValueError(message)
        try:
            result.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(message) from exc
    return result


def _time_array_owned(values: Any, name: str, message: str) -> np.ndarray:
    """A newly owned contiguous float64 time array with ``NaN`` for missing values."""

    array = _numeric_ndarray(values)
    if array is not None:
        if array.dtype.kind == "b":
            raise ValueError(message)
        return np.array(array, dtype=np.float64, copy=True, order="C")
    return np.array(_time_column(values, name, message), dtype=np.float64)


def _codes_list_to_array(codes: Sequence[int | None] | np.ndarray) -> tuple[np.ndarray, bool]:
    """Pack ``list[int | None]`` into an int32 array with ``-1`` for ``None``."""

    if isinstance(codes, np.ndarray):
        arr = np.array(codes, dtype=np.int32, copy=True, order="C")
        return arr, bool((arr < 0).any())
    if not codes:
        return np.empty(0, dtype=np.int32), False
    if None not in codes:
        return np.array(codes, dtype=np.int32), False
    return np.array([-1 if value is None else int(value) for value in codes], dtype=np.int32), True


def _binary_status_array(values: Any, name: str) -> tuple[np.ndarray, bool]:
    """R's status coding as an owned int32 array (``-1`` for ``NA``) plus ``has_na``."""

    array = _numeric_ndarray(values)
    if array is not None:
        n = len(array)
        if n == 0:
            return np.empty(0, dtype=np.int32), False
        kind = array.dtype.kind
        if kind == "b":
            return np.array(array, dtype=np.int32, copy=True, order="C"), False
        if kind in "iu":
            lo = int(array.min())
            hi = int(array.max())
            if lo >= 0 and hi <= 1:
                return np.array(array, dtype=np.int32, copy=True, order="C"), False
            if lo >= 1 and hi == 2:
                out = np.empty(n, dtype=np.int32)
                np.subtract(array, 1, out=out)
                return out, False
            shifted = array.astype(np.int64, copy=False) - 1 if hi == 2 else array
            valid = (shifted == 0) | (shifted == 1)
            if valid.all():
                return np.array(shifted, dtype=np.int32, copy=True, order="C"), False
            _warn_outside_package("Invalid status value, converted to NA")
            return np.where(valid, shifted, -1).astype(np.int32), True
        coded = np.array(array, dtype=np.float64, copy=True, order="C")
        present = ~np.isnan(coded)
        if present.any() and float(coded[present].max()) == 2.0:
            coded -= 1.0
        valid = (coded == 0.0) | (coded == 1.0)
        if valid.all():
            return coded.astype(np.int32), False
        out = np.where(valid, coded, -1).astype(np.int32)
        if (present & ~valid).any():
            _warn_outside_package("Invalid status value, converted to NA")
        return out, True
    return _codes_list_to_array(_binary_status(values, name))


def _freeze_f64(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    out.flags.writeable = False
    return out


def _owned_f64(values: Any) -> np.ndarray:
    return _freeze_f64(np.array(values, dtype=np.float64, copy=True, order="C"))


def _opt_f64(values: Any | None) -> np.ndarray | None:
    return None if values is None else _owned_f64(values)


def _freeze_i32(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int32)
    out.flags.writeable = False
    return out


def _codes_array_to_list(arr: np.ndarray, has_na: bool) -> list[int | None]:
    values: list[int | None] = arr.tolist()
    if has_na:
        for row in np.flatnonzero(arr < 0).tolist():
            values[row] = None
    return values


class _LazyField:
    """Lazy cached view over a read-only NumPy backing column."""

    def __init__(self, name: str, cache_key: str, builder: Any) -> None:
        self.name = name
        self.cache_key = cache_key
        self.builder = builder

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            raise AttributeError(self.name)
        d = instance.__dict__
        cached = d.get(self.cache_key, _MISSING)
        if cached is not _MISSING:
            return cached
        val = self.builder(instance)
        d[self.cache_key] = val
        return val

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__[self.cache_key] = value


def _binary_status(values: Any, name: str) -> list[int | None]:
    """R's status coding for right/left/counting data: logical, 0/1 or 1/2."""

    if _numeric_ndarray(values) is not None:
        return _codes_array_to_list(*_binary_status_array(values, name))
    raw = _materialize_1d(values, name)
    if raw and set(map(type, raw)) <= {float, int}:
        return _codes_array_to_list(*_binary_status_array(np.asarray(raw, dtype=np.float64), name))
    if all(_is_bool_like(value) or _is_missing_value(value) for value in raw):
        return [None if _is_missing_value(value) else int(bool(value)) for value in raw]
    numeric: list[float] = []
    for value in raw:
        if _is_missing_value(value):
            numeric.append(math.nan)
            continue
        if isinstance(value, str):
            raise ValueError("Invalid status value, must be logical or numeric")
        try:
            numeric.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid status value, must be logical or numeric") from exc
    observed = [value for value in numeric if not math.isnan(value)]
    if observed and max(observed) == 2.0:
        numeric = [value - 1.0 for value in numeric]
    status: list[int | None] = []
    invalid = False
    for value in numeric:
        if math.isnan(value):
            status.append(None)
        elif value in (0.0, 1.0):
            status.append(int(value))
        else:
            status.append(None)
            invalid = True
    if invalid:
        _warn_outside_package("Invalid status value, converted to NA")
    return status


def _event_input(values: Any, rows: int, message: str) -> tuple[Any, list[Any] | None]:
    """Inspect event length once, retaining its numeric dtype and declared levels."""

    levels = _categories(values)
    if levels is not None:
        levels = [level for level in levels if not _is_missing_value(level)]
    array = _numeric_ndarray(values) if levels is None or isinstance(values, np.ndarray) else None
    prepared = array if array is not None else _materialize_1d(values, "event")
    if len(prepared) != rows:
        raise ValueError(message)
    return prepared, levels


def _mstate_status(
    values: Any, *, levels: Sequence[Any] | None = None
) -> tuple[list[int | None], tuple[str, ...], str | None]:
    """``as.numeric(as.factor(event)) - 1`` and the states (every level but the first)."""

    codes, labels = _factor(values, "event", levels=levels)
    states = tuple(labels[1:])
    if any(state == "" for state in states):
        raise ValueError("each state must have a non-blank name")
    return codes, states, labels[0] if labels else None


def _interval_status(values: Any) -> list[int | None]:
    raw = _materialize_1d(values, "event")
    if any(isinstance(value, str) for value in raw):
        raise ValueError("Invalid status value, must be logical or numeric")
    status: list[int | None] = []
    invalid = False
    for value in raw:
        if _is_missing_value(value):
            status.append(None)
        elif float(value) in (0.0, 1.0, 2.0, 3.0):
            status.append(int(float(value)))
        else:
            status.append(None)
            invalid = True
    if invalid:
        _warn_outside_package("Status must be 0, 1, 2 or 3; converted to NA")
    return status


def _is_factor_like(values: Any) -> bool:
    return _categories(values) is not None


@dataclass(frozen=True, init=False, eq=False)
class Surv(_SurvivalOperations):
    """R's ``Surv`` response object.

    ``time`` and ``event`` are the last two R columns (``NaN``/``None`` for ``NA``);
    counting-process data adds ``start``, interval data ``time2`` (R's dummy ``1``
    where the status is not 3).  ``type`` is one of R's ``right``, ``left``,
    ``interval``, ``counting``, ``mright`` and ``mcounting``; ``states`` lists the
    multi-state levels after the censoring level.
    ``clabel`` preserves the censoring factor level used by R 3.8-12's labels.
    """

    time: tuple[float, ...]
    event: tuple[int | None, ...]
    start: tuple[float, ...] | None
    time2: tuple[float, ...] | None
    type: str
    states: tuple[str, ...]
    clabel: str | None

    if TYPE_CHECKING:
        _n: int
        _time_arr: np.ndarray
        _event_arr: np.ndarray
        _has_na_event: bool
        _start_arr: np.ndarray | None
        _time2_arr: np.ndarray | None

    def __init__(
        self,
        *args: Any,
        type: str | None = None,
        origin: Any = 0.0,
        time: Any = _MISSING,
        time2: Any = _MISSING,
        event: Any = _MISSING,
    ) -> None:
        named = {
            name: value
            for name, value in (("time", time), ("time2", time2), ("event", event))
            if value is not _MISSING
        }
        if named:
            args = tuple(_match_response_arguments(args, named))
        if not args:
            raise ValueError("Must have a time argument")
        if len(args) > 3:
            raise TypeError("Surv expects (time), (time, event), or (time, time2, event)")
        ng = len(args)
        mtype = None if type is None else _normalize_surv_type(type)
        if mtype is None or mtype == "mstate":
            surv_type = "counting" if ng == 3 else "right"
        else:
            surv_type = mtype
            if ng != 3 and surv_type in {"interval", "counting"}:
                raise ValueError("Wrong number of args for this type of survival data")
            if ng != 2 and surv_type in {"right", "left", "interval2"}:
                raise ValueError("Wrong number of args for this type of survival data")
        columns = self._build(args, surv_type, mtype == "mstate", _origin_values(origin))
        for name, value in columns.items():
            object.__setattr__(self, name, value)

    @staticmethod
    def _build(
        args: tuple[Any, ...], surv_type: str, mstate: bool, origin: float | list[float]
    ) -> dict[str, Any]:
        time_arr = _time_array_owned(args[0], "time", "Time variable is not numeric")
        nn = len(time_arr)
        start_arr: np.ndarray | None = None
        time2_arr: np.ndarray | None = None
        states: tuple[str, ...] = ()
        clabel: str | None = None
        if len(args) == 1:
            event_arr = np.ones(nn, dtype=np.int32)
            has_na_event = False
            surv_type = "right"
        elif surv_type in {"right", "left"}:
            event, levels = _event_input(args[1], nn, "Time and status are different lengths")
            if mstate or levels is not None:
                status, states, clabel = _mstate_status(event, levels=levels)
                event_arr, has_na_event = _codes_list_to_array(status)
                surv_type = "mright"
            else:
                event_arr, has_na_event = _binary_status_array(event, "event")
        elif surv_type == "counting":
            start_arr = time_arr
            time_arr = _time_array_owned(args[1], "time2", "Stop time is not numeric")
            if len(time_arr) != nn:
                raise ValueError("Start and stop are different lengths")
            event, levels = _event_input(args[2], nn, "Start and event are different lengths")
            # A comparison with NaN is false, so missing endpoints are never backwards.
            backwards = start_arr >= time_arr
            if backwards.any():
                start_arr[backwards] = np.nan
                _warn_outside_package("Stop time must be > start time, NA created")
            if mstate or levels is not None:
                status, states, clabel = _mstate_status(event, levels=levels)
                event_arr, has_na_event = _codes_list_to_array(status)
                surv_type = "mcounting"
            else:
                event_arr, has_na_event = _binary_status_array(event, "event")
        elif surv_type == "interval2":
            time_list, time2_list, status = _interval2_columns(time_arr.tolist(), args[1])
            time_arr = np.array(time_list, dtype=np.float64)
            time2_arr = np.array(time2_list, dtype=np.float64)
            event_arr, has_na_event = _codes_list_to_array(status)
            surv_type = "interval"
        else:
            status = _interval_status(args[2])
            if len(status) != nn:
                raise ValueError("Time and status are different lengths")
            time2_list = _interval_time2(time_arr.tolist(), args[1], status)
            time2_arr = np.array(time2_list, dtype=np.float64)
            event_arr, has_na_event = _codes_list_to_array(status)

        if isinstance(origin, int | float):
            if origin != 0.0:
                if start_arr is not None:
                    start_arr = start_arr - origin
                time_arr = time_arr - origin
                if time2_arr is not None:
                    time2_arr = np.where(event_arr == 3, time2_arr - origin, 1.0)
            elif time2_arr is not None:
                time2_arr = np.where(event_arr == 3, time2_arr, 1.0)
        else:
            if len(origin) != nn:
                raise ValueError("origin must have length 1 or the length of time")
            shifts = np.asarray(origin, dtype=np.float64)
            if shifts.any():
                if start_arr is not None:
                    start_arr = start_arr - shifts
                time_arr = time_arr - shifts
            if time2_arr is not None:
                time2_arr = np.where(event_arr == 3, time2_arr - shifts, 1.0)
        return {
            "_n": nn,
            "_time_arr": _freeze_f64(time_arr),
            "_event_arr": _freeze_i32(event_arr),
            "_has_na_event": has_na_event,
            "_start_arr": None if start_arr is None else _freeze_f64(start_arr),
            "_time2_arr": None if time2_arr is None else _freeze_f64(time2_arr),
            "type": surv_type,
            "states": states,
            "clabel": clabel,
        }

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, index: Any) -> Surv:
        """R's ``x[i]`` with Python's zero-based positions, slices or a logical mask."""

        return self.subset(_index_rows(index, self._n))

    def equals(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        other_surv = other
        if (
            self.type != other_surv.type
            or self.states != other_surv.states
            or self.clabel != other_surv.clabel
            or self._n != other_surv._n
            or self._has_na_event != other_surv._has_na_event
            or (self._start_arr is None) != (other_surv._start_arr is None)
            or (self._time2_arr is None) != (other_surv._time2_arr is None)
        ):
            return False
        if not np.array_equal(self._time_arr, other_surv._time_arr, equal_nan=True):
            return False
        if not np.array_equal(self._event_arr, other_surv._event_arr):
            return False
        if self._start_arr is not None and (
            other_surv._start_arr is None
            or not np.array_equal(self._start_arr, other_surv._start_arr, equal_nan=True)
        ):
            return False
        return self._time2_arr is None or (
            other_surv._time2_arr is not None
            and np.array_equal(self._time2_arr, other_surv._time2_arr, equal_nan=True)
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_n": self._n,
            "_time_arr": self._time_arr,
            "_event_arr": self._event_arr,
            "_has_na_event": self._has_na_event,
            "_start_arr": self._start_arr,
            "_time2_arr": self._time2_arr,
            "type": self.type,
            "states": self.states,
            "clabel": self.clabel,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "_time_arr" in state:
            time_arr = _freeze_f64(state["_time_arr"])
            event_arr = _freeze_i32(state["_event_arr"])
            has_na = bool(state["_has_na_event"])
            start_arr = None if state["_start_arr"] is None else _freeze_f64(state["_start_arr"])
            time2_arr = None if state["_time2_arr"] is None else _freeze_f64(state["_time2_arr"])
        else:
            # Legacy tuple-backed pickles.
            time_arr = _owned_f64(state["time"])
            event_arr, has_na = _codes_list_to_array(state["event"])
            event_arr = _freeze_i32(event_arr)
            start_arr = _opt_f64(state["start"])
            time2_arr = _opt_f64(state["time2"])
        self.__dict__.update(
            {
                "_n": len(time_arr),
                "_time_arr": time_arr,
                "_event_arr": event_arr,
                "_has_na_event": has_na,
                "_start_arr": start_arr,
                "_time2_arr": time2_arr,
                "type": state["type"],
                "states": tuple(state["states"]),
                "clabel": state["clabel"],
            }
        )

    @property
    def status(self) -> tuple[int | None, ...]:
        return self.event

    @property
    def ncol(self) -> int:
        """R's ``ncol(Surv)``: 2 for (time, status) data, 3 otherwise."""

        return 2 if self._start_arr is None and self._time2_arr is None else 3

    def _time_array(self) -> np.ndarray:
        """Read-only float64 backing array of ``time``."""

        return self._time_arr

    def _start_array(self) -> np.ndarray | None:
        """Read-only float64 backing array of ``start``, or ``None``."""

        return self._start_arr

    def _time2_array(self) -> np.ndarray | None:
        """Read-only float64 backing array of ``time2``, or ``None``."""

        return self._time2_arr

    def _event_array(self) -> np.ndarray:
        """Read-only int32 backing array of complete status codes."""

        if self._has_na_event:
            raise ValueError("missing values in the response")
        return self._event_arr

    def _event_codes(self) -> list[int]:
        """Owned, complete status codes for kernels that cannot accept missing rows."""
        if self._has_na_event:
            raise ValueError("missing values in the response")
        return self._event_arr.tolist()

    def as_matrix(self) -> list[list[Any]]:
        """R's ``as.matrix(Surv)``: one row per observation in R's column order."""

        if self._start_arr is not None:
            return [
                list(row)
                for row in zip(
                    cast(tuple[float, ...], self.start), self.time, self.event, strict=True
                )
            ]
        if self._time2_arr is not None:
            return [
                list(row)
                for row in zip(
                    self.time, cast(tuple[float, ...], self.time2), self.event, strict=True
                )
            ]
        return [list(row) for row in zip(self.time, self.event, strict=True)]

    def replace_times(
        self,
        *,
        time: Sequence[float] | np.ndarray | None = None,
        start: Sequence[float] | np.ndarray | None = None,
        time2: Sequence[float] | np.ndarray | None = None,
    ) -> Surv:
        """The same response with one or more time columns replaced (``aeqSurv``)."""

        return Surv._from_arrays(
            time=self._time_arr if time is None else _owned_f64(time),
            event=self._event_arr,
            has_na_event=self._has_na_event,
            start=self._start_arr if start is None else _owned_f64(start),
            time2=self._time2_arr if time2 is None else _owned_f64(time2),
            surv_type=self.type,
            states=self.states,
            clabel=self.clabel,
        )

    def subset(self, indices: Sequence[int] | np.ndarray) -> Surv:
        """R's ``x[i]`` on a ``Surv`` object."""

        idx = np.asarray(indices, dtype=np.intp)
        event_sub = _freeze_i32(self._event_arr[idx])
        has_na = bool((event_sub < 0).any()) if self._has_na_event else False
        return Surv._from_arrays(
            time=_freeze_f64(self._time_arr[idx]),
            event=event_sub,
            has_na_event=has_na,
            start=None if self._start_arr is None else _freeze_f64(self._start_arr[idx]),
            time2=None if self._time2_arr is None else _freeze_f64(self._time2_arr[idx]),
            surv_type=self.type,
            states=self.states,
            clabel=self.clabel,
        )

    @classmethod
    def _from_arrays(
        cls,
        *,
        time: np.ndarray,
        event: np.ndarray,
        has_na_event: bool,
        start: np.ndarray | None,
        time2: np.ndarray | None,
        surv_type: str,
        states: Sequence[str] = (),
        clabel: str | None = None,
    ) -> Surv:
        if surv_type not in _SURV_RESPONSE_TYPES:
            raise ValueError(f"unsupported Surv type {surv_type!r}")
        result = object.__new__(cls)
        d = result.__dict__
        d["_n"] = len(time)
        d["_time_arr"] = time
        d["_event_arr"] = event
        d["_has_na_event"] = has_na_event
        d["_start_arr"] = start
        d["_time2_arr"] = time2
        d["type"] = surv_type
        d["states"] = tuple(states)
        d["clabel"] = clabel
        return result

    @classmethod
    def _from_normalized(
        cls,
        *,
        time: Sequence[float] | np.ndarray,
        event: Sequence[int | None] | np.ndarray,
        start: Sequence[float] | np.ndarray | None,
        time2: Sequence[float] | np.ndarray | None,
        surv_type: str,
        states: Sequence[str] = (),
        clabel: str | None = None,
    ) -> Surv:
        event_arr, has_na = _codes_list_to_array(event)
        return cls._from_arrays(
            time=_owned_f64(time),
            event=_freeze_i32(event_arr),
            has_na_event=has_na,
            start=_opt_f64(start),
            time2=_opt_f64(time2),
            surv_type=surv_type,
            states=states,
            clabel=clabel,
        )


def _install_surv_lazy_fields(cls: type[Surv]) -> None:
    for name, cache_key, builder in (
        ("time", "_time_tuple", lambda inst: tuple(inst._time_arr.tolist())),
        (
            "event",
            "_event_tuple",
            lambda inst: tuple(_codes_array_to_list(inst._event_arr, inst._has_na_event)),
        ),
        (
            "start",
            "_start_tuple",
            lambda inst: None if inst._start_arr is None else tuple(inst._start_arr.tolist()),
        ),
        (
            "time2",
            "_time2_tuple",
            lambda inst: None if inst._time2_arr is None else tuple(inst._time2_arr.tolist()),
        ),
    ):
        setattr(cls, name, _LazyField(name, cache_key, builder))


_install_surv_lazy_fields(Surv)


def _origin_values(origin: Any) -> float | list[float]:
    """``Surv``'s ``origin``: one number, or one per observation."""

    if isinstance(origin, str) or not hasattr(origin, "__iter__"):
        return _finite_float(origin, "origin")
    values = [_finite_float(value, "origin") for value in _materialize_1d(origin, "origin")]
    return values[0] if len(values) == 1 else values


def _interval2_columns(
    time: list[float], right: Any
) -> tuple[list[float], list[float], list[int | None]]:
    """R's ``interval2`` branch: infer the status and convert to ``interval`` columns."""

    time2 = _time_column(right, "time2", "Time2 must be numeric")
    if len(time2) != len(time):
        raise ValueError("time and time2 are different lengths")
    backwards = False
    status: list[int | None] = []
    for row, (left, upper) in enumerate(zip(time, time2, strict=True)):
        finite_upper = math.isfinite(upper)
        if not finite_upper:
            time2[row] = math.nan
        if not math.isfinite(left):
            time[row] = time2[row]
            code = 2 if finite_upper else None
        elif not finite_upper:
            code = 0
        else:
            code = 1 if left == upper else 3
        if left > upper:
            backwards = True
            code = None
        status.append(code)
    if backwards:
        _warn_outside_package("Invalid interval: start > stop, NA created")
    return time, time2, status


def _interval_time2(time: list[float], right: Any, status: list[int | None]) -> list[float]:
    """R's ``interval`` branch: ``time2`` is only read where the status is 3."""

    if not any(code == 3 for code in status):
        return [1.0] * len(time)
    time2 = _time_column(right, "time2", "Time2 must be numeric")
    if len(time2) != len(time):
        raise ValueError("time and time2 are different lengths")
    backwards = [
        code == 3 and not (math.isnan(a) or math.isnan(b)) and a > b
        for a, b, code in zip(time, time2, status, strict=True)
    ]
    if any(backwards):
        for idx, bad in enumerate(backwards):
            if bad:
                status[idx] = None
        _warn_outside_package("Invalid interval: start > stop, NA created")
    return time2


def is_surv(value: Any = _MISSING, **kwargs: Any) -> bool:
    """R's ``is.Surv`` (R's argument name ``x`` is accepted)."""

    value = _first_argument(value, kwargs, "value", "x", "is_surv")
    if kwargs:
        raise TypeError(f"is_surv got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
    return isinstance(value, Surv)


def _missing_rows(x: Surv | Surv2) -> np.ndarray:
    """``is.na(x)`` as a boolean array: a missing entry in any column of the response."""

    if isinstance(x, Surv):
        missing = np.isnan(x._time_arr)
        if x._has_na_event:
            missing = missing | (x._event_arr < 0)
        if x._start_arr is not None:
            missing = missing | np.isnan(x._start_arr)
        if x._time2_arr is not None:
            missing = missing | np.isnan(x._time2_arr)
        return missing
    columns: tuple[Sequence[Any] | None, ...] = (x.time, x.status)
    missing = np.zeros(len(x), dtype=bool)
    for column in columns:
        if column is None:
            continue
        try:
            # A NaN entry makes the sum NaN, so a sum that is not NaN proves the column
            # complete; a missing status (None) or inf - inf takes the array scan.
            if not math.isnan(sum(column)):  # ty: ignore[no-matching-overload]
                continue
        except (TypeError, OverflowError):
            pass
        missing |= np.isnan(np.array(column, dtype=np.float64))
    return missing


def is_na_surv(x: Any) -> list[bool]:
    """R's ``is.na.Surv``/``is.na.Surv2``: rows with a missing entry in any column."""

    if not isinstance(x, Surv | Surv2):
        raise TypeError("argument is not a Surv object")
    return _missing_rows(x).tolist()


def _pad(labels: list[str]) -> list[str]:
    """R's ``format()`` of a character vector: pad to a common width."""

    width = max((len(label) for label in labels), default=0)
    return [label.ljust(width) for label in labels]


def _format_times(values: Sequence[float]) -> list[str]:
    """R's ``format()`` of a numeric column: common decimals and width."""

    return _r_format_numbers(values, 7)


def _event_suffixes(x: Surv | Surv2, censor: str) -> list[str]:
    if x.states or x.clabel is not None:
        return ["+" if x.clabel is None else f":{x.clabel}", *(f":{state}" for state in x.states)]
    return [censor, ""]


def format_surv(x: Any) -> list[str]:
    """R's ``format(Surv)``: character labels padded to a common width."""

    return _pad(as_character_surv(x))


def as_character_surv(x: Any) -> list[str]:
    """R's ``as.character.Surv`` / ``as.character.Surv2``.

    Numeric time columns use R's common precision and width, but the resulting
    labels have no extra right padding (unlike :func:`format_surv`).
    """

    if isinstance(x, Surv2):
        suffixes = _event_suffixes(x, "+")
        return [
            f"{time}{'?' if status is None else suffixes[status]}"
            for time, status in zip(_format_times(x.time), x.status, strict=True)
        ]
    if not isinstance(x, Surv):
        raise TypeError("argument is not a Surv object")
    if x.type == "interval":
        times = _format_times(x.time)
        times2 = _format_times(x.time2 or ())
        labels = []
        for left, right, status in zip(times, times2, x.event, strict=True):
            if status is None:
                labels.append("NA")
            elif status == 3:
                labels.append(f"[{left}, {right}]")
            else:
                labels.append(f"{left}{['+', '', '-'][status]}")
        return labels
    suffixes = _event_suffixes(x, "-" if x.type == "left" else "+")
    marks = ["?" if status is None else suffixes[status] for status in x.event]
    if x.start is None:
        return [f"{time}{mark}" for time, mark in zip(_format_times(x.time), marks, strict=True)]
    return [
        f"({start},{stop}{mark}]"
        for start, stop, mark in zip(
            _format_times(x.start), _format_times(x.time), marks, strict=True
        )
    ]


@overload
def _subset_surv(response: Surv, indices: list[int]) -> Surv: ...


@overload
def _subset_surv(response: Surv2, indices: list[int]) -> Surv2: ...


def _subset_surv(response: Surv | Surv2, indices: list[int]) -> Surv | Surv2:
    """Internal row selection, with -1 for an R model-frame missing row."""

    if isinstance(response, Surv2):
        if any(row < 0 for row in indices):
            return Surv2._from_normalized(
                time=[math.nan if row < 0 else response.time[row] for row in indices],
                status=[None if row < 0 else response.status[row] for row in indices],
                states=response.states,
                repeated=response.repeated,
                clabel=response.clabel,
            )
        return response.subset(indices)
    idx = np.asarray(indices, dtype=np.intp)
    if idx.size and int(idx.min()) < 0:
        bad = idx < 0
        safe = np.where(bad, 0, idx)
        time_sub = np.where(bad, np.nan, response._time_arr[safe])
        event_sub = np.where(bad, -1, response._event_arr[safe]).astype(np.int32)
        start_sub = (
            None
            if response._start_arr is None
            else _freeze_f64(np.where(bad, np.nan, response._start_arr[safe]))
        )
        time2_sub = (
            None
            if response._time2_arr is None
            else _freeze_f64(np.where(bad, np.nan, response._time2_arr[safe]))
        )
        return Surv._from_arrays(
            time=_freeze_f64(time_sub),
            event=_freeze_i32(event_sub),
            has_na_event=True,
            start=start_sub,
            time2=time2_sub,
            surv_type=response.type,
            states=response.states,
            clabel=response.clabel,
        )
    return response.subset(idx)


def _apply_surv_na_action(
    response: Surv,
    na_action: str | None,
    context: str,
    **row_aligned: Any,
) -> tuple[Surv, dict[str, Any], list[int]]:
    """Filter a response and aligned vectors; return omitted zero-based row indices."""

    action = _normalize_na_action(na_action)
    if action == "pass":
        return response, row_aligned, []
    columns = [(name, values) for name, values in row_aligned.items() if values is not None]
    missing = _missing_row_indices(columns, len(response))
    missing.update(np.flatnonzero(_missing_rows(response)).tolist())
    keep = _keep_rows_after_na_action(missing, len(response), action, context)
    if keep is None:
        return response, row_aligned, []
    filtered = {
        name: _subset_sequence(values, keep, name) if values is not None else None
        for name, values in row_aligned.items()
    }
    return response.subset(keep), filtered, sorted(missing)


def _survreg_response_arrays(
    response: Surv,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """R's ``survreg`` response columns: time, status code and (interval data) time2.

    The columns are float64 and int32 arrays, which the native fit reads without a
    per-element conversion; a missing (``None``) status cannot be stored as int32.
    """

    event = response._event_array()
    time = response._time_array()
    if response.type == "right":
        return time, event, None
    if response.type == "left":
        return time, np.where(event == 1, 1, 2).astype(np.int32), None
    if response.type == "interval":
        time2 = response._time2_array()
        return time, event, np.empty(0, dtype=np.float64) if time2 is None else time2
    raise NotImplementedError("survreg supports right, left, and interval Surv responses")


def _strata_iterator(values: Any) -> Any:
    """Materialize a one-shot column once, retaining its declared factor levels."""

    if not isinstance(values, Iterator):
        return values
    levels = _categories(values)
    materialized = list(values)
    return materialized if levels is None else _r_factor(materialized, levels)


def _strata_arguments(variables: tuple[Any, ...]) -> tuple[list[Any], list[str] | None]:
    """R's ``allf`` and its names: the ``...`` arguments, or the one list argument.

    A mapping or data frame supplies both the variables and their names.
    """

    if not variables:
        raise ValueError("all arguments must be vectors")
    if len(variables) == 1:
        (single,) = variables
        single = _strata_iterator(single)
        variables = (single,)
        if isinstance(single, dict):
            return list(single.values()), [str(key) for key in single]
        columns = getattr(single, "columns", None)
        if columns is not None and hasattr(single, "__getitem__"):
            names = [str(column) for column in columns]
            return [single[column] for column in columns], names
        if not isinstance(single, str | bytes) and not _is_factor_like(single):
            items = list(single) if hasattr(single, "__iter__") else []
            if items and all(
                not isinstance(item, str | bytes)
                and not _is_bool_like(item)
                and hasattr(item, "__iter__")
                for item in items
            ):
                return items, None
    return list(variables), None


def strata(
    *variables: Any,
    na_group: bool = False,
    shortlabel: bool | None = None,
    sep: str = ", ",
    labels: Sequence[str] | None = None,
) -> StrataFactor:
    """R's ``strata(..., na.group, shortlabel, sep)``.

    Python cannot recover the argument expressions R uses as labels, so unnamed
    arguments are called ``v1``, ``v2``, ...; pass ``labels`` to stand in for those
    expressions, or a mapping to name the arguments (R's ``strata(a = x)``).  As in
    R, ``shortlabel`` defaults to ``True`` when every argument is character or
    factor and no argument is named.
    """

    if not isinstance(na_group, bool):
        raise TypeError("na.group must be TRUE or FALSE")
    if shortlabel is not None and not isinstance(shortlabel, bool):
        raise TypeError("shortlabel must be TRUE, FALSE, or missing")
    if not isinstance(sep, str):
        raise TypeError("sep must be a string")
    columns, names = _strata_arguments(variables)
    nterms = len(columns)
    if shortlabel is None and names is not None:
        shortlabel = False
    if labels is not None:
        names = [str(label) for label in _materialize_1d(labels, "labels")]
        if len(names) != nterms:
            raise ValueError("labels must have one entry per strata variable")
    if names is None:
        names = [f"v{idx + 1}" for idx in range(nterms)]
    return _strata(
        list(zip(names, columns, strict=True)),
        shortlabel=shortlabel,
        na_group=na_group,
        sep=sep,
        _lazy=False,
    )


def _is_character(values: Any) -> bool:
    """``is.character(x) | is.factor(x)``, with missing values allowed."""

    if _is_factor_like(values):
        return True
    if _numeric_ndarray(values) is not None:
        return False
    return all(
        isinstance(value, str) or _is_missing_value(value)
        for value in _materialize_labels(values, "strata")
    )


def _strata_factor_from_arrays(
    codes_arr: np.ndarray,
    levels: list[str],
    counts: list[int],
    has_na: bool,
) -> StrataFactor:
    factor = object.__new__(StrataFactor)
    d = factor.__dict__
    d["_codes_array"] = _freeze_i32(codes_arr)
    d["_has_na"] = has_na
    d["levels"] = levels
    d["counts"] = counts
    return factor


def _single_column_strata_arrays(
    name: str,
    source: Any,
    *,
    shortlabel: bool | None = None,
    na_group: bool = False,
) -> tuple[np.ndarray, list[str], list[int], bool] | None:
    """Fast single-column strata coding in NumPy without ``_core.strata`` list roundtrips."""

    declared = _categories(source)
    if declared is not None:
        cat_codes = _category_codes(source, declared)
        if cat_codes is None:
            return None
        n_decl = len(declared)
        na_mask = cat_codes < 0
        has_na = bool(na_mask.any())
        present = cat_codes[~na_mask] if has_na else cat_codes
        bc = (
            np.bincount(present, minlength=n_decl)
            if len(cat_codes)
            else np.zeros(n_decl, dtype=np.intp)
        )
        nz = np.flatnonzero(bc)
        use_short = True if shortlabel is None else shortlabel
        raw_levels = [_as_character(declared[idx]) for idx in nz.tolist()]
        out_counts = bc[nz].astype(np.int64, copy=False).tolist()
        if len(nz) == n_decl:
            codes_i32 = cat_codes.astype(np.int32, copy=True)
        else:
            lut = np.full(n_decl, -1, dtype=np.int32)
            lut[nz] = np.arange(len(nz), dtype=np.int32)
            codes_i32 = np.where(na_mask, -1, lut[np.maximum(cat_codes, 0)]).astype(
                np.int32, copy=False
            )
    else:
        array = _numeric_ndarray(source)
        if array is None:
            return None
        codes_i32, levels_arr, counts_arr, has_na = _numeric_factor_arrays(array)
        use_short = False if shortlabel is None else shortlabel
        raw_levels = [_as_character(value) for value in levels_arr.tolist()]
        out_counts = counts_arr.tolist()
        na_mask = codes_i32 < 0 if has_na else None

    out_levels = raw_levels if use_short else [f"{name}={lvl}" for lvl in raw_levels]
    if has_na and na_group:
        missing_mask = codes_i32 < 0 if na_mask is None else na_mask
        codes_i32 = np.where(missing_mask, len(out_levels), codes_i32).astype(np.int32, copy=False)
        out_levels.append("NA" if use_short else f"{name}=NA")
        out_counts.append(int(np.count_nonzero(missing_mask)))
        has_na = False
    return codes_i32, out_levels, out_counts, has_na


def _strata(
    columns: Sequence[tuple[str, Any]],
    *,
    shortlabel: bool | None = None,
    na_group: bool = False,
    sep: str = ", ",
    _lazy: bool = True,
) -> StrataFactor:
    """R's ``strata()`` (R/strata.R) of the named *columns*, each coded as ``factor()``
    codes it (a factor keeps its declared levels, unused ones included, which the
    ``format()`` padding of the labels counts).

    ``shortlabel=None`` is R's default: bare levels when every column is character or
    a factor.
    """

    if len(columns) == 1:
        name, source = columns[0]
        fast = _single_column_strata_arrays(name, source, shortlabel=shortlabel, na_group=na_group)
        if fast is not None:
            return _strata_factor_from_arrays(*fast)
    names = [name for name, _values in columns]
    prepared: dict[int, tuple[np.ndarray | list[int | None], list[str], bool]] = {}
    coded = []
    character_columns = []
    for _name, source in columns:
        # One source may supply several named columns, including a shared iterator.
        # Keep this cache local so later calls see mutations to reusable inputs.
        key = id(source)
        if key not in prepared:
            values = _strata_iterator(source)
            codes, levels = _factor_codes(values, "strata")
            character = _is_character(values) if shortlabel is None else False
            prepared[key] = codes, levels, character
        codes, levels, character = prepared[key]
        coded.append((codes, levels))
        character_columns.append(character)
    if len({len(codes) for codes, _levels in coded}) > 1:
        raise ValueError("all arguments must be the same length")
    if shortlabel is None:
        shortlabel = all(character_columns)
    result = _core.strata(
        names,
        [levels for _codes, levels in coded],
        [codes for codes, _levels in coded],
        na_group,
        shortlabel,
        sep,
    )
    codes_out = result.codes
    levels_out = result.levels
    labels_out = (
        None if _lazy else [None if code is None else levels_out[code] for code in codes_out]
    )
    return StrataFactor(
        codes=codes_out,
        levels=levels_out,
        labels=labels_out,
        counts=result.counts,
    )


def _complete_codes(factor: StrataFactor, message: str) -> list[int]:
    """The codes of *factor*, which a model needs without ``NA`` (*message* otherwise)."""

    arr = factor.__dict__.get("_codes_array")
    if arr is not None:
        has_na = factor.__dict__.get("_has_na")
        if has_na is True or (has_na is None and bool((arr < 0).any())):
            raise ValueError(message)
        if "codes" in factor.__dict__:
            return cast(list[int], factor.codes)
        return arr.tolist()
    if None in factor.codes:
        raise ValueError(message)
    return cast(list[int], factor.codes)


def _complete_codes_array(factor: StrataFactor, message: str) -> np.ndarray | list[int]:
    """Complete codes of *factor* as an integer array when backed by one, else a list."""

    arr = factor.__dict__.get("_codes_array")
    if arr is not None:
        has_na = factor.__dict__.get("_has_na")
        if has_na is True or (has_na is None and bool((arr < 0).any())):
            raise ValueError(message)
        return arr
    return _complete_codes(factor, message)


_complete_codes_fast = _complete_codes_array


_T = TypeVar("_T")


def cluster(x: _T) -> _T:
    """R's ``cluster`` (R/cluster.R): the identity.  Its meaning comes from the model
    formula, where ``cluster(id)`` names the groups of a robust variance."""

    return x


@dataclass(frozen=True, init=False, eq=False)
class Surv2(_SurvivalOperations):
    """R's ``Surv2``: a timeline response of ``(time, event)`` rows per subject."""

    time: tuple[float, ...]
    status: tuple[int | None, ...]
    states: tuple[str, ...]
    repeated: bool | str
    clabel: str | None

    def __init__(self, time: Any, event: Any, repeated: Any = False) -> None:
        time_values = _time_column(time, "time", "Time variable is not numeric")
        if isinstance(repeated, str):
            if repeated.lower() != "first":
                raise ValueError("invalid value for repeated option")
            repeated_value: bool | str = "first"
        elif _is_bool_like(repeated):
            repeated_value = bool(repeated)
        else:
            raise ValueError("invalid value for repeated option")
        event, levels = _event_input(
            event, len(time_values), "Time and event are different lengths"
        )
        states: tuple[str, ...] = ()
        clabel: str | None = None
        if levels is not None:
            status, states, clabel = _mstate_status(event, levels=levels)
        else:
            status = _binary_status(event, "event")
        object.__setattr__(self, "time", tuple(time_values))
        object.__setattr__(self, "status", tuple(status))
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "repeated", repeated_value)
        object.__setattr__(self, "clabel", clabel)

    def __len__(self) -> int:
        return len(self.time)

    def __getitem__(self, index: Any) -> Surv2:
        """R's ``x[i]`` with Python's zero-based positions, slices or a logical mask."""

        return self.subset(_index_rows(index, len(self)))

    def as_matrix(self) -> list[list[float | int | None]]:
        """Extract the time and normalized status columns for explicit numeric use."""
        return [list(row) for row in zip(self.time, self.status, strict=True)]

    def subset(self, indices: Sequence[int]) -> Surv2:
        """R's ``x[i]`` on a ``Surv2`` object."""

        rows = list(indices)
        return Surv2._from_normalized(
            time=tuple(map(self.time.__getitem__, rows)),
            status=tuple(map(self.status.__getitem__, rows)),
            states=self.states,
            repeated=self.repeated,
            clabel=self.clabel,
        )

    @classmethod
    def _from_normalized(
        cls,
        *,
        time: Sequence[float],
        status: Sequence[int | None],
        states: Sequence[str] = (),
        repeated: bool | str = False,
        clabel: str | None = None,
    ) -> Surv2:
        result = object.__new__(cls)
        object.__setattr__(result, "time", tuple(time))
        object.__setattr__(result, "status", tuple(status))
        object.__setattr__(result, "states", tuple(states))
        object.__setattr__(result, "repeated", repeated)
        object.__setattr__(result, "clabel", clabel)
        return result

    def replace_times(self, *, time: Sequence[float]) -> Surv2:
        """The same response with its time column replaced (``aeqSurv``)."""

        result = copy.copy(self)
        object.__setattr__(result, "time", tuple(time))
        return result


def _repeated_option(repeated: Any) -> str:
    """R's ``repeated`` option (``FALSE``, ``TRUE`` or ``"first"``) as the
    ``surv2counting`` kernel spells it."""

    if isinstance(repeated, str) and repeated.lower() == "first":
        return "first"
    if _is_bool_like(repeated):
        return "true" if repeated else "false"
    raise ValueError("invalid value for repeated option")
