"""``survfit`` and its methods, mirroring R's ``survfit.formula`` and its helpers.

``survfit`` builds the model frame (response, curve factor, weights, id, cluster, istate) the
way ``survfit.formula`` does and hands it to one of the three engines: ``survfitKM`` (right
censored or counting-process data), ``survfitAJ`` (multi-state data) or ``survfitTurnbull``
(interval censored data).  ``survfit0``, ``summary.survfit``, ``quantile.survfit``,
``aggregate.survfit`` and ``survfit_confint`` are thin wrappers over their Rust ports.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar, overload

import numpy as np

from .. import _survival as _core
from ._coerce import (
    _encode_labels,
    _factor,
    _finite_float,
    _first_argument,
    _float_or_nan,
    _float_vector,
    _floats_or_nan,
    _integer_scalar,
    _is_bool_like,
    _is_missing_value,
    _label_levels,
    _match_string_arg,
    _materialize_labels,
    _mstate_categories,
    _mstate_event_label,
    _numeric_ndarray,
    _pop_dotted_keyword,
    _r_factor,
    _scalar_or_vector,
    _select_rows,
    _start_time_value,
    _strata_value_label,
    _subset_indices,
    _subset_optional_sequence,
    _warn_outside_package,
)
from ._coxph import ClogitModel, CoxphModel, survfit_coxph
from ._coxphms import CoxphmsModel, survfit_coxphms
from ._formula import (
    _apply_formula_na_action,
    _column_source,
    _covariate_term_name,
    _formula_cluster_values,
    _formula_response_spec,
    _na_action_record,
    _parse_formula,
    _prepare_formula_inputs,
    _strata_term_values,
    _subset_formula_inputs,
    _term_values,
    _timeline_counting,
    _timeline_response,
    _without_survival_namespace,
)
from ._names import _make_unique
from ._surv import (
    Surv,
    Surv2,
    _apply_surv_na_action,
    _complete_codes_array,
    _single_column_strata_arrays,
    _strata,
    _subset_surv,
    is_na_surv,
)
from ._types import (
    _MISSING,
    CoxSurvfitMultiStateResult,
    CoxSurvfitResult,
    NaAction,
    NamedMatrix,
    QuantileSurvfitResult,
    SummarySurvfitCoxmsResult,
    SummarySurvfitResult,
    SurvfitCall,
    SurvfitInfluenceMatrix,
    SurvfitMultiStateResult,
    SurvfitResult,
    _InteractionTerm,
    _ModelClusterTerm,
    _ModelCovariateTerm,
    _ModelOffsetTerm,
    _ModelStrataTerm,
    _present_curve,
    _stored_curve,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
    from numpy.typing import NDArray

_CONF_TYPES = ("log", "log-log", "plain", "none", "logit", "arcsin")
_CONF_LOWER = ("usual", "peto", "modified")
_SURVFIT_TYPES = ("kaplan-meier", "fleming-harrington", "fh2")
_SPECIALS = ("weights", "id", "cluster", "istate")


_KM_LAZY_LOCK = threading.Lock()
_KM_UNSET = object()
_KM_NO_DEFAULT = object()
_KM_LAZY_FIELDS = (
    "time",
    "n_risk",
    "n_event",
    "n_censor",
    "surv",
    "cumhaz",
    "n_enter",
    "std_err",
    "std_chaz",
    "lower",
    "upper",
)


def _identity(value: Any) -> Any:
    return value


class _EngineLazyList:
    """Lazy view of a vector getter on ``_core.SurvfitKMResult``."""

    __slots__ = ("_engine", "_attr", "_value")

    def __init__(self, engine: Any, attr: str) -> None:
        self._engine = engine
        self._attr = attr
        self._value: Any = _KM_UNSET

    def get(self) -> Any:
        value = self._value
        if value is not _KM_UNSET:
            return value
        with _KM_LAZY_LOCK:
            value = self._value
            if value is _KM_UNSET:
                value = getattr(self._engine, self._attr)
                self._value = value
            return value

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        if self._value is not _KM_UNSET:
            return (_identity, (self._value,))
        return (_EngineLazyList, (self._engine, self._attr))

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        return copy.deepcopy(self.get(), memo)


def _lazy_km_list(engine: Any, attr: str) -> Any:
    """Wrap an engine vector getter for lazy storage on ``SurvfitResult``."""

    return _EngineLazyList(engine, attr)


class _LazyKMField:
    """Lazy descriptor on ``SurvfitResult`` matching ``CoxSurvfitResult._CurveField``."""

    def __init__(self, name: str, default: Any) -> None:
        self.name = name
        self.default = default

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            if self.default is _KM_NO_DEFAULT:
                raise AttributeError(self.name)
            return self.default
        value = instance.__dict__.get(self.name)
        return value.get() if isinstance(value, _EngineLazyList) else value

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__[self.name] = value


def _install_km_lazy_fields(cls: type[SurvfitResult]) -> None:
    defaults = {item.name: item.default for item in dataclasses.fields(cls)}
    for name in _KM_LAZY_FIELDS:
        default = defaults[name]
        setattr(cls, name, _LazyKMField(name, _KM_NO_DEFAULT if default is MISSING else default))


_install_km_lazy_fields(SurvfitResult)


@dataclass(frozen=True)
class _SurvfitData:
    """What ``survfit.formula`` extracts from its model frame before dispatching.

    ``x_codes`` is the 0-based curve of each row and ``x_levels`` the curve labels (R's
    ``X <- strata(mf[ll])``); ``model`` is the model frame itself, stored on the result so
    that ``residuals.survfit`` can re-read it.
    """

    y: Surv
    x_codes: np.ndarray | list[int] | None
    x_levels: list[str]
    weights: list[float] | None
    id: Sequence[Any] | None
    cluster: Sequence[Any] | None
    istate: Sequence[Any] | None
    model: dict[str, Any]
    terms: tuple[str, ...]
    na_action: NaAction | None = None

    @property
    def n_curves(self) -> int:
        return len(self.x_levels)

    @property
    def strata_codes(self) -> np.ndarray | list[int] | None:
        return self.x_codes if self.n_curves > 1 else None

    def id_codes(self) -> list[int] | None:
        """``factor(id, unique(id))`` as 0-based codes: subjects in order of appearance."""

        return None if self.id is None else _encode_labels(self.id, "id")

    def cluster_codes(self) -> list[int] | None:
        return None if self.cluster is None else _encode_labels(self.cluster, "cluster")

    def id_labels(self) -> list[int] | None:
        """The ids for an engine that numbers them by first appearance itself."""

        return None if self.id is None else _engine_labels(self.id, "id")

    def cluster_labels(self) -> list[int] | None:
        """The clusters for an engine that numbers them by first appearance itself."""

        return None if self.cluster is None else _engine_labels(self.cluster, "cluster")

    def clname(self) -> tuple[Any, ...] | None:
        """``survfitKM``'s ``clname``: the cluster (else id) levels the engine's codes index.

        ``None`` when there is neither: the engine then labels the rows ``1..n`` itself.
        """

        labels = self.id if self.cluster is None else self.cluster
        return None if labels is None else _label_levels(labels, "cluster")

    def istate_labels(self) -> tuple[list[str] | None, list[str] | None]:
        """The starting states as strings and, for a factor, its level order."""

        if self.istate is None:
            return None, None
        categories = _mstate_categories(self.istate)
        levels = None if categories is None else [_mstate_event_label(v) for v in categories]
        return [_mstate_event_label(value) for value in self.istate], levels


def _curve_factor(
    columns: dict[str, Any], n: int, *, shortlabel: bool = False
) -> tuple[np.ndarray | list[int] | None, list[str]]:
    """``X <- strata(mf[ll])``, or ``factor(rep(1, n))`` for ``~ 1``."""

    if not columns:
        return None, ["1"]
    if len(columns) == 1:
        (name, source) = next(iter(columns.items()))
        fast = _single_column_strata_arrays(name, source, shortlabel=shortlabel, na_group=False)
        if fast is not None:
            codes_i32, levels, _counts, has_na = fast
            if len(codes_i32) != n:
                raise ValueError("formula columns must have the same length as the Surv response")
            if has_na:
                raise ValueError("missing values in the grouping variables")
            return codes_i32, levels
    factor = _strata(list(columns.items()), shortlabel=shortlabel)
    if len(factor) != n:
        raise ValueError("formula columns must have the same length as the Surv response")
    return _complete_codes_array(factor, "missing values in the grouping variables"), factor.levels


def _engine_labels(values: Sequence[Any], name: str) -> list[int]:
    """Labels for an engine that numbers them by first appearance (``match(x, unique(x))``)
    itself: plain 64-bit integers pass as they are, which saves numbering them here; other
    labels pass as their codes."""

    # The type test is exact (``bool`` and NumPy integers are numbered here), so the
    # shortcut relies on ``_aligned`` materializing integer columns as Python ints.
    if set(map(type, values)) == {int} and -(2**63) <= min(values) <= max(values) < 2**63:
        return list(values)
    return _encode_labels(values, name)


def _case_weights(weights: Any | None, n: int) -> list[float] | None:
    if weights is None:
        return None
    try:
        values = _float_vector(weights, "weights")
    except (TypeError, ValueError) as exc:
        raise TypeError("weights must be numeric") from exc
    if len(values) != n:
        raise ValueError("weights must have the same length as the Surv response")
    array = np.asarray(values)
    if not np.isfinite(array).all():
        raise ValueError("weights must be finite")
    if (array < 0.0).any():
        raise ValueError("weights must be non-negative")
    return values


def _aligned(values: Any | None, n: int, name: str) -> Sequence[Any] | None:
    if values is None:
        return None
    materialized = _materialize_labels(values, name)
    if len(materialized) != n:
        raise ValueError(f"{name} must have the same length as the Surv response")
    array = _numeric_ndarray(values)
    missing = (
        bool(array.dtype.kind == "f" and np.isnan(array).any())
        if array is not None
        else any(_is_missing_value(value) for value in materialized)
    )
    if missing:
        raise ValueError(f"{name} contains missing values")
    if _mstate_categories(values) is not None:
        return _r_factor(materialized, _mstate_categories(values))
    return materialized


def _survfit_data(
    response: Surv,
    response_name: str,
    columns: dict[str, Any],
    extras: dict[str, Any],
    *,
    shortlabel: bool = False,
    na_action: NaAction | None = None,
) -> _SurvfitData:
    """Assemble the model frame and the curve factor from the response and its columns.

    ``extras`` holds the special arguments (``weights``, ``id``, ``cluster``, ``istate``),
    ``columns`` the grouping terms; ``shortlabel`` gives the curves bare level labels.
    """

    n = len(response)
    if n == 0:
        raise ValueError("data set has no non-missing observations")
    x_codes, levels = _curve_factor(columns, n, shortlabel=shortlabel)
    model: dict[str, Any] = {response_name: response, **columns}
    aligned = {name: _aligned(extras[name], n, name) for name in _SPECIALS}
    for name, values in aligned.items():
        if values is not None:
            model[f"({name})"] = values
    return _SurvfitData(
        y=response,
        x_codes=x_codes,
        x_levels=levels,
        weights=_case_weights(aligned["weights"], n),
        id=aligned["id"],
        cluster=aligned["cluster"],
        istate=aligned["istate"],
        model=model,
        terms=tuple(columns),
        na_action=na_action,
    )


def _formula_model_frame(
    formula: str,
    data: Any,
    *,
    subset: Any | None,
    na_action: str | None,
    extras: dict[str, Any],
) -> _SurvfitData:
    """``model.frame(formula, data, weights, subset, na.action, id, cluster, istate)``;
    timeline data (a ``Surv2`` response) is converted before the ``na.action``, as
    survfit.R does."""

    data, extras = _prepare_formula_inputs(data, subset=subset, **extras)
    subset = extras.pop("subset")
    response_name = _formula_response_spec(formula, data).name
    extras = {
        name: _column_source(data, values) if isinstance(values, str) else values
        for name, values in extras.items()
    }
    if _timeline_response(formula, data):
        formula, data, extras = _timeline_counting(formula, data, subset, extras)
    elif subset is not None:
        data, extras = _subset_formula_inputs(formula, data, subset, **extras)
    data, extras, removed = _apply_formula_na_action(formula, data, na_action, **extras)
    response, terms = _parse_formula(formula, data)
    n = len(response)

    cluster_terms = [term for term in terms.model_terms if isinstance(term, _ModelClusterTerm)]
    if cluster_terms:
        if extras["cluster"] is not None:
            raise ValueError("cluster appears as both an argument and a model term")
        if len(cluster_terms) > 1:
            raise ValueError("can not have two cluster terms")
        _warn_outside_package(
            "use of cluster() in a formula is deprecated; use the 'cluster' argument to the "
            "survfit function",
            DeprecationWarning,
        )
        extras["cluster"] = _formula_cluster_values(data, terms, n)
    if terms.offsets:
        _warn_outside_package("Offset term ignored")

    columns: dict[str, Any] = {}
    for model_term in terms.model_terms:
        if isinstance(model_term, _ModelCovariateTerm):
            term = model_term.term
            if isinstance(term, _InteractionTerm):
                raise ValueError("Interaction terms are not valid for this function")
            plain = term.transform is None and term.arithmetic is None and term.call is None
            values = _column_source(data, term.column) if plain else _term_values(data, term, n)
            columns[_covariate_term_name(term)] = values
        elif isinstance(model_term, _ModelStrataTerm):
            name = model_term.spec.call
            columns[name] = _strata_term_values(data, model_term.spec)
        elif not isinstance(model_term, _ModelOffsetTerm | _ModelClusterTerm):
            raise ValueError(f"unsupported survfit formula term {model_term!r}")
    return _survfit_data(
        response, response_name, columns, extras, na_action=_na_action_record(na_action, removed)
    )


def _surv_model_frame(
    response: Surv,
    *,
    group: Any | None,
    subset: Any | None,
    na_action: str | None,
    extras: dict[str, Any],
) -> _SurvfitData:
    """The model frame of ``survfit(Surv(...), group = )``: the Surv object is the response."""

    _, aligned = _prepare_formula_inputs(None, group=group, subset=subset, **extras)
    group = aligned.pop("group")
    subset = aligned.pop("subset")
    extras = aligned
    if subset is not None:
        indices = _subset_indices(subset, len(response))
        response = _subset_surv(response, indices)
        group = _subset_optional_sequence(group, indices, "group")
        extras = {
            name: _subset_optional_sequence(values, indices, name)
            for name, values in extras.items()
        }
    response, aligned, removed = _apply_surv_na_action(
        response, na_action, "survfit inputs", group=group, **extras
    )
    group = aligned.pop("group")
    columns = {} if group is None else {"group": group}
    return _survfit_data(
        response,
        "response",
        columns,
        aligned,
        shortlabel=True,
        na_action=_na_action_record(na_action, removed),
    )


def _survfit_data_from_fit(fit: SurvfitResult | SurvfitMultiStateResult) -> _SurvfitData:
    """Re-read the model frame of a fit, as ``residuals.survfit`` does with ``model.frame``."""

    model = fit.model
    if model is None:
        raise ValueError("the survfit object has no model frame")
    response_name = next((name for name, value in model.items() if isinstance(value, Surv)), None)
    if response_name is None:
        raise ValueError("the model frame of the survfit object has no Surv response")
    columns = {name: model[name] for name in fit.call.terms}
    extras: dict[str, Any] = {name: model.get(f"({name})") for name in _SPECIALS}
    data = _survfit_data(
        model[response_name], response_name, columns, extras, na_action=fit.na_action
    )
    if 0 in fit.n:
        raise ValueError("start.time has removed all the observations from at least one curve")
    if len(fit.strata_names or ["1"]) != data.n_curves:
        raise ValueError("the model frame does not match the curves of the fit")
    return data


def _logical(value: Any, message: str) -> bool:
    if not _is_bool_like(value):
        raise ValueError(message)
    return bool(value)


def _survfit_type_codes(type_: Any, stype: Any, ctype: Any) -> tuple[int, int]:
    """R's old-style ``type`` or the ``stype``/``ctype`` arguments as ``(stype, ctype)``."""

    if type_ is not None:
        if not isinstance(type_, str):
            raise ValueError("type argument must be character")
        matched = _match_string_arg(type_, "type", _SURVFIT_TYPES, "invalid value for 'type'")
        return {"kaplan-meier": (1, 1), "fleming-harrington": (2, 1), "fh2": (2, 2)}[matched]
    if isinstance(ctype, bool) or ctype not in (1, 2):
        raise ValueError("ctype must be 1 or 2")
    if isinstance(stype, bool) or stype not in (1, 2):
        raise ValueError("stype must be 1 or 2")
    return int(stype), int(ctype)


def _match_arg(value: Any, name: str, choices: Sequence[str]) -> str:
    quoted = ", ".join(f'"{choice}"' for choice in choices)
    return _match_string_arg(value, name, choices, f"'{name}' should be one of {quoted}")


def _conf_arguments(conf_int: Any, conf_type: Any, conf_lower: Any) -> tuple[float, str, str]:
    """``match.arg`` on conf.type / conf.lower; ``conf.int = FALSE`` means no interval."""

    conf_type = _match_arg(conf_type, "conf.type", _CONF_TYPES)
    conf_lower = _match_arg(conf_lower, "conf.lower", _CONF_LOWER)
    if _is_bool_like(conf_int):
        if not conf_int:
            conf_type = "none"
        conf_int = 0.95
    return _finite_float(conf_int, "conf.int"), conf_type, conf_lower


def _influence_level(influence: Any) -> int:
    """``influence``: TRUE/FALSE (all or nothing) or 0..3."""

    if _is_bool_like(influence):
        return 3 if influence else 0
    if isinstance(influence, int | float):
        if influence not in (0, 1, 2, 3):
            raise ValueError("influence argument must be 0, 1, 2, or 3")
        return int(influence)
    raise ValueError("influence argument must be numeric or logical")


def survfit(
    response: Any = _MISSING,
    data: Any | None = None,
    weights: Any | None = None,
    subset: Any | None = None,
    na_action: str | None = "na.omit",
    stype: int | None = None,
    ctype: int | None = None,
    id: Any | None = None,
    cluster: Any | None = None,
    robust: Any | None = None,
    istate: Any | None = None,
    timefix: Any = True,
    etype: Any | None = None,
    model: Any = False,
    error: Any | None = None,
    entry: Any = False,
    time0: Any = False,
    *,
    group: Any | None = None,
    newdata: Any | None = None,
    se_fit: Any | None = None,
    conf_int: Any = 0.95,
    conf_type: str = "log",
    conf_lower: str = "usual",
    start_time: Any | None = None,
    influence: Any = False,
    p0: Any | None = None,
    type: str | None = None,
    reverse: Any = False,
    censor: Any = True,
    individual: Any | None = None,
    **kwargs: Any,
) -> SurvfitResult | SurvfitMultiStateResult | CoxSurvfitResult | CoxSurvfitMultiStateResult:
    """R's ``survfit``: Kaplan-Meier / Fleming-Harrington, Aalen-Johansen or Turnbull curves.

    ``response`` is a formula string (``"Surv(time, status) ~ sex"``) evaluated in ``data``, a
    ``Surv`` object (``group`` gives the curves), or a fitted Cox model (``survfit.coxph``, with
    ``newdata``, ``censor`` and ``individual``), or a square matrix of transition
    curves (``survfit.matrix``). Matrix cells are ordinary fitted curves or ``None``;
    ``p0`` supplies starting probabilities, ``method="discrete"`` or ``"matexp"``
    selects the update, and ``states=`` optionally names the states. A named ``p0``
    dictionary also supplies state names. The other arguments are those of
    ``survfit.formula`` and of the engine it dispatches to; the R spellings ``se.fit``,
    ``conf.int``, ``conf.type``, ``conf.lower``, ``start.time`` and ``na.action`` are accepted
    as keywords.  ``stype`` and ``ctype`` default per method as in R (1/1 for
    ``survfit.formula``, 2 and the tie method for ``survfit.coxph``).  ``reverse`` estimates
    the censoring distribution (the engine's option).  The model frame is kept on the result
    for ``residuals.survfit`` / ``pseudo`` whatever ``model`` says, as R re-reads it through
    ``model.frame``.
    """

    response = _first_argument(response, kwargs, "response", "formula", "survfit")
    response = _without_survival_namespace(response)

    se_fit = _pop_dotted_keyword(kwargs, "se.fit", "se_fit", se_fit, None)
    conf_int = _pop_dotted_keyword(kwargs, "conf.int", "conf_int", conf_int, 0.95)
    conf_type = _pop_dotted_keyword(kwargs, "conf.type", "conf_type", conf_type, "log")
    conf_lower = _pop_dotted_keyword(kwargs, "conf.lower", "conf_lower", conf_lower, "usual")
    start_time = _pop_dotted_keyword(kwargs, "start.time", "start_time", start_time, None)
    na_action = _pop_dotted_keyword(kwargs, "na.action", "na_action", na_action, "na.omit")
    if (isinstance(response, np.ndarray) and response.ndim == 2) or (
        isinstance(response, list | tuple)
        and response
        and isinstance(response[0], list | tuple | np.ndarray)
    ):
        method = kwargs.pop("method", "discrete")
        states = kwargs.pop("states", None)
        if kwargs:
            raise TypeError(
                f"survfit got unexpected keyword argument(s): {', '.join(sorted(kwargs))}"
            )
        if data is not None and p0 is not None:
            raise TypeError("p0 was supplied both positionally and by keyword")
        return _survfit_matrix(
            response, data if p0 is None else p0, method, start_time, states, time0
        )
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"survfit got unexpected keyword argument(s): {unexpected}")
    if isinstance(response, ClogitModel):
        raise ValueError("predicted survival curves are not defined for a clogit model")
    if isinstance(response, CoxphmsModel):
        _logical(model, "model must be TRUE/FALSE")
        return survfit_coxphms(
            response,
            data if newdata is None else newdata,
            **({} if se_fit is None else {"se_fit": se_fit}),
            conf_int=conf_int,
            individual=False if individual is None else individual,
            stype=stype,
            ctype=ctype,
            conf_type=conf_type,
            censor=censor,
            start_time=start_time,
            id=id,
            influence=influence,
            na_action=na_action,
            type=type,
            p0=p0,
            time0=time0,
        )
    if isinstance(response, CoxphModel):
        _logical(model, "model must be TRUE/FALSE")
        return survfit_coxph(
            response,
            data if newdata is None else newdata,
            se_fit=se_fit,
            conf_int=conf_int,
            individual=individual,
            stype=stype,
            ctype=ctype,
            conf_type=conf_type,
            censor=censor,
            start_time=start_time,
            id=id,
            type=type,
        )
    se_fit = True if se_fit is None else se_fit
    if newdata is not None:
        raise ValueError("newdata is only used with a fitted Cox model")
    if individual is not None:
        raise ValueError("individual is only used with a fitted Cox model")
    if type is not None and (stype is not None or ctype is not None):
        raise ValueError(
            "cannot have both an old-style 'type' argument and the stype/ctype arguments "
            "that replaced it"
        )
    if stype is None:
        stype = 1
    if ctype is None:
        ctype = 1
    if response is None:
        raise ValueError("a formula argument is required")
    if not _is_bool_like(timefix):
        raise ValueError("invalid value for timefix option")
    if etype is not None:
        raise ValueError(
            "the etype argument is no longer supported, use a factor as the status variable"
        )
    time0 = _logical(time0, "time0 must be TRUE/FALSE")
    entry = _logical(entry, "entry argument must be TRUE/FALSE")
    _logical(model, "model must be TRUE/FALSE")

    extras = {"weights": weights, "id": id, "cluster": cluster, "istate": istate}
    if isinstance(response, str):
        frame = _formula_model_frame(
            response, data, subset=subset, na_action=na_action, extras=extras
        )
    elif isinstance(response, Surv):
        frame = _surv_model_frame(
            response, group=group, subset=subset, na_action=na_action, extras=extras
        )
    else:
        raise TypeError("response must be a survival object")

    common = {
        "se_fit": se_fit,
        "conf_int": conf_int,
        "conf_type": conf_type,
        "conf_lower": conf_lower,
        "start_time": start_time,
        "type_": type,
        "robust": robust,
        "timefix": bool(timefix),
        "id_name": id if isinstance(id, str) else None,
    }
    surv_type = frame.y.type
    if surv_type in {"left", "interval", "interval2"}:
        return _survfitTurnbull(frame, **common)
    if surv_type in {"right", "counting"}:
        return _survfitKM(
            frame,
            stype=stype,
            ctype=ctype,
            influence=influence,
            entry=entry,
            reverse=reverse,
            **common,
        )
    return _survfitAJ(
        frame,
        stype=stype,
        ctype=ctype,
        influence=influence,
        entry=entry,
        p0=p0,
        time0=time0,
        **common,
    )


def _km_engine(
    frame: _SurvfitData,
    *,
    stype: Any,
    ctype: Any,
    type_: Any,
    se_fit: Any,
    conf_int: Any,
    conf_type: Any,
    conf_lower: Any,
    start_time: Any,
    robust: Any,
    influence: Any,
    entry: bool,
    reverse: Any,
    timefix: bool,
    id_name: str | None,
) -> tuple[_core.SurvfitKMResult, SurvfitCall, tuple[Any, ...] | None]:
    """Shared KM argument checks and one native call for all curves."""

    stype, ctype = _survfit_type_codes(type_, stype, ctype)
    conf_int, conf_type, conf_lower = _conf_arguments(conf_int, conf_type, conf_lower)
    se_fit = _logical(se_fit, "se.fit must be TRUE/FALSE")
    reverse = _logical(reverse, "reverse must be TRUE/FALSE")
    influence = _influence_level(influence)
    if robust is not None:
        robust = _logical(robust, "robust must be TRUE/FALSE")
        if frame.cluster is not None and not robust:
            _warn_outside_package("cluster specified with robust=FALSE, cluster ignored")
        if influence > 0 and not robust:
            _warn_outside_package("robust=FALSE implies influence=FALSE")
    start = _start_time_value(start_time, allow_infinite=True)
    # The engine numbers the labels itself, but names influence rows by the label codes.
    engine = _core.survfitkm(
        frame.y._time_array(),
        frame.y._event_array(),
        start=frame.y._start_array(),
        weights=frame.weights,
        strata=frame.strata_codes,
        id=frame.id_codes() if influence else frame.id_labels(),
        cluster=frame.cluster_codes() if influence else frame.cluster_labels(),
        stype=stype,
        ctype=ctype,
        se_fit=se_fit,
        conf_int=conf_int,
        conf_type=conf_type,
        conf_lower=conf_lower,
        start_time=start,
        robust=robust,
        influence=influence,
        entry=entry,
        timefix=timefix,
        reverse=reverse,
    )
    call = SurvfitCall(frame.terms, stype, ctype, timefix, start, id=id_name, type=type_)
    clname = (
        frame.clname()
        if engine.influence_surv is not None or engine.influence_chaz is not None
        else None
    )
    return engine, call, clname


def _survfitKM(frame: _SurvfitData, **options: Any) -> SurvfitResult:
    """Build a formula-model result from the shared engine output."""
    engine, call, clname = _km_engine(frame, **options)
    labels = _curve_labels(engine, frame.x_levels)
    return _km_result(
        engine, labels, call, frame.model, options["se_fit"], clname, na_action=frame.na_action
    )


def _curve_labels(
    engine: _core.SurvfitKMResult | _core.SurvfitAJResult, levels: Sequence[str]
) -> list[str]:
    """The label of each curve the engine fitted, in its order (``levels[strata_codes]``).

    A curve that ``start.time`` emptied keeps its ``n`` of 0 but is not fitted, so the
    engine's ``strata`` is shorter than ``levels``.
    """

    codes = engine.strata_codes
    return list(levels) if codes is None else [levels[code] for code in codes]


def _strata_table(
    engine: _core.SurvfitKMResult | _core.SurvfitAJResult, labels: Sequence[str]
) -> dict[str, int] | None:
    """R's named ``strata`` vector, ``temp$strata[temp$strata > 0]``, from the fitted curves."""

    if engine.strata is None:
        return None
    return {label: int(size) for label, size in zip(labels, engine.strata, strict=True) if size > 0}


def _named_influence(
    influence: list[_core.SurvfitInfluence] | None, clname: Sequence[Any] | None
) -> list[SurvfitInfluenceMatrix] | None:
    """The engine's influence matrices, their rows named ``clname[code]`` as R names them."""

    if influence is None:
        return None
    return [SurvfitInfluenceMatrix(curve, clname) for curve in influence]


def _km_result(
    engine: _core.SurvfitKMResult,
    labels: Sequence[str],
    call: SurvfitCall,
    model: dict[str, Any] | None,
    se_fit: bool,
    clname: Sequence[Any] | None,
    *,
    time0: bool = False,
    na_action: NaAction | None = None,
) -> SurvfitResult:
    """A ``survfit`` object from the engine output; ``se.fit = FALSE`` drops the se parts.

    ``clname`` names the rows of the influence matrices (``_SurvfitData.clname``).
    """

    return SurvfitResult(
        n=[int(value) for value in engine.n],
        time=_lazy_km_list(engine, "time"),
        n_risk=_lazy_km_list(engine, "n_risk"),
        n_event=_lazy_km_list(engine, "n_event"),
        n_censor=_lazy_km_list(engine, "n_censor"),
        surv=_lazy_km_list(engine, "surv"),
        cumhaz=_lazy_km_list(engine, "cumhaz"),
        type=engine.type,
        t0=engine.t0,
        n_enter=_lazy_km_list(engine, "n_enter"),
        counts=engine.counts,
        std_err=_lazy_km_list(engine, "std_err") if se_fit else None,
        std_chaz=_lazy_km_list(engine, "std_chaz") if se_fit else None,
        lower=_lazy_km_list(engine, "lower") if se_fit else None,
        upper=_lazy_km_list(engine, "upper") if se_fit else None,
        strata=_strata_table(engine, labels),
        n_id=None if engine.n_id is None else [int(value) for value in engine.n_id],
        logse=engine.logse if se_fit else None,
        conf_int=engine.conf_int if se_fit else None,
        conf_type=engine.conf_type if se_fit else None,
        conf_lower=engine.conf_lower if se_fit and engine.conf_lower != "usual" else None,
        influence_surv=_named_influence(engine.influence_surv, clname),
        influence_chaz=_named_influence(engine.influence_chaz, clname),
        time0=time0,
        call=call,
        model=model,
        engine=engine,
        na_action=na_action,
    )


def _survfitAJ(
    frame: _SurvfitData,
    *,
    stype: Any,
    ctype: Any,
    type_: Any,
    se_fit: Any,
    conf_int: Any,
    conf_type: Any,
    conf_lower: Any,
    start_time: Any,
    robust: Any,
    influence: Any,
    entry: bool,
    p0: Any | None,
    timefix: bool,
    time0: bool,
    id_name: str | None,
) -> SurvfitMultiStateResult:
    """``survfitAJ``: the Aalen-Johansen estimate of the probability in state."""

    stype, ctype = _survfit_type_codes(type_, stype, ctype)
    if stype != 1 or ctype != 1:
        _warn_outside_package("only stype=1, ctype=1 implimented for multi-state data")
    conf_int, conf_type, conf_lower = _conf_arguments(conf_int, conf_type, conf_lower)
    if conf_lower != "usual":
        _warn_outside_package("conf.lower is ignored for multi-state data")
    se_fit = _logical(se_fit, "se.fit must be TRUE/FALSE")
    if robust is not None and not _logical(robust, "robust must be TRUE/FALSE"):
        raise ValueError("multi-state survfit supports only a robust variance")
    if frame.id is None and frame.y.start is not None:
        raise ValueError("id statement is required")
    if p0 is not None:
        p0 = _float_vector(p0, "p0")
        if abs(sum(p0) - 1.0) > 1.5e-8 * max(1.0, abs(sum(p0))):
            raise ValueError("p0 must be a numeric vector that adds to 1")
    istate, istate_levels = frame.istate_labels()
    start = _start_time_value(start_time)
    if frame.id is not None and frame.cluster is not None:
        cluster_of: dict[Any, Any] = {}
        if any(
            cluster_of.setdefault(subject, cluster) != cluster
            for subject, cluster in zip(frame.id, frame.cluster, strict=True)
        ):
            _warn_outside_package("an id value appears on more than one cluster")
    engine = _core.survfitaj(
        frame.y._time_array(),
        frame.y._event_array(),
        list(frame.y.states),
        start=frame.y._start_array(),
        weights=frame.weights,
        strata=frame.strata_codes,
        id=frame.id_labels(),
        istate=istate,
        istate_levels=istate_levels,
        cluster=frame.cluster_labels(),
        se_fit=se_fit,
        conf_int=conf_int,
        conf_type=conf_type,
        influence=_influence_level(influence) > 0,
        start_time=start,
        p0=p0,
        entry=entry,
        time0=time0,
        timefix=timefix,
    )
    call = SurvfitCall(frame.terms, stype, ctype, timefix, start, p0=p0, id=id_name, type=type_)
    labels = _curve_labels(engine, frame.x_levels)
    return _aj_result(
        engine,
        labels,
        call,
        frame.model,
        se_fit,
        time0=time0,
        clabel=frame.y.clabel,
        na_action=frame.na_action,
    )


def _compact_transitions(
    table: Sequence[Sequence[float]], states: Sequence[str], clabel: str | None = None
) -> NamedMatrix:
    """``survcheck2``'s transitions table: drop empty columns and never-occurring states.

    The engine's table is ``states x (states + censored)``; R keeps the columns with a
    transition and the rows of states that occur at all (as a source or a target).
    """

    n_states = len(states)
    columns = [*states, f"({clabel})" if clabel is not None else "(censored)"]
    keep_columns = [j for j in range(n_states + 1) if any(row[j] > 0 for row in table)]
    keep_rows = [i for i in range(n_states) if sum(table[i]) + sum(row[i] for row in table) > 0]
    return NamedMatrix(
        rownames=[states[i] for i in keep_rows],
        colnames=[columns[j] for j in keep_columns],
        values=[[float(table[i][j]) for j in keep_columns] for i in keep_rows],
    )


def _aj_result(
    engine: _core.SurvfitAJResult,
    labels: Sequence[str],
    call: SurvfitCall,
    model: dict[str, Any] | None,
    se_fit: bool,
    *,
    time0: bool,
    clabel: str | None = None,
    na_action: NaAction | None = None,
) -> SurvfitMultiStateResult:
    """A ``survfitms`` object from the engine output."""

    states = list(engine.states)
    with_ci = se_fit and engine.lower is not None
    return SurvfitMultiStateResult(
        n=[int(value) for value in engine.n],
        time=engine.time,
        n_risk=engine.n_risk,
        n_event=engine.n_event,
        n_censor=engine.n_censor,
        n_transition=engine.n_transition,
        pstate=engine.pstate,
        cumhaz=engine.cumhaz,
        p0=engine.p0,
        states=states,
        hazard_names=[
            f"{source + 1}:{target + 1}"
            for source, target in zip(engine.hazard_from, engine.hazard_to, strict=True)
        ],
        transitions=_compact_transitions(engine.transitions, states, clabel)
        if engine.transitions
        else None,
        clabel=clabel,
        n_id=[int(value) for value in engine.n_id],
        type=engine.type,
        t0=engine.t0,
        n_enter=engine.n_enter,
        counts=engine.counts,
        std_err=engine.std_err if se_fit else None,
        std_chaz=engine.std_chaz if se_fit else None,
        std_auc=engine.std_auc if se_fit else None,
        se0=engine.se0 if se_fit else None,
        lower=engine.lower if se_fit else None,
        upper=engine.upper if se_fit else None,
        strata=_strata_table(engine, labels),
        logse=False if se_fit else None,
        conf_int=engine.conf_int if with_ci else None,
        conf_type=engine.conf_type if with_ci else None,
        influence_pstate=engine.influence_pstate,
        start_time=engine.start_time,
        time0=time0,
        call=call,
        model=model,
        engine=engine,
        na_action=na_action,
    )


def _interval_coding(
    y: Surv, *, timefix: bool
) -> tuple[Sequence[float], Sequence[float], list[int]]:
    """R's ``Surv(type = "interval")`` columns: time1, time2 (interval rows) and status."""

    status = y._event_codes()
    time1: Sequence[float] = y.time
    time2: Sequence[float] | None = y.time2
    if timefix:
        # Only interval rows have two endpoints. Exclude the stored placeholder
        # on other rows from the near-tie calculation, as in the native fitter.
        if time2 is not None:
            time2 = [hi if code == 3 else math.nan for hi, code in zip(time2, status, strict=True)]
        fixed = _core.aeq_surv(time1, time2)
        time1, time2 = fixed.time, fixed.time2
    if time2 is None:
        return time1, time1, [2 if value == 0 else 1 for value in status]
    return time1, time2, status


def _survfitTurnbull(
    frame: _SurvfitData,
    *,
    type_: Any,
    se_fit: Any,
    conf_int: Any,
    conf_type: Any,
    conf_lower: Any,
    start_time: Any,
    robust: Any,
    timefix: bool,
    id_name: str | None,
) -> SurvfitResult:
    """``survfitTurnbull``: the EM estimate for interval censored data, one curve per level.

    ``robust`` reaches ``survfitKM`` as in R (``None`` is its rule: robust for a curve with
    fractional pseudo-observation weights); a ``cluster`` is refused.
    """

    if type_ is not None:
        _match_string_arg(type_, "type", _SURVFIT_TYPES, "invalid value for 'type'")
    conf_int, conf_type, _conf_lower = _conf_arguments(conf_int, conf_type, conf_lower)
    se_fit = _logical(se_fit, "se.fit must be TRUE/FALSE")
    if robust is not None:
        robust = _logical(robust, "robust must be TRUE/FALSE")
    if frame.cluster is not None:
        raise ValueError("cluster is not supported for interval-censored data")
    if frame.y.start is not None:
        raise ValueError("survfitTurnbull not appropriate for counting process data")
    start = _start_time_value(start_time, allow_infinite=True)
    # survfit.formula rounds the full response before survfitTurnbull applies start.time.
    time1, time2, status = _interval_coding(frame.y, timefix=timefix and start is not None)
    strata_codes = frame.strata_codes
    levels = frame.x_levels
    weights = frame.weights
    if start is not None:
        rows = [
            row
            for row, code in enumerate(status)
            if (time2[row] if code == 3 else time1[row]) >= start
        ]
        if not rows:
            label = _strata_value_label(start)
            raise ValueError(f"start.time = {label} is greater than all time points.")
        if len(rows) != len(status):
            time1 = [time1[row] for row in rows]
            time2 = [time2[row] for row in rows]
            status = [status[row] for row in rows]
            if weights is not None:
                weights = [weights[row] for row in rows]
            if strata_codes is not None:
                strata_codes = [int(strata_codes[row]) for row in rows]
                levels = [frame.x_levels[code] for code in sorted(set(strata_codes))]
    engine = _core.turnbull(
        time1,
        time2,
        status,
        weights=weights,
        group=strata_codes,
        conf_level=conf_int,
        conf_type=conf_type,
        timefix=timefix and start is None,
        se_fit=se_fit,
        robust=robust,
    ).fit
    call = SurvfitCall(frame.terms, 1, 1, timefix, start, id=id_name)
    return _km_result(engine, levels, call, frame.model, se_fit, None, na_action=frame.na_action)


def _engine_of(x: Any) -> Any:
    if not isinstance(x, SurvfitResult | SurvfitMultiStateResult):
        raise TypeError("function requires a survfit object")
    if x.engine is None:
        raise ValueError("the survfit object was not built by survfit()")
    return x.engine


def _is_matrix(values: Any) -> bool:
    if isinstance(values, np.ndarray):
        return values.ndim == 2 and len(values) > 0
    return bool(values) and isinstance(values[0], list)


def _cox_subset_positions(
    selection: Any, count: int, labels: Sequence[str], name: str
) -> list[int]:
    if selection is None:
        return list(range(count))
    positions = []
    lookup: dict[str, int] | None = None
    for value in _scalar_or_vector(selection, name):
        if isinstance(value, str):
            if lookup is None:
                lookup = {}
                for position, label in enumerate(labels):
                    lookup.setdefault(label, position)
            if value not in lookup:
                raise ValueError(f"{name} {value!r} not matched")
            positions.append(lookup[value])
        else:
            index = _integer_scalar(value, name)
            if not 0 <= index < count:
                raise IndexError("subscript out of bounds")
            positions.append(index)
    return positions


def _subset_cox_survfit(
    x: CoxSurvfitResult,
    strata: Any | None = None,
    data: Any | None = None,
    drop: bool = True,
    curves: Any | None = None,
    _implicit: bool = False,
) -> CoxSurvfitResult:
    """Ordinary Cox curve selection; positions are zero-based and R normalizes its subscripts.

    ``curves`` is the R method's column-major single-index selection of stratum/data
    combinations. Repeated stratum labels are retained separately from unique block keys.
    """
    if not isinstance(x, CoxSurvfitResult):
        raise TypeError("ordinary Cox curve subsetting requires a CoxSurvfitResult")
    drop = _logical(drop, "drop must be TRUE/FALSE")
    if strata is None and data is None and curves is None and not _implicit:
        return x
    sizes = list(x.strata.values()) if x.strata is not None else [len(x.time)]
    starts = np.cumsum([0, *sizes]).tolist()
    names = x.strata_names
    ndata = x.ncurve
    matrix = x.has_data_margin
    if curves is not None:
        if strata is not None or data is not None:
            raise ValueError("curve indices cannot be combined with strata or data indices")
        selected = _cox_subset_positions(curves, len(sizes) * ndata, (), "curves")
        if selected == list(range(len(sizes) * ndata)):
            return x
        if not selected:
            raise ValueError("select at least one curve")
        kept_strata = [index % len(sizes) for index in selected]
        kept_data = [index // len(sizes) for index in selected]
        rows = [row for group in kept_strata for row in range(starts[group], starts[group + 1])]
        columns = [
            column
            for group, column in zip(kept_strata, kept_data, strict=True)
            for _ in range(sizes[group])
        ]

        def linear_values(name: str) -> Any:
            original = x._curve_values(name)
            if original is None or len(original) == 0:
                return original
            array = np.asarray(original)
            return [
                float(array[row, column] if array.ndim == 2 else array[row])
                for row, column in zip(rows, columns, strict=True)
            ]

        return dataclasses.replace(
            x,
            n=[x.n[group] for group in kept_strata],
            time=[x.time[row] for row in rows],
            n_risk=[x.n_risk[row] for row in rows],
            n_event=[x.n_event[row] for row in rows],
            n_censor=[x.n_censor[row] for row in rows],
            strata={str(index + 1): sizes[group] for index, group in enumerate(kept_strata)},
            strata_labels=None,
            start_time=None,
            newdata=None,
            colnames=None,
            **{
                name: linear_values(name)
                for name in ("surv", "cumhaz", "std_err", "std_chaz", "lower", "upper")
            },
        )
    if strata is not None and x.strata is None:
        raise ValueError("the curves have no strata to select")
    if data is not None and not matrix:
        raise ValueError("survfit object does not have a 'data' margin")
    kept_strata = _cox_subset_positions(strata, len(sizes), names, "strata")
    kept_data = _cox_subset_positions(data, ndata, x.colnames or (), "data")
    rows = [row for group in kept_strata for row in range(starts[group], starts[group + 1])]
    keep_matrix = matrix and not (drop and len(rows) != 1 and len(kept_data) == 1)

    def margin_values(name: str) -> Any:
        original = x._curve_values(name)
        if original is None or len(original) == 0:
            return original
        array = np.asarray(original)
        if array.ndim == 1:
            selected = array[rows]
        else:
            selected = array[np.ix_(rows, kept_data)]
            if not keep_matrix:
                selected = selected[:, 0]
        # A curve that is still only its array stays one; given lists keep their
        # element types.
        return _stored_curve(selected) if x._curve_is_lazy(name) else selected.tolist()

    labels = [names[group] for group in kept_strata] if x.strata is not None else []
    kept_mapping = (
        None
        if x.strata is None or (drop and len(kept_strata) == 1)
        else dict(zip(_make_unique(labels), [sizes[group] for group in kept_strata], strict=True))
    )
    newdata = None
    if matrix and x.newdata is not None:
        if hasattr(x.newdata, "iloc"):
            newdata = x.newdata.iloc[kept_data].copy()
            if not newdata.index.is_unique:
                newdata.index = _make_unique([str(label) for label in newdata.index])
            if newdata.ndim == 2 and newdata.shape[1] == 1:
                newdata = newdata.iloc[:, 0]
        elif isinstance(x.newdata, Mapping):
            newdata = {
                name: _subset_optional_sequence(column, kept_data, name)
                for name, column in x.newdata.items()
            }
            if len(newdata) == 1:
                newdata = next(iter(newdata.values()))
        else:
            newdata = [x.newdata[index] for index in kept_data]
    return dataclasses.replace(
        x,
        n=[x.n[group] for group in kept_strata],
        time=[x.time[row] for row in rows],
        n_risk=[x.n_risk[row] for row in rows],
        n_event=[x.n_event[row] for row in rows],
        n_censor=[x.n_censor[row] for row in rows],
        strata=kept_mapping,
        start_time=None,
        strata_labels=labels
        if kept_mapping is not None and len(set(labels)) != len(labels)
        else None,
        newdata=newdata,
        colnames=None
        if not keep_matrix or x.colnames is None
        else [x.colnames[index] for index in kept_data],
        **{
            name: margin_values(name)
            for name in ("surv", "cumhaz", "std_err", "std_chaz", "lower", "upper")
        },
    )


def _survfit_matrix(
    matrix: Any,
    p0: Any,
    method: Any,
    start_time: Any,
    states: Any,
    time0: Any,
) -> SurvfitMultiStateResult:
    """R's matrix method: Python checks types/labels; Rust joins the hazards."""

    rows = list(matrix)
    ns = len(rows)
    if ns < 2 or any(not isinstance(row, list | tuple | np.ndarray) for row in rows):
        raise ValueError("input must be a square matrix of survival curves")
    if any(len(row) != ns for row in rows):
        raise ValueError("input must be a square matrix of survival curves")
    cells = [(i, j, rows[i][j]) for j in range(ns) for i in range(ns) if rows[i][j] is not None]
    if len(cells) < 2:
        raise ValueError("input must have at least 2 transitions")
    if any(
        isinstance(c, SurvfitMultiStateResult | CoxSurvfitMultiStateResult) for _, _, c in cells
    ):
        raise ValueError("multi-state curves are not a valid input")
    if any(not isinstance(c, SurvfitResult | CoxSurvfitResult) for _, _, c in cells):
        raise ValueError("input must be a square matrix of survival curves")
    first = cells[0][2]
    if any(c.__class__ is not first.__class__ for _, _, c in cells):
        raise ValueError("all curves must be the same type")
    is_cox = isinstance(first, CoxSurvfitResult)
    ncolumns = first.ncurve if is_cox else 1
    nstrata = len(first.strata) if first.strata is not None else 1
    for _, _, c in cells:
        if (
            (c.ncurve if is_cox else 1) != ncolumns
            or (len(c.strata) if c.strata is not None else 1) != nstrata
            or (c.strata is None) != (first.strata is None)
            or (
                is_cox
                and _is_matrix(c._curve_values("surv")) != _is_matrix(first._curve_values("surv"))
            )
        ):
            raise ValueError("all curves must be of the same dimension")
    start = _start_time_value(start_time)
    starts = [getattr(c, "start_time", None) for _, _, c in cells]
    if any(s != starts[0] for s in starts):
        raise ValueError("all curves must have a consistent start.time value")
    curve_start = starts[0]
    if curve_start is not None:
        if start is not None and start < curve_start:
            _warn_outside_package(
                "curves have a larger start.time than the parameter; using the curves' start.time",
                RuntimeWarning,
            )
        start = curve_start if start is None else max(start, curve_start)
    if isinstance(p0, Mapping):
        if states is None:
            states = [str(s) for s in p0]
        p0 = list(p0.values())
    names = [str(i + 1) for i in range(ns)] if states is None else list(states)
    if len(names) != ns or any(not isinstance(s, str) for s in names):
        raise ValueError("states must contain one name per state")
    initial = None if p0 is None else np.asarray(p0, dtype=float)
    if initial is not None:
        if initial.ndim == 1:
            initial = initial.reshape(1, -1)
        elif initial.ndim != 2:
            raise ValueError("p0 must be a vector or a matrix")
        elif initial.shape[0] != ncolumns * nstrata:
            raise ValueError("wrong number of rows for p0")
    method = _match_arg(method, "method", ("discrete", "matexp"))
    engines = [_cox_engines(c) if is_cox else [_engine_of(c)] for _, _, c in cells]
    engine = _core.survfit_matrix(
        engines,
        [i for i, _, _ in cells],
        [j for _, j, _ in cells],
        names,
        initial,
        method,
        start,
    )
    if is_cox and first.strata is not None and _is_matrix(first._curve_values("surv")):
        labels = [f"{s}, new{j + 1}" for j in range(ncolumns) for s in first.strata]
    else:
        labels = [f"new{i + 1}" for i in range(ncolumns * nstrata)]
    if _logical(time0, "time0 must be TRUE/FALSE"):
        engine = _core.survfit0_aj(engine)
    result = _aj_result(engine, labels, SurvfitCall(), None, False, time0=bool(time0))
    strata_counts = engine.strata
    if strata_counts is None:
        raise RuntimeError("native matrix curves have no stratum counts")
    return dataclasses.replace(
        result,
        n_id=None,
        strata=dict(zip(labels, strata_counts, strict=True)),
    )


def _cox_engines(x: CoxSurvfitResult) -> list[_core.SurvfitKMResult]:
    """One engine per curve column of ``x``.  A ``survfitcox`` object has no ``t0``, so
    ``survfit0`` and ``survmean`` start it at ``min(0, time)``."""

    return _core.SurvfitKMResult._from_stacked_columns(
        x.time,
        x.n_risk,
        x.n_event,
        x._curve_values("surv"),
        x.n,
        strata=list(x.strata.values()) if x.strata else None,
        n_censor=x.n_censor,
        std_err=_present_curve(x._curve_values("std_err")),
        cumhaz=_present_curve(x._curve_values("cumhaz")),
        std_chaz=_present_curve(x._curve_values("std_chaz")),
        lower=_present_curve(x._curve_values("lower")),
        upper=_present_curve(x._curve_values("upper")),
        logse=x.logse is not False,
        conf_int=0.95 if x.conf_int is None else x.conf_int,
        conf_type=x.conf_type or "none",
        type=x.type,
        t0=min([0.0, *x.time]),
    )


def _joined_columns(columns: Sequence[Sequence[float] | None], matrix: bool) -> Any:
    """Per-engine vectors in a Cox curve's layout: ``ntime x ncurve`` rows, or the one vector."""

    if columns[0] is None:
        return None
    if not matrix:
        return list(columns[0])
    return [list(row) for row in zip(*columns, strict=True)]


def _cox_curve_labels(x: CoxSurvfitResult) -> list[str]:
    """``survmean``'s row names: the strata, the columns, or ``"stratum, column"`` with the
    strata varying fastest (``[]`` for one unnamed curve)."""

    strata = x.strata_names
    if not _is_matrix(x._curve_values("surv")):
        return strata
    if x.colnames is None:
        return strata * x.ncurve
    if not strata:
        return list(x.colnames)
    return [f"{stratum}, {column}" for column in x.colnames for stratum in strata]


def _survfit0_cox(x: CoxSurvfitResult) -> CoxSurvfitResult:
    """``survfit0`` of a Cox curve: the engines' ``t0`` rows, ``x``'s other parts kept."""

    engines = [_core.survfit0(engine) for engine in _cox_engines(x)]
    first = engines[0]
    matrix = _is_matrix(x._curve_values("surv"))

    def stacked(name: str) -> Any:
        if _present_curve(x._curve_values(name)) is None:
            return getattr(x, name)
        return _joined_columns([getattr(engine, name) for engine in engines], matrix)

    return dataclasses.replace(
        x,
        time=first.time,
        n_risk=first.n_risk,
        n_event=first.n_event,
        n_censor=first.n_censor,
        strata=None if x.strata is None else dict(zip(x.strata, first.strata or (), strict=True)),
        **{
            name: stacked(name)
            for name in ("surv", "cumhaz", "std_err", "std_chaz", "lower", "upper")
        },
    )


def _coxms_engine(x: CoxSurvfitMultiStateResult, operation: str) -> _core.SurvfitAJResult:
    """The retained counts and time grid, including selected states and strata."""

    if x.engine is None:
        raise ValueError(f"{operation} requires retained multi-state curve counts")
    return x.engine


def _coxms_strata(
    x: CoxSurvfitMultiStateResult, engine: _core.SurvfitAJResult
) -> dict[str, int] | None:
    """``x``'s stratum labels with the row counts of ``engine`` (derived from
    ``x.engine``), which has no ``strata`` when it holds a single curve."""

    if x.strata is None:
        return None
    return dict(zip(x.strata, engine.strata or [len(engine.time)], strict=True))


def _survfit0_arrays(
    x: CoxSurvfitMultiStateResult, rows: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """``pstate`` and ``cumhaz`` at the engine's ``rows``, encoded as its
    ``survfit0_rows``: an inserted row (``-1 - s``) starts stratum ``s`` at its
    ``p0`` with no hazard."""

    n_rows = len(rows)
    if n_rows == 0:
        return (
            np.empty((0, *x.pstate.shape[1:]), dtype=np.float64),
            None if x.cumhaz is None else np.empty((0, *x.cumhaz.shape[1:]), dtype=np.float64),
        )
    if int(rows.min()) >= 0:
        return (
            np.take(x.pstate, rows, axis=0),
            None if x.cumhaz is None else np.take(x.cumhaz, rows, axis=0),
        )
    if x.pstate.shape[0] > 0:
        inserted = np.flatnonzero(rows < 0)
        safe = np.maximum(rows, 0)
        pstate = np.take(x.pstate, safe, axis=0)
        pstate[inserted] = np.asarray(x.p0, dtype=np.float64)[-1 - rows[inserted]][:, None, :]
        cumhaz = None
        if x.cumhaz is not None:
            cumhaz = np.take(x.cumhaz, safe, axis=0)
            cumhaz[inserted] = 0.0
        return pstate, cumhaz
    copied = rows >= 0
    pstate = np.empty((n_rows, *x.pstate.shape[1:]))
    pstate[copied] = x.pstate[rows[copied]]
    pstate[~copied] = np.asarray(x.p0, dtype=np.float64)[-1 - rows[~copied]][:, None, :]
    cumhaz = None
    if x.cumhaz is not None:
        cumhaz = np.zeros((n_rows, *x.cumhaz.shape[1:]))
        cumhaz[copied] = x.cumhaz[rows[copied]]
    return pstate, cumhaz


def _survfit0_coxms(x: CoxSurvfitMultiStateResult) -> CoxSurvfitMultiStateResult:
    """``survfit0`` of multi-state Cox curves: a row at ``t0`` (``p0``, zero hazard,
    survfit0's counts) at the start of every stratum."""

    if x.time0:
        return x
    engine = _coxms_engine(x, "survfit0")
    engine0 = _core.survfit0_aj(engine)
    pstate, cumhaz = _survfit0_arrays(x, np.asarray(engine.survfit0_rows(), dtype=np.intp))
    return dataclasses.replace(
        x,
        time=list(engine0.time),
        n_risk=engine0.n_risk,
        n_event=engine0.n_event,
        n_censor=engine0.n_censor,
        n_transition=engine0.n_transition if x.n_transition is not None else None,
        strata=_coxms_strata(x, engine0),
        pstate=pstate,
        cumhaz=cumhaz,
        time0=True,
        engine=engine0,
    )


def _coxms_table_labels(x: CoxSurvfitMultiStateResult) -> list[str]:
    """``survmean2``'s row names: stratum fastest (when there are two or more), then
    the newdata row (when there are two or more), then the state."""

    ndata = x.pstate.shape[1]
    groups = [f"{i}" for i in range(1, ndata + 1)] if ndata > 1 else [""]
    names = x.strata_names if len(x.strata_names) > 1 else []
    labels = []
    for state in x.states:
        for group in groups:
            suffix = f"{group}, {state}" if group else state
            labels.extend([f"{name}, {suffix}" for name in names] or [suffix])
    return labels


def _summary_coxms(
    x: CoxSurvfitMultiStateResult,
    times: list[float] | None,
    censored: bool,
    scale: float,
    extend: bool,
    rmean: str,
    dosum: bool,
    data_frame: bool = False,
) -> SummarySurvfitCoxmsResult | dict[str, list[Any]]:
    """``summary.survfitms`` of multi-state Cox curves: the engine's counts at the
    reported rows, the curves at the same rows, and ``survmean2``'s table."""

    engine = _coxms_engine(x, "summary")
    counts = engine.summary(times=times, censored=censored, extend=extend, dosum=dosum)
    rows = np.asarray(
        engine.summary_rows(times=times, censored=censored, extend=extend), dtype=np.intp
    )
    pstate, cumhaz = _survfit0_arrays(x, rows)
    sizes = _coxms_strata(x, counts)
    strata = None if sizes is None else [name for name, size in sizes.items() for _ in range(size)]
    time = counts.time if scale == 1.0 else [value / scale for value in counts.time]
    if data_frame:
        return _coxms_summary_frame(time, counts, pstate, strata, x.states, x.newdata)
    values, ends, columns = engine.mean_table_data(x.pstate, x.p0, scale=scale, rmean=rmean)
    return SummarySurvfitCoxmsResult(
        time=time,
        n_risk=counts.n_risk,
        n_event=counts.n_event,
        n_censor=counts.n_censor,
        n_transition=counts.n_transition if x.n_transition is not None else None,
        pstate=pstate,
        cumhaz=cumhaz,
        strata=strata,
        table=NamedMatrix(_coxms_table_labels(x), columns, values),
        rmean_endtime=ends or None,
        states=list(x.states),
        newdata=x.newdata,
        start_time=None if x.start_time is None else x.start_time / scale,
        strata_levels=x.strata_names or None,
    )


@overload
def _derived_survfit(
    x: SurvfitResult, engine: _core.SurvfitKMResult, *, time0: bool
) -> SurvfitResult: ...


@overload
def _derived_survfit(
    x: SurvfitMultiStateResult, engine: _core.SurvfitAJResult, *, time0: bool
) -> SurvfitMultiStateResult: ...


@overload
def _derived_survfit(
    x: SurvfitResult | SurvfitMultiStateResult,
    engine: _core.SurvfitKMResult | _core.SurvfitAJResult,
    *,
    time0: bool,
) -> SurvfitResult | SurvfitMultiStateResult: ...


def _derived_survfit(
    x: SurvfitResult | SurvfitMultiStateResult,
    engine: _core.SurvfitKMResult | _core.SurvfitAJResult,
    *,
    time0: bool,
) -> SurvfitResult | SurvfitMultiStateResult:
    """``x`` rebuilt from ``engine``, a subset or the ``survfit0`` of ``x.engine``.

    The call, model frame and ``se.fit`` carry over, and so do the parts the engine does not
    know about: a dropped ``n_id`` and the ``oldstate`` of ``fit[, states]``, and the
    ``clname`` of the influence rows, since the engine keeps its cluster codes.
    """

    se_fit = x.std_err is not None
    if isinstance(x, SurvfitMultiStateResult) and isinstance(engine, _core.SurvfitAJResult):
        fit = _aj_result(
            engine,
            x.strata_names,
            x.call,
            x.model,
            se_fit,
            time0=time0,
            clabel=x.clabel,
            na_action=x.na_action,
        )
        return dataclasses.replace(
            fit, n_id=None if x.n_id is None else fit.n_id, oldstate=x.oldstate
        )
    if isinstance(x, SurvfitResult) and isinstance(engine, _core.SurvfitKMResult):
        influence = x.influence_surv or x.influence_chaz
        clname = influence[0].clname if influence else None
        return _km_result(
            engine,
            x.strata_names,
            x.call,
            x.model,
            se_fit,
            clname,
            time0=time0,
            na_action=x.na_action,
        )
    raise TypeError("the engine result does not belong to this kind of survfit object")


def _summary_survfit_frame(summary: SummarySurvfitResult) -> dict[str, list[Any]]:
    """R's ``summary(fit, data.frame = TRUE)`` of a formula curve."""

    if summary.pstate is None:
        frame: dict[str, list[Any]] = {}
        for column, values in (
            ("time", summary.time),
            ("n.risk", summary.n_risk),
            ("n.event", summary.n_event),
            ("n.censor", summary.n_censor),
            ("surv", summary.surv),
            ("cumhaz", summary.cumhaz),
            ("std.err", summary.std_err),
            ("std.chaz", summary.std_chaz),
            ("lower", summary.lower),
            ("upper", summary.upper),
        ):
            if values is not None:
                frame[column] = list(values)
        if summary.strata is not None:
            frame["strata"] = list(summary.strata)
        return frame
    return _aj_summary_frame(summary, summary.time, list(summary.states or ()), summary.strata)


def _aj_summary_frame(
    summary: SummarySurvfitResult | _core.SurvfitAJResult,
    time: list[float],
    states: list[str],
    strata: list[str] | None,
) -> dict[str, list[Any]]:
    """State-major columns from either native AJ rows or a Python summary."""

    def by_state(values: Any) -> list[Any]:
        return [row[state] for state in range(len(states)) for row in values]

    frame = {
        "time": time * len(states),
        "n.risk": by_state(summary.n_risk),
        "n.event": by_state(summary.n_event),
        "n.censor": by_state(summary.n_censor),
        "pstate": by_state(summary.pstate),
    }
    for name, values in (
        ("std.err", summary.std_err),
        ("lower", summary.lower),
        ("upper", summary.upper),
    ):
        if values is not None:
            frame[name] = by_state(values)
    if strata is not None:
        frame["strata"] = strata * len(states)
    frame["state"] = [state for state in states for _ in time]
    return frame


def _ordinary_summary_frame(
    columns: Mapping[str, Any],
    *,
    ncurve: int | None = None,
    newdata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summary rows in R's column order, stacking prediction columns if present. A
    ``Surv`` or ``Surv2`` column of ``newdata`` is repeated by row and stays whole."""

    frame: dict[str, Any] = {}
    for name in (
        "time",
        "n_risk",
        "n_event",
        "n_censor",
        "surv",
        "cumhaz",
        "std_err",
        "std_chaz",
        "lower",
        "upper",
        "strata",
    ):
        values = columns[name]
        if values is None:
            continue
        if ncurve is None:
            flattened = list(values)
        elif _is_matrix(values):
            flattened = [row[curve] for curve in range(ncurve) for row in values]
        else:
            flattened = list(values) * ncurve
        frame[name.replace("_", ".")] = flattened
    if ncurve is not None and newdata is not None:
        suffix = "_" if frame.keys() & newdata.keys() else ""
        ntime = len(columns["time"])
        for name, values in newdata.items():
            if isinstance(values, Surv | Surv2):
                rows = [row for row in range(len(values)) for _ in range(ntime)]
                frame[name + suffix] = _select_rows(values, rows)
            else:
                frame[name + suffix] = [value for value in values for _ in range(ntime)]
    return frame


def _coxms_summary_frame(
    time: list[float],
    counts: SummarySurvfitCoxmsResult | _core.SurvfitAJResult,
    pstate: NDArray[np.float64],
    strata: list[str] | None,
    states: list[str],
    newdata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Time/stratum rows vary fastest, then prediction rows, then states. A ``Surv`` or
    ``Surv2`` column of ``newdata`` is repeated by row and stays whole."""

    nt, nd, ns = pstate.shape

    def by_state(values: list[list[float]]) -> list[float]:
        return [float(values[t][s]) for s in range(ns) for _ in range(nd) for t in range(nt)]

    frame: dict[str, Any] = {
        "time": time * (nd * ns),
        "n.risk": by_state(counts.n_risk),
        "n.event": by_state(counts.n_event),
        "n.censor": by_state(counts.n_censor),
        "pstate": pstate.ravel(order="F").tolist(),
    }
    if strata is not None:
        frame["strata"] = strata * (nd * ns)
    frame["state"] = [state for state in states for _ in range(nd * nt)]
    suffix = "_" if newdata is not None and frame.keys() & newdata.keys() else ""
    rows = [i for _ in range(ns) for i in range(nd) for _ in range(nt)]
    for name, values in (newdata or {}).items():
        frame[name + suffix] = (
            _select_rows(values, rows)
            if isinstance(values, Surv | Surv2)
            else [values[i] for i in rows]
        )
    return frame


def _summary_coxms_frame(summary: SummarySurvfitCoxmsResult) -> dict[str, Any]:
    return _coxms_summary_frame(
        summary.time, summary, summary.pstate, summary.strata, summary.states, summary.newdata
    )


def survfit0(
    x: Any, *args: Any, **kwargs: Any
) -> SurvfitResult | SurvfitMultiStateResult | CoxSurvfitResult | CoxSurvfitMultiStateResult:
    """R's ``survfit0``: add the row at the starting time ``t0`` to every curve.

    A fit that already has it (a ``survfit0`` result, or a multi-state fit made with
    ``time0 = TRUE``) is returned as is.  A ``survfit.coxph`` curve starts at
    ``min(0, time)``, whatever its ``start_time``.
    """

    if args or kwargs:
        raise TypeError("survfit0 takes a single survfit object")
    if isinstance(x, CoxSurvfitResult):
        return _survfit0_cox(x)
    if isinstance(x, CoxSurvfitMultiStateResult):
        return _survfit0_coxms(x)
    if not isinstance(x, SurvfitResult | SurvfitMultiStateResult):
        raise TypeError("function requires a survfit object")
    if x.time0:
        return x
    engine = _engine_of(x)
    if isinstance(x, SurvfitMultiStateResult):
        return _derived_survfit(x, _core.survfit0_aj(engine), time0=True)
    return _derived_survfit(x, _core.survfit0(engine), time0=True)


def _rmean_option(
    rmean: Any,
    fit: SurvfitResult | SurvfitMultiStateResult | CoxSurvfitResult | CoxSurvfitMultiStateResult,
    *,
    include_origin: bool = False,
) -> str:
    """``rmean``: ``"none"``, ``"common"``, ``"individual"`` or a truncation time."""

    if rmean is None:
        return "common"
    if _is_bool_like(rmean):
        raise ValueError("Invalid value for rmean option")
    if isinstance(rmean, str):
        return _match_string_arg(
            rmean, "rmean", ("none", "common", "individual"), "Invalid value for rmean option"
        )
    if isinstance(fit, SurvfitMultiStateResult):
        value = _float_vector([rmean], "rmean")[0]
        if math.isnan(value):
            raise ValueError("Invalid value for rmean option")
    else:
        value = _finite_float(rmean, "rmean")
    start_time = None if isinstance(fit, SurvfitResult) else fit.start_time
    first = min(fit.time)
    if include_origin:
        first = min(first, getattr(fit, "t0", 0.0))
    if value < (first if start_time is None else start_time):
        raise ValueError("Truncation point for the mean time in state is < smallest survival")
    return repr(value)


class _OrdinarySummaryColumns(TypedDict):
    time: list[float]
    n_risk: list[float]
    n_event: list[float]
    n_censor: list[float]
    surv: list[float] | list[list[float]]
    cumhaz: list[float] | list[list[float]]
    strata: list[str] | None
    std_err: list[float] | list[list[float]] | None
    std_chaz: list[float] | list[list[float]] | None
    lower: list[float] | list[list[float]] | None
    upper: list[float] | list[list[float]] | None


@overload
def summary_survfit(
    object: CoxSurvfitMultiStateResult,
    times: Any | None = None,
    censored: Any = False,
    scale: Any = 1,
    extend: Any = False,
    rmean: Any | None = None,
    dosum: Any | None = None,
    *,
    data_frame: Literal[False] = False,
) -> SummarySurvfitCoxmsResult: ...


@overload
def summary_survfit(
    object: SurvfitResult | SurvfitMultiStateResult | CoxSurvfitResult,
    times: Any | None = None,
    censored: Any = False,
    scale: Any = 1,
    extend: Any = False,
    rmean: Any | None = None,
    dosum: Any | None = None,
    *,
    data_frame: Literal[False] = False,
) -> SummarySurvfitResult: ...


@overload
def summary_survfit(
    object: SurvfitResult | SurvfitMultiStateResult | CoxSurvfitResult | CoxSurvfitMultiStateResult,
    times: Any | None = None,
    censored: Any = False,
    scale: Any = 1,
    extend: Any = False,
    rmean: Any | None = None,
    dosum: Any | None = None,
    *,
    data_frame: Literal[True],
) -> dict[str, list[Any]]: ...


@overload
def summary_survfit(
    object: Any,
    times: Any | None = None,
    censored: Any = False,
    scale: Any = 1,
    extend: Any = False,
    rmean: Any | None = None,
    dosum: Any | None = None,
    *,
    data_frame: Any,
) -> SummarySurvfitResult | SummarySurvfitCoxmsResult | dict[str, list[Any]]: ...


def summary_survfit(
    object: Any,
    times: Any | None = None,
    censored: Any = False,
    scale: Any = 1,
    extend: Any = False,
    rmean: Any | None = None,
    dosum: Any | None = None,
    *,
    data_frame: Any = False,
) -> SummarySurvfitResult | SummarySurvfitCoxmsResult | dict[str, list[Any]]:
    """R's ``summary.survfit``: the curves at their event times (or at ``times``) and the table.

    ``table`` is ``survmean``'s per-curve summary (records, n.max or n.id, n.start, events,
    the restricted mean and its se for ``rmean``, the median and its confidence limits).
    For a ``survfit.coxph`` object with a curve per newdata row, ``surv``, ``std_err``,
    ``cumhaz``, ``std_chaz``, ``lower`` and ``upper`` are ``time x curve`` matrices and the
    table has a row per curve (per stratum and curve, the strata varying fastest).
    With requested times, ``dosum=True`` accumulates event, censoring and entry
    counts between them; ``False`` looks up counts at each preceding curve row.
    Ordinary curves default to accumulation only for strictly increasing times;
    multi-state curves sort/deduplicate times and default to accumulation.
    ``data_frame=True`` returns R's ``data.frame = TRUE`` table instead: one row
    per time and curve (and state), with retained Cox prediction columns. It skips
    the compact restricted-mean/quantile table that this representation omits.
    """

    data_frame = _logical(data_frame, "data.frame must be TRUE/FALSE")
    if not isinstance(
        object,
        SurvfitResult | SurvfitMultiStateResult | CoxSurvfitResult | CoxSurvfitMultiStateResult,
    ):
        raise TypeError("summary.survfit can only be used for survfit and survfit.coxph objects")
    censored = _logical(censored, "censored must be TRUE/FALSE")
    extend = _logical(extend, "extend must be TRUE/FALSE")
    scale = _finite_float(scale, "scale")
    if scale <= 0.0:
        raise ValueError("scale must be a positive number")
    rmean_option = _rmean_option(rmean, object)
    if times is not None and dosum is not None:
        dosum = _logical(dosum, "dosum must be TRUE/FALSE")
    multi_counts = True if dosum is None or times is None else dosum
    if isinstance(object, CoxSurvfitMultiStateResult):
        requested = (
            None
            if times is None
            else _float_vector([times] if isinstance(times, int | float) else times, "times")
        )
        return _summary_coxms(
            object, requested, censored, scale, extend, rmean_option, multi_counts, data_frame
        )
    if isinstance(object, SurvfitMultiStateResult):
        engine = _engine_of(object)
        requested = (
            None
            if times is None
            else _float_vector([times] if isinstance(times, int | float) else times, "times")
        )
        rows = engine.summary(times=requested, censored=censored, extend=extend, dosum=multi_counts)
        labels = [f"{group}, {state}" for state in object.states for group in object.strata_names]
        strata = (
            None
            if rows.strata is None
            else [
                group
                for group, size in zip(object.strata_names, rows.strata, strict=True)
                for _ in range(size)
            ]
        )
        time = [value / scale for value in rows.time]
        if data_frame:
            return _aj_summary_frame(rows, time, object.states, strata)
        values, ends, columns = engine.mean_table(scale=scale, rmean=rmean_option)
        return SummarySurvfitResult(
            time=time,
            n_risk=rows.n_risk,
            n_event=rows.n_event,
            n_censor=rows.n_censor,
            surv=None,
            cumhaz=rows.cumhaz,
            strata=strata,
            table=NamedMatrix(labels or object.states, columns, values),
            n=list(rows.n),
            n_enter=rows.n_enter,
            std_err=rows.std_err,
            std_chaz=rows.std_chaz,
            lower=rows.lower,
            upper=rows.upper,
            rmean_endtime=ends or None,
            conf_int=object.conf_int,
            conf_type=object.conf_type,
            pstate=rows.pstate,
            states=object.states,
            n_transition=rows.n_transition,
            type=object.type,
            start_time=None if object.start_time is None else object.start_time / scale,
            strata_levels=object.strata_names or None,
        )
    if isinstance(object, CoxSurvfitResult):
        engines = _cox_engines(object)
        strata_names = object.strata_names
        labels = _cox_curve_labels(object)
    else:
        engines = [_engine_of(object)]
        strata_names = labels = object.strata_names
    if times is None:
        summaries = [_core.summary_survfit(engine, censored=censored) for engine in engines]
    else:
        times = _float_vector([times] if isinstance(times, int | float) else times, "times")
        if not times:
            raise ValueError("no values in times vector")
        if any(math.isnan(value) for value in times):
            raise ValueError("times contains missing values")
        summaries = [
            _core.summary_survfit(engine, times=times, extend=extend, dosum=dosum)
            for engine in engines
        ]
    rows = summaries[0]
    strata = None
    if rows.strata is not None:
        strata = [
            name for name, size in zip(strata_names, rows.strata, strict=True) for _ in range(size)
        ]
    matrix = (
        isinstance(object, CoxSurvfitResult)
        and _is_matrix(object._curve_values("surv"))
        and (times is None or object.ncurve != 1 or len(object.strata or ()) <= 1)
    )

    def curves(name: str) -> Any:
        return _joined_columns([getattr(summary, name) for summary in summaries], matrix)

    has_cumhaz = (
        _present_curve(object._curve_values("cumhaz")) is not None
        if isinstance(object, CoxSurvfitResult)
        else bool(object.cumhaz)
    )

    columns: _OrdinarySummaryColumns = {
        "time": [value / scale for value in rows.time],
        "n_risk": rows.n_risk,
        "n_event": rows.n_event,
        "n_censor": rows.n_censor,
        "surv": curves("surv"),
        "cumhaz": curves("cumhaz") if has_cumhaz else [],
        "strata": strata,
        "std_err": curves("std_err"),
        "std_chaz": curves("std_chaz"),
        "lower": curves("lower"),
        "upper": curves("upper"),
    }
    if data_frame:
        return _ordinary_summary_frame(
            columns if has_cumhaz else {**columns, "cumhaz": None},
            ncurve=len(engines) if matrix else None,
            newdata=object.newdata if isinstance(object, CoxSurvfitResult) else None,
        )
    tables = [
        _core.survmean(
            engine if math.isfinite(engine.t0) else _core.survfit0(engine), scale, rmean_option
        )
        for engine in engines
    ]
    return SummarySurvfitResult(
        **columns,
        table=_summary_table(
            tables, labels, n_id=getattr(object, "n_id", None) is not None, conf_int=object.conf_int
        ),
        n=[int(value) for value in rows.n],
        n_enter=rows.n_enter,
        rmean_endtime=None if rmean_option == "none" else tables[0].end_time,
        conf_int=object.conf_int,
        conf_type=object.conf_type,
        type=object.type,
        start_time=(
            object.start_time / scale
            if isinstance(object, CoxSurvfitResult) and object.start_time is not None
            else None
        ),
        strata_levels=strata_names or None,
    )


def _summary_table(
    tables: Sequence[_core.SurvmeanTable],
    rownames: Sequence[str],
    *,
    n_id: bool,
    conf_int: float | None,
) -> NamedMatrix:
    """``survmean``'s matrix with R's column names, the rows of ``tables`` one after the other."""

    first = tables[0]
    columns = [("records", "records"), ("n.id" if n_id else "n.max", "n_max")]
    columns += [("n.start", "n_start"), ("events", "events")]
    if first.rmean is not None and first.se_rmean is not None:
        columns += [("rmean", "rmean"), ("se(rmean)", "se_rmean")]
    columns.append(("median", "median"))
    if first.lower is not None and first.upper is not None:
        level = _strata_value_label(conf_int if conf_int is not None else 0.95)
        columns += [(f"{level}LCL", "lower"), (f"{level}UCL", "upper")]
    values: list[list[float]] = []
    for table in tables:
        vectors = [getattr(table, field) for _name, field in columns]
        values.extend(
            [float(vector[curve]) for vector in vectors] for curve in range(len(vectors[0]))
        )
    return NamedMatrix(
        rownames=list(rownames) if rownames else None,
        colnames=[name for name, _field in columns],
        values=values,
    )


def _curve_quantile_probabilities(probs: Any) -> list[float] | np.ndarray:
    """Numeric probabilities, with R's refusal of logical and missing values."""
    dtype = getattr(probs, "dtype", None)
    if _mstate_categories(probs) is not None:
        raise ValueError("invalid probability")
    kind = getattr(dtype, "kind", None)
    is_numeric = getattr(dtype, "is_numeric", None)
    if (kind is not None and kind not in {"i", "u", "f", "O"}) or (
        callable(is_numeric) and not is_numeric()
    ):
        raise ValueError("invalid probability")
    if str(dtype).lower() in {
        "boolean",
        "string",
        "utf8",
        "category",
        "categorical",
    } or str(dtype).lower().startswith("period["):
        raise ValueError("invalid probability")
    array = _numeric_ndarray(probs)
    if array is not None:
        if array.dtype.kind == "b" or np.isnan(array).any():
            raise ValueError("invalid probability")
        if ((array < 0.0) | (array > 1.0)).any():
            raise ValueError("Invalid probability")
        return array
    try:
        values = _scalar_or_vector(probs, "probs")
        if any(_is_bool_like(value) or isinstance(value, str | bytes) for value in values):
            raise ValueError("invalid probability")
        probabilities = _floats_or_nan(values)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid probability") from None
    if any(math.isnan(value) for value in probabilities):
        raise ValueError("invalid probability")
    if any(value < 0.0 or value > 1.0 for value in probabilities):
        raise ValueError("Invalid probability")
    return probabilities


def _curve_quantile_scale(scale: Any) -> float:
    """A numeric scalar divisor, retaining R's nonfinite scaling arithmetic."""
    dtype = getattr(scale, "dtype", None)
    if scale is None or _mstate_categories(scale) is not None:
        raise TypeError("scale must be a single numeric value")
    kind = getattr(dtype, "kind", None)
    if kind is not None and kind not in {"b", "i", "u", "f", "O"}:
        raise TypeError("scale must be numeric")
    if isinstance(scale, str | bytes):
        raise TypeError("scale must be numeric")
    values = _scalar_or_vector(scale, "scale")
    if len(values) != 1:
        raise TypeError("scale must be a single numeric value")
    value = values[0]
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        value = value.item()
    if isinstance(value, str | bytes):
        raise TypeError("scale must be numeric")
    try:
        return _float_or_nan(value)
    except (TypeError, ValueError, OverflowError):
        raise TypeError("scale must be numeric") from None


def quantile_survfit(
    x: Any,
    probs: Any = (0.25, 0.5, 0.75),
    conf_int: Any = True,
    scale: Any = 1,
    tolerance: Any | None = None,
    **kwargs: Any,
) -> QuantileSurvfitResult:
    """R's ``quantile.survfit``: the quantiles of each curve and of its confidence bands.

    A ``survfit.coxph`` object uses its ``start_time`` (else 0) as the curve origin and
    has a row per curve, labelled as the rows of ``summary_survfit``'s table (R returns a
    stratum x curve x probability array when there are both). With the default tolerance,
    entirely censored curves have undefined quantiles, including at probability zero.
    """

    conf_int = _pop_dotted_keyword(kwargs, "conf.int", "conf_int", conf_int, True)
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"quantile_survfit got unexpected keyword argument(s): {unexpected}")
    if isinstance(x, SurvfitMultiStateResult | CoxSurvfitMultiStateResult):
        raise ValueError("quantiles are not a well defined quantity for multi-state models")
    if isinstance(x, CoxSurvfitResult):
        engines = _cox_engines(x)
        labels = _cox_curve_labels(x)
        start_time = 0.0 if x.start_time is None else x.start_time
    elif isinstance(x, SurvfitResult):
        engines = [_engine_of(x)]
        labels = x.strata_names
        start_time = 0.0
    else:
        raise TypeError("Must be a survfit object")
    probs = _curve_quantile_probabilities(probs)
    conf_int = _logical(conf_int, "conf.int must be TRUE/FALSE")
    scale = _curve_quantile_scale(scale)
    if tolerance is not None:
        tolerance = float(tolerance)
        if math.isnan(tolerance):
            raise ValueError("tolerance must not be NaN")
    results = [
        _core.quantile_survfit(
            engine,
            probs,
            conf_int=conf_int,
            scale=scale,
            tolerance=tolerance,
            start_time=start_time,
        )
        for engine in engines
    ]

    def rows(name: str) -> list[list[float]] | None:
        parts = [getattr(result, name) for result in results]
        return None if parts[0] is None else [row for part in parts for row in part]

    return QuantileSurvfitResult(
        probs=results[0].probs,
        quantile=[row for result in results for row in result.quantile],
        strata=labels or None,
        lower=rows("lower"),
        upper=rows("upper"),
    )


def quantile_surv(
    x: Surv,
    probs: Any = (0.25, 0.5, 0.75),
    na_rm: Any = False,
    *,
    conf_int: Any = True,
    scale: Any = 1,
    tolerance: Any | None = None,
    **kwargs: Any,
) -> QuantileSurvfitResult:
    """R's ``quantile.Surv``: fit the response, then invert its survival curve.

    The fitted curve uses Kaplan-Meier for right/counting responses and
    Turnbull for left/interval censoring. Confidence bounds default to on.
    Missing rows require ``na_rm=True``; multiple-endpoint responses are refused.
    The result has one curve row, as for :func:`quantile_survfit`.
    """

    if not isinstance(x, Surv):
        raise TypeError("argument is not a Surv object")
    na_rm = _pop_dotted_keyword(kwargs, "na.rm", "na_rm", na_rm, False)
    if not _logical(na_rm, "na.rm must be TRUE/FALSE") and any(is_na_surv(x)):
        raise ValueError("missing values and NaN's not allowed if 'na.rm' is FALSE")
    if x.type in {"mright", "mcounting"}:
        raise ValueError("quantile method not defined for multiple-endpoint Surv objects")
    return quantile_survfit(
        survfit(x), probs, conf_int=conf_int, scale=scale, tolerance=tolerance, **kwargs
    )


def median_surv(x: Surv, na_rm: Any = False, **kwargs: Any) -> QuantileSurvfitResult:
    """R's ``median.Surv``: a 0.5 quantile, including confidence bounds by default."""

    return quantile_surv(x, probs=0.5, na_rm=na_rm, **kwargs)


def median_survfit(
    x: Any, *, scale: Any = 1, tolerance: Any | None = None, **kwargs: Any
) -> QuantileSurvfitResult:
    """R's ``median.survfit``: one median per curve, without confidence bounds."""

    return quantile_survfit(
        x, probs=0.5, conf_int=False, scale=scale, tolerance=tolerance, **kwargs
    )


def _grouping_factors(by: Any, n_data: int) -> list[_core.GroupingFactor]:
    """R's ``by`` argument as level codes: a vector, a list of vectors or a named mapping."""

    if by is None:
        return []
    if isinstance(by, dict):
        items: list[tuple[str | None, Any]] = [(str(name), values) for name, values in by.items()]
    elif (
        isinstance(by, list | tuple)
        and by
        and (
            (isinstance(by[0], Sequence) and not isinstance(by[0], str | bytes))
            or (isinstance(by[0], np.ndarray) and by[0].ndim == 1)
        )
    ):
        items = [(None, values) for values in by]
    else:
        items = [(None, by)]
    factors = []
    for name, values in items:
        codes, labels = _factor(values, "by")
        if len(codes) != n_data:
            raise ValueError("arguments must have the same length")
        if any(code is None for code in codes):
            raise ValueError("by contains missing values")
        factors.append(
            _core.GroupingFactor([code for code in codes if code is not None], labels, name)
        )
    return factors


_Survfit = TypeVar("_Survfit", bound="DataclassInstance")


@overload
def aggregate_survfit(
    x: _Survfit,
    by: Any | None = None,
    FUN: str | Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> _Survfit: ...


@overload
def aggregate_survfit(
    x: Any,
    by: Any | None = None,
    FUN: str | Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> _core.AggregateSurvfitResult: ...


def aggregate_survfit(
    x: Any,
    by: Any | None = None,
    FUN: str | Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> Any:
    """R's ``aggregate.survfit``: population-averaged curves of ``survfit(coxfit, newdata)``.

    ``x`` has a ``surv`` matrix (times x newdata rows) or a ``pstate`` array (times x rows x
    states); the rows are summarised within the groups of ``by`` (a vector, a list of vectors
    or a mapping of names to vectors) with ``FUN``: ``"mean"``, ``"median"``,
    ``"min"``, ``"max"``, ``"sum"``, or a callable returning one numeric value.
    The default (``None``) follows R's omitted ``FUN``, using row means for ungrouped
    survival curves. Callables receive a fresh one-dimensional NumPy array for each group,
    first with its one-based row indices to validate the summary and then with curve values.
    Extra keyword arguments are ignored, as are R's ``...``. Components that do not
    collapse (``std_err``, ``lower``,
    ``upper``, ``cumhaz``, ...) are dropped and ``newdata`` becomes the group labels.
    """

    if isinstance(x, CoxSurvfitMultiStateResult):
        return _aggregate_coxms(x, by, FUN)
    surv = x._curve_values("surv") if isinstance(x, CoxSurvfitResult) else getattr(x, "surv", None)
    pstate = getattr(x, "pstate", None)
    if isinstance(surv, np.ndarray):
        surv = surv if surv.ndim == 2 else None
    else:
        surv = surv if surv and isinstance(surv[0], list | tuple) else None
    if isinstance(pstate, np.ndarray):
        pstate = pstate if pstate.ndim == 3 else None
    else:
        pstate = pstate if pstate and pstate[0] and isinstance(pstate[0][0], list | tuple) else None
    margin = surv if surv is not None else pstate
    if margin is None:
        raise ValueError("survfit object does not have a 'data' margin")
    n_data = margin.shape[1] if isinstance(margin, np.ndarray) else len(margin[0])
    result = _core.aggregate_survfit(
        surv=surv, pstate=pstate, by=_grouping_factors(by, n_data), fun=FUN
    )
    if not dataclasses.is_dataclass(x) or isinstance(x, type):
        return result
    names = {field.name for field in dataclasses.fields(x)}
    updates: dict[str, Any] = {
        name: None
        for name in ("std_err", "std_chaz", "lower", "upper", "conf_int", "conf_type", "logse")
        if name in names
    }
    if "cumhaz" in names:
        reads_as_list = (
            x._curve_reads_as_list("cumhaz")
            if isinstance(x, CoxSurvfitResult)
            else isinstance(getattr(x, "cumhaz", None), list)
        )
        updates["cumhaz"] = [] if reads_as_list else None
    if result.surv is not None:
        updates["surv"] = result.surv
    if "colnames" in names:
        updates["colnames"] = (
            None
            if result.newdata is None or result.surv is None
            else [str(k + 1) for k in range(len(result.newdata.labels))]
        )
    if result.pstate is not None:
        updates["pstate"] = result.pstate
    if "newdata" in names:
        updates["newdata"] = _group_labels(result.newdata)
    return dataclasses.replace(x, **updates)


def _group_labels(groups: _core.AggregateGroups | None) -> dict[str, list[Any]] | None:
    """``aggregate``'s ``newdata``: the label of each group per ``by`` factor."""

    if groups is None:
        return None
    return {
        name: [labels[column] for labels in groups.labels]
        for column, name in enumerate(groups.names)
    }


def _aggregate_coxms(
    x: CoxSurvfitMultiStateResult, by: Any | None, FUN: Any
) -> CoxSurvfitMultiStateResult:
    """``aggregate.survfit`` of multi-state Cox curves: ``pstate`` summarised over the
    newdata rows of each group; the cumulative hazard does not collapse."""

    result = _core.aggregate_survfit(
        surv=None,
        pstate=x.pstate,
        by=_grouping_factors(by, x.pstate.shape[1]),
        fun=FUN,
    )
    return dataclasses.replace(
        x,
        pstate=np.asarray(result.pstate, dtype=np.float64).reshape(
            x.pstate.shape[0],
            1 if result.newdata is None else len(result.newdata.labels),
            x.pstate.shape[2],
        ),
        cumhaz=None,
        newdata=_group_labels(result.newdata),
    )


def survfit_confint(
    p: Any,
    se: Any,
    logse: Any = True,
    conf_type: str | None = None,
    conf_int: Any = 0.95,
    selow: Any | None = None,
    ulimit: Any = True,
    **kwargs: Any,
) -> _core.ConfidenceBands:
    """R's ``survfit_confint``: confidence limits for a survival estimate.

    ``se`` is the standard error of ``log(p)`` when ``logse`` is true and of ``p`` otherwise;
    ``selow`` replaces it for the lower limit (``conf.lower``).
    """

    conf_type = _pop_dotted_keyword(kwargs, "conf.type", "conf_type", conf_type, None)
    conf_int = _pop_dotted_keyword(kwargs, "conf.int", "conf_int", conf_int, 0.95)
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"survfit_confint got unexpected keyword argument(s): {unexpected}")
    if conf_type is None:
        raise TypeError('argument "conf.type" is missing, with no default')
    if not isinstance(conf_type, str) or conf_type not in _CONF_TYPES or conf_type == "none":
        raise ValueError("invalid conf.int type")

    def numeric_vector(values: Any, name: str) -> list[float] | np.ndarray:
        array = _numeric_ndarray(values)
        return array if array is not None else _floats_or_nan(_scalar_or_vector(values, name))

    p_values = numeric_vector(p, "p")

    def recycled(values: Any, name: str) -> list[float] | np.ndarray:
        vector = numeric_vector(values, name)
        if len(vector) == 1 and len(p_values) != 1:
            return np.full(len(p_values), vector[0], dtype=np.float64)
        return vector

    return _core.survfit_confint(
        p_values,
        recycled(se, "se"),
        logse=_logical(logse, "logse must be TRUE/FALSE"),
        conf_type=conf_type,
        conf_int=_finite_float(conf_int, "conf.int"),
        selow=None if selow is None else recycled(selow, "selow"),
        ulimit=_logical(ulimit, "ulimit must be TRUE/FALSE"),
    )
