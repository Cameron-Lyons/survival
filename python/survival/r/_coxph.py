"""``coxph``/``clogit`` and the Cox model methods (R/coxph.R, predict.coxph.R,
residuals.coxph.R, survfit.coxph.R, basehaz.R, cox.zph.R, coxph.detail.R,
anova.coxph.R, anova.coxphlist.R, summary.coxph.R, coxph.wtest.R).

Every number comes from the Rust ``CoxPHFit``; this module does what R's R code
does: the model frame, argument checking, dispatch and result labelling.
"""

from __future__ import annotations

import math
import numbers
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import Any, Protocol, TypedDict, cast

import numpy as np

from .. import _survival as _core
from ._coerce import (
    _DEFAULT_NA_ACTION,
    _NA_REAL,
    _as_character,
    _as_matrix_rows,
    _as_rows,
    _categories,
    _coerce_array_like,
    _control_mapping,
    _cox_tie_method,
    _finite_float,
    _first_argument,
    _float_vector,
    _integer_scalar,
    _is_bool_like,
    _is_missing_value,
    _label_levels,
    _match_string_arg,
    _materialize_1d,
    _materialize_labels,
    _matrix_input_column_names,
    _normalize_bool_option,
    _normalize_bool_option_with_default,
    _normalize_conf_level,
    _normalize_na_action,
    _normalize_numeric_sequence_or_none,
    _normalize_optional_bool_option,
    _pop_dotted_keyword,
    _r_format_number,
    _rowsum_groups,
    _start_time_value,
    _subset_indices,
    _subset_optional_sequence,
    _term_subscript,
    _term_subscript_name,
    _warn_outside_package,
)
from ._data_prep import aeqSurv
from ._fit import (
    _design_names_and_assign,
    _empty_prediction,
    _excluded_rows,
    _fitted_row_labels,
    _fitted_xlevels,
    _model_frame,
    _model_frame_levels,
    _model_matrix_contrasts,
    _ModelFrame,
    _NewData,
    _newdata_columns,
    _newdata_frame,
    _pad_rows,
    _prediction_row_labels,
    _prediction_row_result,
    _prediction_values,
    _rowsum_excluded,
    _tt_terms,
    _with_factor_contrasts,
)
from ._formula import (
    _bind_pi,
    _column,
    _column_or_values,
    _column_source,
    _covariate_term_name,
    _data_row_count,
    _data_row_labels,
    _data_rows,
    _design_array_from_spec,
    _design_contrasts,
    _design_term_name,
    _formula_data_rows,
    _formula_design_row_count,
    _prepare_formula_inputs,
    _r_exp,
    _r_sqrt,
    _response_arg_columns,
    _strata_covariate,
    _strata_specs,
    _timeline_counting,
    _timeline_model_frame,
    _timeline_response,
    _without_survival_namespace,
)
from ._names import _make_unique
from ._penalties import _pspline_cbase
from ._surv import Surv
from ._types import (
    _MISSING,
    AnovaResult,
    BasehazResult,
    CoxPenaltyBasis,
    CoxphDetailResult,
    CoxphWtestResult,
    CoxSurvfitMultiStateResult,
    CoxSurvfitResult,
    CoxZphResult,
    NaAction,
    PredictResult,
    PsplineResult,
    SummaryCoxphPenalResult,
    SummaryCoxphResult,
    TermsPrediction,
    _CategoricalDesignTerm,
    _CovariateTerm,
    _DesignTerm,
    _FormulaDesign,
    _FormulaTerms,
    _InteractionDesignTerm,
    _InteractionTerm,
    _MatrixDesignTerm,
    _ModelCovariateTerm,
    _ModelStrataTerm,
    _NumericDesignTerm,
    _PenaltyDesignTerm,
    _SingleDesignTerm,
    _stored_curve,
)

_TIE_METHOD_NAMES = ("breslow", "efron", "exact")
_LOG_DOUBLE_MAX = math.log(sys.float_info.max)
_TOLER_CHOL = sys.float_info.epsilon**0.75
_AEQ_TOLERANCE = 1.4901161193847656e-8


def _aeq_surv_fast(y: Surv) -> Surv:
    """NumPy fast path for ``aeqSurv(y)`` matching Rust ``aeq_surv`` bit-for-bit."""

    if y.type not in {"right", "counting"}:
        return aeqSurv(y)
    time_arr = y._time_array()
    start_arr = y._start_array()
    if y.type == "counting":
        if start_arr is None:
            return aeqSurv(y)
        if not (np.isfinite(start_arr).all() and np.isfinite(time_arr).all()):
            return aeqSurv(y)
        both = np.concatenate((start_arr, time_arr))
        if both.size < 2:
            return y
        uniq = np.unique(both)
    else:
        if not np.isfinite(time_arr).all():
            return aeqSurv(y)
        if time_arr.size < 2:
            return y
        uniq = np.unique(time_arr)
    if uniq.size < 2:
        return y
    # Negative zero has distinct total_cmp ordering from +0.0 in Rust; delegate if present.
    if (uniq == 0.0).any() and (
        np.signbit(time_arr).any() or (start_arr is not None and np.signbit(start_arr).any())
    ):
        return aeqSurv(y)
    abs_u = np.abs(uniq)
    total_abs = float(abs_u.sum())
    if math.isfinite(total_abs):
        mean_abs = total_abs / uniq.size
    else:
        largest = float(max(abs_u[0], abs_u[-1]))
        mean_abs = float((abs_u / largest).sum()) / uniq.size * largest
    dy = np.diff(uniq)
    tol = _AEQ_TOLERANCE
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = dy / mean_abs
        # Delegate to exact Rust if any gap sits within floating-point rounding of tol.
        if ((np.abs(rel - tol) <= 1e-13 * tol) | (np.abs(dy - tol) <= 1e-13 * tol)).any():
            return aeqSurv(y)
        tied = (dy <= tol) | (rel <= tol)
    if not tied.any():
        return y
    keep = ~tied
    cuts = np.empty(int(keep.sum()) + 1, dtype=np.float64)
    cuts[0] = uniq[0]
    cuts[1:] = uniq[1:][keep]
    new_time = cuts[np.searchsorted(cuts, time_arr, side="right") - 1]
    if start_arr is not None:
        new_start = cuts[np.searchsorted(cuts, start_arr, side="right") - 1]
        if ((new_start == new_time) & (start_arr != time_arr)).any():
            raise ValueError("aeqSurv exception, an interval has effective length 0")
        return y.replace_times(time=new_time, start=new_start)
    return y.replace_times(time=new_time)


@dataclass(frozen=True)
class CoxphModel:
    """R's ``coxph`` object: the engine fit plus what the R list keeps around it.

    The numeric components (``coefficients``, ``var``, ``loglik``, ``residuals``,
    ...) are read through from :class:`survival._survival.CoxPHFit`; ``formula``,
    ``design``, ``assign``, ``coefficient_names``, ``y``, ``strata_levels`` and ``id`` are
    what ``predict``/``survfit``/``residuals`` need to rebuild the model frame, and
    ``na_action`` (``fit$na.action``) the rows the ``na.action`` removed.
    """

    fit: _core.CoxPHFit = field(repr=False)
    formula: str
    design: _FormulaDesign = field(repr=False)
    terms: _FormulaTerms = field(repr=False)
    coefficient_names: tuple[str, ...]
    assign: dict[str, tuple[int, ...]] = field(repr=False)
    y: Surv = field(repr=False)
    strata_levels: tuple[str, ...]
    concordance: dict[str, float] = field(repr=False)
    n: int
    timefix: bool
    tt: bool
    id: tuple[Any, ...] | None = field(default=None, repr=False)
    cluster: tuple[Any, ...] | None = field(default=None, repr=False)
    model: dict[str, Any] | None = field(default=None, repr=False)
    weights_column: str | None = None
    id_column: str | None = None
    penalized: Any | None = field(default=None, repr=False)
    na_action: NaAction | None = field(default=None, repr=False)
    _frame: _ModelFrame | None = field(default=None, repr=False, compare=False)
    cluster_levels: tuple[Any, ...] | None = field(default=None, repr=False)
    id_levels: tuple[Any, ...] | None = field(default=None, repr=False)
    _sparse_values: tuple[float, ...] | None = field(default=None, repr=False, compare=False)
    _prediction_rows: tuple[str, ...] | None = field(default=None, repr=False, compare=False)
    # The tt() expansion's row names, which fits pickled by earlier versions stored;
    # model_matrix now rebuilds them from the frame on demand.
    _matrix_rows: tuple[str, ...] | None = field(default=None, repr=False, compare=False)

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "coef_names" in state:
            state = {**state, "coefficient_names": state["coef_names"]}
            del state["coef_names"]
        self.__dict__.update(state)

    @property
    def df(self) -> list[float] | None:
        """``fit$df`` of a penalized fit: the degrees of freedom of every term."""
        return None if self.penalized is None else list(self.penalized.df)

    @property
    def var2(self) -> list[list[float]] | None:
        """``fit$var2`` of a penalized fit: the sandwich ``H^-1 I H^-1``."""
        return None if self.penalized is None else self.penalized.var2

    @property
    def frail(self) -> list[float] | None:
        """``fit$frail``: the coefficients of a sparse frailty term."""
        return None if self.penalized is None else self.penalized.frail

    @property
    def fvar(self) -> list[float] | None:
        """``fit$fvar``: the variances of the sparse frailty coefficients."""
        return None if self.penalized is None else self.penalized.fvar

    @property
    def penalty(self) -> list[float] | None:
        """``fit$penalty`` of a penalized fit: ``c(0, P)``."""
        return None if self.penalized is None else list(self.penalized.penalty)

    @property
    def pterms(self) -> dict[str, int] | None:
        """``fit$pterms``: 0 for an ordinary term, 1 for a penalized one, 2 for a sparse
        frailty, by term."""
        if self.penalized is None:
            return None
        return dict(zip(_term_labels(self), self.penalized.pterms, strict=True))

    @property
    def assign2(self) -> dict[str, list[int]] | None:
        """``fit$assign2``: the 0-based coefficients of every term."""
        if self.penalized is None:
            return None
        return dict(zip(_term_labels(self), self.penalized.assign2, strict=True))

    @property
    def history(self) -> dict[str, Any] | None:
        """``fit$history``: the ``PenaltyHistory`` of every penalized term, by term."""
        if self.penalized is None:
            return None
        pterms = self.penalized.pterms
        labels = [label for label, kind in zip(_term_labels(self), pterms, strict=True) if kind]
        histories = list(self.penalized.history)
        terms = [
            term
            for _, term in _model_terms(self)
            if isinstance(term, _PenaltyDesignTerm) and term.penalized
        ]
        if any(term.controller_history is not None for term in terms):
            histories = [
                term.controller_history() if term.controller_history is not None else history
                for term, history in zip(terms, histories, strict=True)
            ]
        return dict(zip(labels, histories, strict=True))

    @property
    def coefficients(self) -> list[float]:
        return [float(value) for value in self.fit.coefficients]

    @property
    def xlevels(self) -> dict[str, list[str]] | None:
        """R's ``fit$xlevels``: the levels of the factor and ``strata()`` variables."""

        data = None if self._frame is None else self._frame.data
        return _fitted_xlevels(self.design, data, self.strata_levels)

    @property
    def contrasts(self) -> dict[str, Any] | None:
        """R's ``fit$contrasts``: the coding of each factor variable."""

        return _model_matrix_contrasts(self.design) or None

    @property
    def var(self) -> list[list[float]]:
        return self.fit.var

    @property
    def naive_var(self) -> list[list[float]] | None:
        return self.fit.naive_var

    @property
    def robust(self) -> bool:
        return self.fit.naive_var is not None

    @property
    def loglik(self) -> list[float]:
        """``fit$loglik``: null and fitted values (one value for a null model, as R;
        a penalized fit without coefficients, a frailty alone, keeps both)."""

        values = list(self.fit.loglik)
        return values if self.coefficient_names or self.penalized is not None else values[:1]

    @property
    def score(self) -> float | None:
        return float(self.fit.score) if self.coefficient_names else None

    @property
    def rscore(self) -> float | None:
        return self.fit.rscore

    @property
    def wald_test(self) -> float | None:
        if not self.coefficient_names:
            return None
        return float(self.fit.wald_test)

    @property
    def iter(self) -> int | list[int] | None:
        if self.penalized is not None:
            return list(self.penalized.iter)
        if not self.coefficient_names:
            return None
        return int(self.fit.iter)

    @property
    def linear_predictors(self) -> list[float]:
        return self.fit.linear_predictors

    @property
    def residuals(self) -> list[float]:
        return self.fit.residuals

    @property
    def means(self) -> list[float]:
        return self.fit.means

    @property
    def method(self) -> str:
        return _TIE_METHOD_NAMES[int(self.fit.method)]

    @property
    def nevent(self) -> int:
        return int(self.fit.nevent)

    @property
    def nvar(self) -> int:
        return len(self.coefficient_names)

    @property
    def x(self) -> list[list[float]]:
        # The engine getter builds new nested lists on every read; copying them
        # again in Python only feeds the garbage collector.
        return self.fit.x

    @property
    def weights(self) -> list[float] | None:
        """``fit$weights``: the case weights, present only when some differ from 1."""

        values = self.fit.weights
        return values if any(value != 1.0 for value in values) else None

    @property
    def offset(self) -> list[float] | None:
        values = self.fit.offset
        return values if any(value != 0.0 for value in values) else None

    @property
    def strata(self) -> list[str | None] | None:
        """``fit$strata``: the stratum label of every row, ``None`` when unstratified
        (a multi-state fit to a formula list may keep a row without one)."""

        codes = self.fit.strata
        if codes is None or not self.strata_levels:
            return None
        return [self.strata_levels[int(code)] for code in codes]

    def predict(self, newdata: Any | None = None, **kwargs: Any) -> Any:
        return predict_coxph(self, newdata, **kwargs)

    def survfit(
        self, newdata: Any | None = None, **kwargs: Any
    ) -> CoxSurvfitResult | CoxSurvfitMultiStateResult:
        return survfit_coxph(self, newdata, **kwargs)

    def summary(
        self, conf_int: float = 0.95, scale: float = 1.0, terms: bool = False
    ) -> SummaryCoxphResult | SummaryCoxphPenalResult | CoxphModel:
        return summary_coxph(self, conf_int=conf_int, scale=scale, terms=terms)


@dataclass(frozen=True)
class ClogitModel(CoxphModel):
    """R's ``clogit`` object (class ``c("clogit", "coxph")``)."""


def _has_strata(fit: CoxphModel) -> bool:
    return bool(fit.strata_levels)


def _aliased(fit: CoxphModel) -> list[bool]:
    return [math.isnan(value) for value in fit.coefficients]


def _active_assign(fit: CoxphModel) -> list[list[int]]:
    """``fit$assign`` restricted to the estimable columns, one entry per term."""

    aliased = _aliased(fit)
    return [[col for col in cols if not aliased[col]] for cols in fit.assign.values()]


def _fit_frame(fit: CoxphModel) -> _ModelFrame:
    if fit._frame is None:
        raise TypeError("the fit keeps no model frame")
    return fit._frame


def _model_terms(fit: CoxphModel) -> list[tuple[str, _DesignTerm]]:
    """The model's covariate terms, labelled (R's ``names(fit$pterms)``): those of
    ``fit.assign`` plus a sparse frailty, which has no coefficients."""

    frame = _fit_frame(fit)
    return list(zip(frame.assign, frame.design.covariates, strict=True))


def _term_labels(fit: CoxphModel) -> list[str]:
    return [label for label, _term in _model_terms(fit)]


def _sparse_term(fit: CoxphModel) -> int | None:
    """The position among :func:`_model_terms` of a sparse penalized term."""

    if fit.penalized is None or 2 not in fit.penalized.pterms:
        return None
    return list(fit.penalized.pterms).index(2)


def _coxph_df(fit: CoxphModel) -> float:
    """The model degrees of freedom of R's summary, anova and logLik methods:
    ``sum(fit$df)`` for a penalized fit, else the number of non-NA coefficients."""

    if fit.penalized is not None:
        return float(sum(fit.penalized.df))
    return sum(1 for value in fit.coefficients if not math.isnan(value))


def _obrien_time_transform(
    x: Sequence[float],
    time: Sequence[float],
    riskset: Sequence[int],
    weights: Sequence[float] | None,
) -> list[float]:
    """R's default ``tt``: O'Brien's logit rank within each risk set."""

    del time, weights
    out = [0.0] * len(x)
    groups: dict[int, list[int]] = {}
    categories = _categories(x)
    ranks = x if categories is None else [categories.index(value) for value in x]
    for idx, group in enumerate(riskset):
        groups.setdefault(group, []).append(idx)
    for members in groups.values():
        order = sorted(members, key=lambda idx: ranks[idx])
        size = len(order)
        pos = 0
        while pos < size:
            end = pos
            while end + 1 < size and x[order[end + 1]] == x[order[pos]]:
                end += 1
            rank = (pos + end) / 2.0 + 1.0
            for k in range(pos, end + 1):
                out[order[k]] = (rank - 0.5) / (0.5 + size - rank)
            pos = end + 1
    return out


def _tt_functions(tt: Any, count: int) -> list[Callable[..., Any]]:
    if tt is None:
        return [_obrien_time_transform] * count
    functions = list(tt) if isinstance(tt, list | tuple) else [tt]
    if any(not callable(function) for function in functions):
        raise TypeError("The tt argument must contain a function or list of functions")
    if len(functions) != count:
        if len(functions) == 1:
            return functions * count
        raise ValueError("Wrong length for tt argument")
    return functions


@dataclass(frozen=True)
class _CoxData:
    """The rows handed to the engine (after the tt() expansion, when there is one)."""

    y: Surv
    x: list[list[float]] | np.ndarray
    strata: list[int] | np.ndarray | None
    weights: list[float] | np.ndarray | None
    offset: list[float] | None
    cluster: list[Any] | None
    id: list[Any] | None
    design: _FormulaDesign | None = None


class _TimeTransformMetadata(TypedDict, total=False):
    _survival_tt_kind: str
    values: Any
    levels: Sequence[Any]
    names: Sequence[str]
    contrasts: Any
    contrast_names: Sequence[str]
    contrast_label: str | None
    contrast_metadata: dict[str, Any]
    penalty: _core.CoxPenalty | None
    penalty_names: Sequence[str] | None
    exact_names: bool
    report: Callable[..., Any]
    history: Callable[[], Any]


def _time_transform_design(
    term: _CovariateTerm, value: Any, n: int
) -> tuple[_SingleDesignTerm, Any]:
    """Keep the callback's matrix columns or factor levels until model-matrix coding."""
    spline = value if isinstance(value, PsplineResult) else None
    metadata: _TimeTransformMetadata
    if spline is not None:
        metadata = {
            "_survival_tt_kind": "matrix",
            "values": spline.basis,
            "penalty": _core.CoxPenalty.pspline(
                df=spline.df,
                theta=spline.theta,
                nterm=spline.nterm,
                eps=spline.eps,
                method=spline.method,
                intercept=spline.intercept,
            )
            if spline.penalty
            else None,
        }
    elif isinstance(value, CoxPenaltyBasis):
        if not isinstance(value.penalty, _core.CoxPenalty):
            raise TypeError("a CoxPenaltyBasis requires a native CoxPenalty")
        metadata = {
            "_survival_tt_kind": "matrix",
            "values": value.basis,
            "penalty": value.penalty,
            "penalty_names": value.column_names,
            "exact_names": value.column_names is not None,
            "levels": getattr(value, "levels", ()),
        }
    else:
        metadata = (
            cast(_TimeTransformMetadata, value)
            if isinstance(value, Mapping) and "_survival_tt_kind" in value
            else {}
        )
    source = metadata.get("values", value)
    values = _coerce_array_like(source, "tt result")
    if len(values) != n:
        raise ValueError("the tt function must return one value per expanded row")
    kind = metadata.get("_survival_tt_kind")
    if kind == "factor" or (
        kind != "matrix"
        and (
            _categories(source) is not None
            or (
                any(not _is_missing_value(v) for v in values)
                and all(
                    isinstance(v, str) or _is_bool_like(v) or _is_missing_value(v) for v in values
                )
            )
        )
    ):
        declared = metadata.get("levels")
        levels = (
            tuple(declared)
            if declared is not None
            else _model_frame_levels(
                source, tuple(dict.fromkeys(v for v in values if not _is_missing_value(v)))
            )
        )
        if len(levels) < 2:
            raise ValueError("contrasts can be applied only to factors with 2 or more levels")
        contrast = metadata.get("contrasts")
        contrast_names = metadata.get("contrast_names")
        source_contrast = getattr(source, "contrast", None)
        if contrast is None and source_contrast is not None:
            return _with_factor_contrasts(
                _CategoricalDesignTerm(term, levels), source_contrast
            ), values
        ordered = getattr(
            source, "ordered", getattr(getattr(source, "dtype", None), "ordered", False)
        )
        if contrast is None and ordered:
            from ._contrasts import _contr_poly

            contrast, contrast_names = _contr_poly(len(levels))
        if contrast is not None:
            rows = _as_matrix_rows(contrast, "tt factor contrasts", allow_empty_columns=False)
            if (
                len(rows) != len(levels)
                or contrast_names is None
                or len(contrast_names) != len(rows[0])
            ):
                raise ValueError("tt factor contrasts must match the levels and column names")
            return _CategoricalDesignTerm(
                term,
                levels,
                contrasts=tuple(tuple(row) for row in rows),
                contrast_names=tuple(contrast_names),
                contrast_label=metadata.get("contrast_label", "contr.poly" if ordered else None),
                contrast_metadata=metadata.get("contrast_metadata"),
            ), values
        return _CategoricalDesignTerm(term, levels), values
    matrix = (
        kind == "matrix"
        or isinstance(source, Mapping)
        or (getattr(source, "ndim", None) == 2)
        or (values and isinstance(values[0], (list, tuple)))
    )
    if matrix:
        rows = _as_matrix_rows(values, "tt result", allow_empty_columns=False)
        width = len(rows[0])
        suffixes = metadata.get("names") or _matrix_input_column_names(source)
        if width == 1:
            suffixes = ("",)
        if suffixes is None:
            suffixes = tuple(str(j + 1) for j in range(width)) if width > 1 else ("",)
        if len(suffixes) != width:
            raise ValueError("tt matrix column names must match its width")
        names = tuple(_covariate_term_name(term) + str(name) for name in suffixes)
        matrix_names = names
        penalty = metadata.get("penalty")
        if penalty is not None:
            if penalty.kind == "pspline":
                if spline is None:
                    raise ValueError("a spline time transform requires a PsplineResult basis")
                first = 1 if spline.intercept else 3
                names = tuple(f"ps({term.column}){first + j}" for j in range(width))
            penalty_names = metadata.get("penalty_names")
            if penalty_names is not None:
                names = tuple(
                    str(name) for name in _materialize_1d(penalty_names, "tt penalty names")
                )
            if len(names) == 1 and not metadata.get("exact_names"):
                names *= width
            if len(names) != width:
                raise ValueError("tt penalty column names must match its width")
            return _PenaltyDesignTerm(
                term,
                (term.column,),
                names,
                penalty,
                levels=tuple(metadata.get("levels", ())),
                report=metadata.get("report"),
                controller_history=metadata.get("history"),
                matrix_names=matrix_names,
                contrast_metadata=metadata.get("contrast_metadata"),
                nterm=spline.nterm if spline is not None else 0,
                degree=spline.degree if spline is not None else 3,
                boundary=spline.boundary_knots if spline is not None else None,
                intercept=spline.intercept if spline is not None else False,
                combine=tuple(spline.combine)
                if spline is not None and spline.combine is not None
                else None,
            ), rows
        return _MatrixDesignTerm(term, names), rows
    return _NumericDesignTerm(term), list(map(float, values))


def _tt_expand(frame: _ModelFrame, tt: Any, tt_terms: list[_CovariateTerm]) -> _CoxData:
    """coxph.R's tt() section: one row per (risk set, subject at risk)."""

    y = frame.y
    start_arr = y._start_array()
    if start_arr is None:
        counts = _core.coxcount1(
            _core.SurvivalData(y._time_array(), y._event_array()), frame.strata
        )
    else:
        counts = _core.coxcount2(
            _core.CountingProcessData(start_arr, y._time_array(), y._event_array()),
            frame.strata,
        )
    # The expansion has one row per subject at risk at each event time, so build its
    # columns in bulk. The native getters already return lists of Python numbers.
    tindex = counts.index
    nrisk = np.asarray(counts.nrisk, dtype=np.intp)
    # coxcount's times are finite and its statuses 0/1, which Surv() would keep as they are.
    new_y = Surv._from_normalized(
        time=np.repeat(np.asarray(counts.time, dtype=np.float64), nrisk).tolist(),
        event=counts.status,
        start=None,
        time2=None,
        surv_type="right",
    )
    riskset_codes = np.repeat(np.arange(len(nrisk)), nrisk)
    riskset = riskset_codes.tolist()
    # Neither the expanded rows' names nor their response is read here; model_matrix
    # rebuilds the names from the fit's frame when it is asked for them.
    data = _formula_data_rows(
        frame.formula, frame.data, tindex, frame.n, row_names=False, response=False
    )
    weights = None if frame.weights is None else [float(frame.weights[i]) for i in tindex]
    transformed: dict[_CovariateTerm, Any] = {}
    replacements: dict[_CovariateTerm, _SingleDesignTerm] = {}
    categorical: dict[_CovariateTerm, list[Any]] = {}
    for term, function in zip(tt_terms, _tt_functions(tt, len(tt_terms)), strict=True):
        source = _column_source(data, term.column)
        values = source if _categories(source) is not None else _column(data, term.column)
        args = (values, list(new_y.time), (riskset_codes + 1).tolist(), weights)
        result = function(*args)
        replacement, result = _time_transform_design(term, result, len(tindex))
        replacements[term] = replacement
        if isinstance(replacement, _CategoricalDesignTerm):
            categorical[term] = result
        else:
            transformed[term] = result
    covariates: list[_DesignTerm] = []
    for spec in frame.design.covariates:
        if isinstance(spec, _InteractionDesignTerm):
            factors = tuple(replacements.get(factor.term, factor) for factor in spec.factors)
            if any(
                isinstance(factor, _PenaltyDesignTerm) and factor.penalized for factor in factors
            ):
                raise ValueError("Penalty terms cannot be in an interaction")
            covariates.append(replace(spec, factors=factors))
        else:
            covariates.append(replacements.get(spec.term, spec))
    design = replace(
        frame.design,
        covariates=tuple(
            _design_contrasts(
                covariates,
                True,
                (
                    _strata_covariate(item.spec)
                    for item in frame.terms.model_terms
                    if isinstance(item, _ModelStrataTerm)
                ),
            )
        ),
    )
    return _CoxData(
        y=new_y,
        x=_design_array_from_spec(
            data, design, len(tindex), evaluated=transformed, factor_values=categorical
        ),
        strata=riskset,
        weights=weights,
        offset=None if frame.offset is None else list(map(frame.offset.__getitem__, tindex)),
        cluster=None if frame.cluster is None else list(map(frame.cluster.__getitem__, tindex)),
        id=None if frame.id is None else list(map(frame.id.__getitem__, tindex)),
        design=design,
    )


def _offset_mean(values: list[float]) -> float:
    total = sum(values)
    if math.isfinite(total):
        return total / len(values)
    scale = max(abs(value) for value in values)
    return max(-1.0, min(1.0, sum(value / scale for value in values) / len(values))) * scale


def _check_init(
    init: Any, x: list[list[float]] | np.ndarray, offset: list[float] | None
) -> list[float]:
    """coxph.R's check of ``init``: ``exp(X %*% init - sum(colMeans(X) * init) + offset)``
    at the centred offset must neither overflow nor underflow everywhere."""

    values = _float_vector(init, "init")
    if isinstance(x, np.ndarray):
        x = x.tolist()
    nvar = len(x[0]) if x else 0
    if len(values) != nvar:
        raise ValueError("wrong length for init argument")
    n = len(x)
    means = [sum(row[col] for row in x) / n for col in range(nvar)] if n else []
    center = sum(mean * value for mean, value in zip(means, values, strict=True))
    offset_mean = _offset_mean(offset) if offset is not None else 0.0
    risks = []
    for idx, row in enumerate(x):
        eta = sum(a * b for a, b in zip(row, values, strict=True)) - center
        if offset is not None:
            eta += offset[idx] - offset_mean
        try:
            risks.append(math.exp(eta))
        except OverflowError:
            risks.append(math.inf)
    if any(math.isinf(risk) for risk in risks) or (risks and all(risk == 0.0 for risk in risks)):
        raise ValueError("initial values lead to overflow or underflow of the exp function")
    return values


def _robust_default(
    data: _CoxData,
    has_cluster: bool,
) -> bool:
    """coxph.R: robust when a cluster, non-integer weights, or an id with >1 event."""

    if data.weights is None:
        has_rwt = False
    elif isinstance(data.weights, np.ndarray):
        has_rwt = bool((data.weights != np.floor(data.weights)).any())
    else:
        has_rwt = any(w != math.floor(w) for w in data.weights)
    has_id_events = False
    if data.id is not None:
        seen: set[Any] = set()
        for id_value, event in zip(data.id, data.y.event, strict=True):
            if event == 1:
                if id_value in seen:
                    has_id_events = True
                    break
                seen.add(id_value)
    return has_cluster or has_rwt or has_id_events


def _cluster_codes(values: Sequence[Any]) -> list[int]:
    """``match(cluster, unique(cluster))`` as 0-based codes."""

    codes = {value: idx for idx, value in enumerate(_label_levels(list(values), "cluster"))}
    return [codes[value] for value in values]


def _concordance_summary(cfit: Any) -> dict[str, float]:
    """``fit$concordance``: the summed counts, C and its se of the fit's
    ``concordancefit(reverse=TRUE)`` (NA C and se for data without events)."""

    counts = cfit.count
    variance = cfit.var[0][0] if cfit.var is not None else math.nan
    return {
        "concordant": sum(row.concordant for row in counts),
        "discordant": sum(row.discordant for row in counts),
        "tied.x": sum(row.tied_x for row in counts),
        "tied.y": sum(row.tied_y for row in counts),
        "tied.xy": sum(row.tied_xy for row in counts),
        "concordance": cfit.concordance[0],
        "std": math.sqrt(variance),
    }


def _cox_fit_diagnostic_messages(
    fit: Any,
    iter_max: int,
    eps: float | None,
    toler_inf: float | None,
    *,
    offset_centered: bool = True,
) -> list[str]:
    """The convergence warnings of R's Cox fitters for an engine fit.

    ``infs = |u %*% imat|``, with the fitter's model-based variance (the naive one of a
    robust fit): after the iterations ran out the fit may be infinite; a converged fit
    whose score still moves a coefficient by more than ``toler.inf`` of its size
    converged before that variable did.  ``coxph.fit`` (right-censored
    Breslow/Efron) also flags a non-finite score; ``agreg.fit`` ((start, stop]
    Breslow/Efron) flags a non-finite score or ``infs > toler.inf * (1 + |coef|)``
    without the ``eps`` floor and stops on an overflowed fit; ``coxexact.fit`` and
    ``agexact.fit`` keep only the ``eps`` and ``toler.inf`` tests.
    """

    coef = list(fit.coefficients)
    nvar = len(coef)
    if iter_max <= 1:
        return []
    if nvar == 0:
        return (
            ["Ran out of iterations and did not converge"]
            if not offset_centered and int(fit.method) == 2 and fit.flag == 1000
            else []
        )
    eps_value = 1e-9 if eps is None else float(eps)
    toler = math.sqrt(eps_value) if toler_inf is None else float(toler_inf)
    u = list(fit.first)
    naive_var = getattr(fit, "naive_var", None)
    var = fit.var if naive_var is None else naive_var
    infs = [abs(sum(u[i] * var[i][j] for i in range(nvar))) for j in range(nvar)]
    info = fit.info
    if info is not None:
        raw = [0.0 if math.isnan(b) and var[j][j] == 0.0 else b for j, b in enumerate(coef)]
        if not all(math.isfinite(value) for value in [*raw, *(v for row in var for v in row)]):
            raise ValueError(
                "routine failed due to numeric overflow."
                "This should never happen.  Please contact the author."
            )
        if info[3] > 0:
            return ["Ran out of iterations and did not converge"]
        which = [
            j + 1
            for j in range(nvar)
            if not math.isfinite(u[j]) or infs[j] > toler * (1.0 + abs(raw[j]))
        ]
        suffix = "; beta may be infinite. "
    elif _TIE_METHOD_NAMES[int(fit.method)] == "exact":
        if fit.flag == 1000:
            return ["Ran out of iterations and did not converge"]
        which = [
            j + 1 for j in range(nvar) if infs[j] > eps_value and infs[j] > toler * abs(coef[j])
        ]
        suffix = "; beta may be infinite. "
    else:
        if fit.flag == 1000:
            messages = ["Ran out of iterations and did not converge"]
            lp_max = max(fit.linear_predictors)
            if offset_centered:
                offset = list(fit.offset)
                lp_max -= _offset_mean(offset)
            if lp_max > 500 or any(not math.isfinite(value) for value in infs):
                messages.append("one or more coefficients may be infinite")
            return messages
        which = [
            j + 1
            for j in range(nvar)
            if not math.isfinite(u[j]) or (infs[j] > eps_value and infs[j] > toler * abs(coef[j]))
        ]
        suffix = "; coefficient may be infinite. "
    if not which:
        return []
    return ["Loglik converged before variable " + ",".join(map(str, which)) + suffix]


def _coxph_fit_frame(
    frame: _ModelFrame,
    *,
    method: str,
    init: Any | None,
    iter_max: int,
    eps: float | None,
    toler_chol: float | None,
    timefix: bool,
    robust: bool | None,
    singular_ok: bool,
    nocenter: list[float] | None,
    tt: Any,
    keep_model: bool,
    toler_inf: float | None = None,
    outer_max: int | None = None,
) -> CoxphModel:
    """coxph.R after the model frame: timefix, tt(), robust/cluster, the fit (or the
    fit of data without events), the convergence warnings and the concordance."""

    if frame.y.type not in {"right", "counting"}:
        raise ValueError(f'Cox model doesn\'t support "{frame.y.type}" survival data')
    y = _aeq_surv_fast(frame.y) if timefix else frame.y
    tt_terms = _tt_terms(frame.design)
    if tt_terms:
        if keep_model:
            raise ValueError("'model=TRUE' not supported for models with tt terms")
        data = _tt_expand(replace(frame, y=y), tt, tt_terms)
        if data.design is None:
            raise RuntimeError("time transformation did not produce a design")
        names, assign = _design_names_and_assign(data.design)
        frame = replace(frame, design=data.design, names=names, assign=assign)
    else:
        data = _CoxData(
            y=y,
            x=frame.x,
            strata=frame.strata,
            weights=frame.weights,
            offset=frame.offset,
            cluster=frame.cluster,
            id=frame.id,
        )
    if data.offset is not None and any(
        not math.isfinite(value) or value > _LOG_DOUBLE_MAX for value in data.offset
    ):
        raise ValueError("offsets must lead to a finite risk score")

    has_cluster = data.cluster is not None
    use_robust = _robust_default(data, has_cluster) if robust is None else robust
    cluster: list[int] | None = None
    if has_cluster:
        if not use_robust:
            _warn_outside_package(
                "cluster specified with robust=FALSE, cluster ignored", RuntimeWarning
            )
        cluster = _cluster_codes(data.cluster or [])
    elif use_robust and data.id is not None:
        cluster = _cluster_codes(data.id)
    if use_robust and cluster is None:
        if data.y._start_array() is None or robust is None:
            cluster = list(range(len(data.y)))
        else:
            raise ValueError("one of cluster or id is needed")
    events = data.y._event_array()
    no_events = not bool(events.any())
    if not no_events:
        finite_predictors = (
            bool(np.isfinite(data.x).all())
            if isinstance(data.x, np.ndarray)
            else all(math.isfinite(value) for row in data.x for value in row)
        )
        if not finite_predictors:
            raise ValueError("data contains an infinite predictor")
    init_values = None if init is None or no_events else _check_init(init, data.x, data.offset)
    penalized_terms = (
        []
        if no_events
        else [
            term
            for term in frame.design.covariates
            if isinstance(term, _PenaltyDesignTerm) and term.penalized
        ]
    )
    penalized = None
    sparse_values = None
    if penalized_terms:
        if use_robust:
            _warn_outside_package(
                "the robust variance is not defined for a penalized model, option ignored",
                RuntimeWarning,
            )
            use_robust = False
        penalized = _core.coxpenal_fit(
            data.y._time_array(),
            events,
            data.x,
            penalties=[term.penalty for term in penalized_terms],
            pcols=[list(frame.assign[_design_term_name(term)]) for term in penalized_terms],
            assign=[list(columns) for columns in frame.assign.values()],
            entry=data.y._start_array(),
            strata=data.strata,
            weights=data.weights,
            offset=data.offset,
            method=method,
            init=init_values,
            iter_max=iter_max,
            outer_max=outer_max,
            eps=eps,
            toler_chol=toler_chol,
            nocenter=nocenter,
            cluster=cluster,
        )
        fit = penalized.coxph
        sparse = next((term for term in penalized_terms if term.penalty.sparse), None)
        if sparse is not None:
            column = frame.assign[_design_term_name(sparse)][0]
            sparse_values = (
                tuple(data.x[:, column].tolist())
                if isinstance(data.x, np.ndarray)
                else tuple(row[column] for row in data.x)
            )
        dense = [
            i
            for i, term in enumerate(frame.design.covariates)
            if not (isinstance(term, _PenaltyDesignTerm) and term.penalized and term.penalty.sparse)
        ]
        design = replace(
            frame.design,
            covariates=tuple(frame.design.covariates[i] for i in dense),
            term_assignments=tuple(frame.design.term_assignments[i] for i in dense),
        )
        names, assign = _design_names_and_assign(design)
    else:
        fit = _core.coxph_fit(
            data.y._time_array(),
            events,
            data.x,
            entry=data.y._start_array(),
            strata=data.strata,
            weights=data.weights,
            offset=data.offset,
            method=method,
            init=init_values,
            iter_max=iter_max,
            eps=eps,
            toler_chol=toler_chol,
            nocenter=nocenter,
            cluster=cluster,
            robust=use_robust,
        )
        design, names, assign = frame.design, frame.names, frame.assign
    if not no_events:
        aliased = [idx for idx, value in enumerate(fit.coefficients) if math.isnan(value)]
        if aliased and not singular_ok:
            columns = " ".join(str(idx + 1) for idx in aliased)
            raise ValueError(f"X matrix deemed to be singular; variable {columns}")
        if penalized is None:
            for message in _cox_fit_diagnostic_messages(fit, iter_max, eps, toler_inf):
                _warn_outside_package(message, RuntimeWarning)
        elif iter_max > 1 and penalized.inner_failures:
            _warn_outside_package(
                "Inner loop failed to coverge for iterations "
                + " ".join(map(str, penalized.inner_failures)),
                RuntimeWarning,
            )
    if tt_terms:
        max_stratum = (
            int(data.strata.max())
            if isinstance(data.strata, np.ndarray) and data.strata.size
            else max(data.strata or [-1])
            if not isinstance(data.strata, np.ndarray)
            else -1
        )
        out_strata_levels = tuple(str(i + 1) for i in range(max_stratum + 1))
    else:
        out_strata_levels = frame.strata_levels
    return CoxphModel(
        fit=fit,
        formula=frame.formula,
        design=design,
        terms=frame.terms,
        coefficient_names=tuple(names),
        assign=dict(assign),
        y=data.y,
        strata_levels=out_strata_levels,
        concordance=_concordance_summary(fit.concordance),
        n=frame.n,
        timefix=timefix,
        tt=bool(tt_terms),
        id=None if data.id is None else tuple(data.id),
        cluster=None if data.cluster is None else tuple(data.cluster),
        cluster_levels=frame.cluster_levels,
        id_levels=frame.id_levels,
        model=frame.model_frame() if keep_model else None,
        weights_column=frame.weights_column,
        id_column=frame.id_column,
        penalized=penalized,
        na_action=frame.na_action,
        _frame=replace(frame, x=[]),
        _sparse_values=sparse_values,
        _prediction_rows=frame.row_names,
    )


def _coxph_model_frame(fit: CoxphModel) -> dict[str, Any]:
    """R's ``model.frame(fit)`` for a Cox model: ``fit$model`` when the fit kept it
    (``model=TRUE``), else the model frame rebuilt from the data it was fitted to."""

    if fit.model is not None:
        return fit.model
    return _timeline_model_frame(_fit_frame(fit).model_frame(), fit.formula)


def _surv_design_formula(response: Surv, design: Any) -> tuple[str, dict[str, Any]]:
    """A formula and data for ``coxph(<Surv>, x = <matrix or data frame>)``: the response
    columns and the design as named columns."""

    if isinstance(design, bool) or design is None:
        raise TypeError("a design matrix x is required with a Surv response")
    if response.type not in {"right", "counting"}:
        raise ValueError("a Surv response with a design must be right censored")
    rows = _as_rows(design, "x")
    if len(rows) != len(response):
        raise ValueError("x must have the same number of rows as the Surv response")
    names = _matrix_input_column_names(design)
    if names is None or len(names) != len(rows[0]):
        names = tuple(f"x{idx + 1}" for idx in range(len(rows[0])))
    if any(not name.isidentifier() for name in names):
        raise ValueError("the columns of x must have syntactic names")
    data: dict[str, Any] = {
        "survival_time_": list(response.time),
        "survival_status_": response._event_codes(),
    }
    surv = "Surv(survival_time_, survival_status_)"
    if response.start is not None:
        data["survival_start_"] = list(response.start)
        surv = "Surv(survival_start_, survival_time_, survival_status_)"
    for col, name in enumerate(names):
        data[name] = [row[col] for row in rows]
    return f"{surv} ~ {' + '.join(names)}", data


_COXPH_CONTROL_KWARGS = ("iter.max", "toler.chol", "toler.inf", "outer.max")


def _control_number(value: Any, message: str, *, zero_ok: bool = False) -> float:
    """coxph.control's ``if (!is.numeric(x) || x <= 0) stop(message)`` (``x < 0`` when
    ``zero_ok``)."""

    if not isinstance(value, numbers.Real) or _is_bool_like(value):
        raise TypeError(message)
    numeric = float(value)
    if not (numeric >= 0.0 if zero_ok else numeric > 0.0):
        raise ValueError(message)
    return numeric


def _control_integer(value: Any, message: str, *, zero_ok: bool = False) -> int:
    """A checked coxph.control option through ``as.integer()``: truncated, and refused
    with the option's message where as.integer gives ``NA`` (outside R's integer
    range)."""

    numeric = _control_number(value, message, zero_ok=zero_ok)
    if numeric >= 2.0**31:
        raise ValueError(message)
    return int(numeric)


def coxph_control(
    eps: Any = 1e-9,
    toler_chol: Any = _TOLER_CHOL,
    iter_max: Any = 20,
    toler_inf: Any | None = None,
    outer_max: Any = 10,
    timefix: Any = True,
    survcheckallow: Any = "gap",
    **kwargs: Any,
) -> dict[str, Any]:
    """R's ``coxph.control``: the checked fitting options under R's names.

    ``toler_inf`` defaults to ``sqrt(eps)``; ``iter_max`` and ``outer_max`` are
    truncated to integers; ``toler.chol``, ``iter.max``, ``toler.inf`` and
    ``outer.max`` may also be given with their dotted names.  Warns, as R does, when
    ``eps`` is not above ``toler_chol``.  ``survcheckallow`` names the survcheck flags
    (``overlap``, ``gap``, ``jump``, ``teleport``) a multi-state fit lets through.
    """

    toler_chol = _pop_dotted_keyword(kwargs, "toler.chol", "toler_chol", toler_chol, _TOLER_CHOL)
    iter_max = _pop_dotted_keyword(kwargs, "iter.max", "iter_max", iter_max, 20)
    toler_inf = _pop_dotted_keyword(kwargs, "toler.inf", "toler_inf", toler_inf, None)
    outer_max = _pop_dotted_keyword(kwargs, "outer.max", "outer_max", outer_max, 10)
    if kwargs:
        raise TypeError(f"unused argument(s): {', '.join(sorted(kwargs))}")
    iterations = _control_integer(iter_max, "Invalid value for iterations", zero_ok=True)
    eps_value = _control_number(eps, "Invalid convergence criteria")
    toler_value = _control_number(toler_chol, "invalid value for toler.chol")
    if eps_value <= toler_value:
        _warn_outside_package("For numerical accuracy, tolerance should be < eps", RuntimeWarning)
    inf_value = (
        math.sqrt(eps_value)
        if toler_inf is None
        else _control_number(toler_inf, "The toler.inf setting must be >0")
    )
    if not _is_bool_like(timefix):
        raise TypeError("timefix must be TRUE or FALSE")
    outer = _control_integer(outer_max, "invalid value for outer.max")
    from ._coxphms import _survcheckallow

    _survcheckallow(survcheckallow)
    return {
        "eps": eps_value,
        "toler.chol": toler_value,
        "iter.max": iterations,
        "toler.inf": inf_value,
        "outer.max": outer,
        "timefix": bool(timefix),
        "survcheckallow": survcheckallow,
    }


def coxph(
    formula: str | Surv | list[str] | tuple[str, ...] | None = None,
    data: Any | None = None,
    *,
    weights: Any | None = None,
    subset: Any | None = None,
    na_action: str | None = _DEFAULT_NA_ACTION,
    init: Any | None = None,
    control: Any | None = None,
    ties: str | None = None,
    method: str | None = None,
    singular_ok: Any = True,
    robust: Any | None = None,
    model: Any = False,
    x: Any = False,
    y: Any = True,
    tt: Any | None = None,
    id: Any | None = None,
    cluster: Any | None = None,
    istate: Any | None = None,
    statedata: Any | None = None,
    nocenter: Any = (-1, 0, 1),
    offset: Any | None = None,
    strata: Any | None = None,
    iter_max: Any | None = None,
    eps: Any | None = None,
    toler_chol: Any | None = None,
    toler_inf: Any | None = None,
    outer_max: Any | None = None,
    timefix: Any | None = None,
    survcheckallow: Any | None = None,
    **kwargs: Any,
) -> CoxphModel:
    """Fit a Cox proportional hazards model (R's ``coxph``).

    ``formula`` is an R formula string with a ``Surv`` response; ``strata()``,
    ``cluster()``, ``offset()`` and ``tt()`` terms are honoured, as are the
    ``weights``/``offset``/``strata``/``cluster``/``id`` arguments given as vectors
    or as column names of ``data``.  As in R, the :func:`coxph_control` options
    (``eps``, ``toler_chol``, ``iter_max``, ``toler_inf``, ``outer_max``, ``timefix``,
    ``survcheckallow``, dotted or not) are used when no ``control`` is given, and
    ignored otherwise.

    A multi-state response (``Surv(time, state)`` or ``Surv(start, stop, state)`` with a
    factor ``state``) fits R's multi-state model, a :class:`CoxphmsModel`; it needs
    ``id``, and ``istate`` gives the state each row starts in.  ``formula`` may then be
    R's list of formulas (a list of strings): the first with the response and the
    default covariates, then lines ``from:to ~ covariates / options`` (options
    ``common`` and ``shared``), whose state names ``statedata`` may extend.
    """

    formula = _pop_dotted_keyword(kwargs, "response", "formula", formula, None)
    formula = _without_survival_namespace(formula)
    na_action = _pop_dotted_keyword(kwargs, "na.action", "na_action", na_action, _DEFAULT_NA_ACTION)
    singular_ok = _pop_dotted_keyword(kwargs, "singular.ok", "singular_ok", singular_ok, True)
    control_args = {
        name: value
        for name, value in (
            ("iter_max", iter_max),
            ("eps", eps),
            ("toler_chol", toler_chol),
            ("toler_inf", toler_inf),
            ("outer_max", outer_max),
            ("timefix", timefix),
            ("survcheckallow", survcheckallow),
        )
        if value is not None
    }
    control_args.update({key: kwargs.pop(key) for key in _COXPH_CONTROL_KWARGS if key in kwargs})
    if kwargs:
        raise TypeError(f"Argument {', '.join(sorted(kwargs))} not matched")
    if formula is None:
        raise TypeError("a formula argument is required")
    formulas = None
    if isinstance(formula, list | tuple):
        from ._coxphms import _formula_list

        formulas = _formula_list(formula, statedata)
        formula = formulas.master
    elif isinstance(formula, Surv):
        formula, data = _surv_design_formula(formula, x)
        x = False
    _ = _normalize_bool_option_with_default(x, "x", False)
    _ = _normalize_bool_option_with_default(y, "y", True)

    method_name = _cox_tie_method(method, ties)
    options = (
        coxph_control(**control_args)
        if control is None
        else coxph_control(**_control_mapping(control, "control"))
    )

    arguments = {
        "weights": weights,
        "offset": offset,
        "strata": strata,
        "cluster": cluster,
        "id": id,
        "istate": istate,
    }
    data, arguments = _prepare_formula_inputs(data, subset=subset, **arguments)
    subset = arguments.pop("subset")
    fit_formula = formula
    timeline = _timeline_response(formula, data)
    if timeline:
        weights_column = weights if isinstance(weights, str) else None
        id_column = id if isinstance(id, str) else None
        fit_formula, data, arguments = _timeline_counting(
            formula, data, subset, arguments, carry_clusters=False
        )
        subset = None
    else:
        weights_column = None
        id_column = None
        if subset is not None and data is not None:
            subset = _subset_indices(subset, _data_row_count(data, fit_formula))
    frame = _model_frame(
        fit_formula,
        data,
        subset=subset,
        na_action=na_action if formulas is None else "na.pass",
        weights=arguments["weights"],
        offset=arguments["offset"],
        strata_arg=arguments["strata"],
        cluster=arguments["cluster"],
        id=arguments["id"],
        istate=arguments["istate"],
        deferred_na=formulas is not None,
        defer_tt=True,
        as_array=formulas is None,
    )
    if weights_column is not None or id_column is not None:
        frame = replace(
            frame,
            weights_column=frame.weights_column or weights_column,
            id_column=frame.id_column or id_column,
        )
    fit_options: dict[str, Any] = {
        "init": init,
        "iter_max": options["iter.max"],
        "eps": options["eps"],
        "toler_chol": options["toler.chol"],
        "toler_inf": options["toler.inf"],
        "timefix": options["timefix"],
        "robust": _normalize_optional_bool_option(robust, "robust"),
        "singular_ok": _normalize_bool_option_with_default(singular_ok, "singular_ok", True),
        "nocenter": []
        if nocenter is None
        else _normalize_numeric_sequence_or_none(nocenter, "nocenter"),
        "keep_model": _normalize_bool_option_with_default(model, "model", False),
    }
    if frame.y.type in {"mright", "mcounting"}:
        if strata is not None:
            raise ValueError("use strata() terms in the formula for multi-state models")
        from ._coxphms import _survcheckallow, fit_multistate

        source_rows = range(_data_row_count(data, fit_formula)) if subset is None else subset
        fit: CoxphModel = fit_multistate(
            frame,
            row_labels=_row_names(data, source_rows),
            formulas=formulas,
            na_action=na_action,
            method="breslow" if ties is None and method is None else method_name,
            survcheckallow=_survcheckallow(options["survcheckallow"]),
            **fit_options,
        )
    elif formulas is not None:
        raise ValueError("formula is a list but the response is not multi-state")
    else:
        fit = _coxph_fit_frame(
            frame, method=method_name, outer_max=options["outer.max"], tt=tt, **fit_options
        )
    if not timeline:
        return fit
    model = None if fit.model is None else _timeline_model_frame(fit.model, formula)
    return replace(fit, formula=formula, model=model)


def clogit(
    formula: str,
    data: Any | None = None,
    *,
    weights: Any | None = None,
    subset: Any | None = None,
    na_action: str | None = _DEFAULT_NA_ACTION,
    method: str = "exact",
    **kwargs: Any,
) -> ClogitModel:
    """Conditional logistic regression as a stratified Cox model (R's ``clogit``)."""

    na_action = _pop_dotted_keyword(kwargs, "na.action", "na_action", na_action, _DEFAULT_NA_ACTION)
    if not isinstance(formula, str):
        raise TypeError("A formula argument is required")
    response, separator, rhs = formula.partition("~")
    response = response.strip()
    if not separator or not response or not rhs.strip():
        raise ValueError("clogit formula must contain a response and '~'")
    method_name = _match_string_arg(
        method,
        "method",
        ("exact", "approximate", "efron", "breslow"),
        "method must be one of exact, approximate, efron, breslow",
    )
    cox_method = "breslow" if method_name == "approximate" else method_name
    if cox_method == "exact":
        if "cluster(" in rhs:
            raise ValueError("robust variance plus the exact method is not supported")
        if weights is not None:
            _warn_outside_package(
                "weights ignored: not possible for the exact method", RuntimeWarning
            )
            weights = None
    if not _response_arg_columns(_bind_pi(response, data)):
        raise ValueError("clogit response must name a column of data")
    fit = coxph(
        f"Surv(rep(1, length({response})), {response}) ~ {rhs.strip()}",
        data=data,
        weights=weights,
        subset=subset,
        na_action=na_action,
        method=cox_method,
        **kwargs,
    )
    return ClogitModel(**fit.__dict__)


def _scale_factors(scale: Any, n: int) -> list[float]:
    """The summaries' ``scale``: one number, or one per coefficient recycled as R's
    ``beta * scale`` recycles it."""

    if isinstance(scale, str):
        raise TypeError("scale must be numeric")
    values = (
        [_finite_float(scale, "scale")]
        if isinstance(scale, numbers.Real) or getattr(scale, "ndim", None) == 0
        else [_finite_float(value, "scale") for value in _materialize_1d(scale, "scale")]
    )
    if not values:
        raise ValueError("scale must have at least one value")
    return [values[idx % len(values)] for idx in range(n)]


def _coefficient_table(
    fit: CoxphModel, scale: Sequence[float]
) -> tuple[list[str], list[dict[str, float | str]], list[float]]:
    """summary.coxph's coefficient rows under R's column names, and the standard errors
    the tests use (the robust ones of a robust fit), with ``scale[i]`` multiplying the
    ith coefficient.  As in R, ``se(coef)`` of a robust fit is the unscaled naive
    standard error."""

    beta = [value * factor for value, factor in zip(fit.coefficients, scale, strict=True)]
    var = fit.var
    naive = fit.naive_var
    se = [_r_sqrt(var[idx][idx]) * scale[idx] for idx in range(len(beta))]
    rows: list[dict[str, float | str]] = []
    for idx, (name, value) in enumerate(zip(fit.coefficient_names, beta, strict=True)):
        z = value / se[idx] if se[idx] > 0.0 else math.nan
        row: dict[str, float | str] = {"name": name, "coef": value, "exp(coef)": _r_exp(value)}
        if naive is None:
            row["se(coef)"] = se[idx]
        else:
            row["se(coef)"] = _r_sqrt(naive[idx][idx])
            row["robust se"] = se[idx]
        row["z"] = z
        row["Pr(>|z|)"] = _core.pchisq(z * z, 1.0, lower_tail=False)
        rows.append(row)
    columns = ["coef", "exp(coef)", "se(coef)", "z", "Pr(>|z|)"]
    if naive is not None:
        columns.insert(3, "robust se")
    return columns, rows, se


def _conf_int_rows(
    names: Sequence[str], beta: Sequence[float], se: Sequence[float], conf_int: Any
) -> list[dict[str, Any]]:
    """The ``conf.int`` table of the summaries: ``exp(coef)``, ``exp(-coef)`` and the
    limits, from the scaled coefficients and standard errors."""

    level = _normalize_conf_level(conf_int, "conf_int")
    z = NormalDist().inv_cdf((1.0 + level) / 2.0)
    suffix = _r_format_number(round(100 * level, 2), 15)
    return [
        {
            "name": name,
            "exp(coef)": _r_exp(b),
            "exp(-coef)": _r_exp(-b),
            f"lower .{suffix}": _r_exp(b - z * error),
            f"upper .{suffix}": _r_exp(b + z * error),
        }
        for name, b, error in zip(names, beta, se, strict=True)
    ]


def summary_coxph(
    fit: CoxphModel, conf_int: Any = 0.95, scale: Any = 1.0, terms: Any = False
) -> SummaryCoxphResult | SummaryCoxphPenalResult | CoxphModel:
    """R's ``summary.coxph`` (the fit itself for a null model, as R returns the object
    unchanged); a penalized fit dispatches to :func:`summary_coxph_penal`, the only
    method that reads ``terms``."""

    if fit.penalized is not None:
        return summary_coxph_penal(fit, conf_int=conf_int, scale=scale, terms=terms)
    beta = fit.coefficients
    factors = _scale_factors(scale, len(beta))
    if not beta:
        return fit
    df = _coxph_df(fit)
    loglik = fit.loglik
    score = fit.score if fit.score is not None else math.nan
    logtest = -2.0 * (loglik[0] - loglik[1])
    columns, rows, se = _coefficient_table(fit, factors)
    from ._coxphms import CoxphmsModel

    wald = fit.wald_test
    return SummaryCoxphResult(
        n=fit.n,
        nevent=fit.nevent,
        na_action=fit.na_action,
        loglik=list(loglik),
        coefficients=rows,
        conf_int=_conf_int_rows(
            fit.coefficient_names,
            [value * factor for value, factor in zip(beta, factors, strict=True)],
            se,
            conf_int,
        )
        if conf_int
        else None,
        logtest={
            "test": logtest,
            "df": df,
            "pvalue": _core.pchisq(logtest, df, lower_tail=False),
        },
        sctest={"test": score, "df": df, "pvalue": _core.pchisq(score, df, lower_tail=False)},
        rsq={
            "rsq": 1.0 - math.exp(-logtest / fit.n),
            "maxrsq": 1.0 - math.exp(2.0 * loglik[0] / fit.n),
        },
        waldtest=None
        if wald is None
        else {"test": round(wald, 2), "df": df, "pvalue": _core.pchisq(wald, df, lower_tail=False)},
        robscore=None
        if fit.rscore is None
        else {
            "test": fit.rscore,
            "df": df,
            "pvalue": _core.pchisq(fit.rscore, df, lower_tail=False),
        },
        used_robust=fit.robust,
        concordance={"C": fit.concordance["concordance"], "se(C)": fit.concordance["std"]},
        columns=columns,
        method=fit.method,
        cmap=fit.cmap if isinstance(fit, CoxphmsModel) else None,
        states=list(fit.states) if isinstance(fit, CoxphmsModel) else None,
    )


def _penal_row(
    name: str, coef: float, se: float, se2: float, chisq: float, df: float, p: float
) -> dict[str, Any]:
    return {
        "name": name,
        "coef": coef,
        "se(coef)": se,
        "se2": se2,
        "Chisq": chisq,
        "DF": df,
        "p": p,
    }


def _wald_row(name: str, coef: float, var: float, var2: float) -> dict[str, Any]:
    """A coefficient's row of summary.coxph.penal: ``Chisq = coef^2 / var`` on 1 df."""

    chisq = coef * coef / var if var > 0.0 else math.nan
    return _penal_row(
        name,
        coef,
        math.sqrt(var) if var >= 0 else math.nan,
        math.sqrt(var2) if var2 >= 0 else math.nan,
        chisq,
        1.0,
        _core.pchisq(chisq, 1.0, lower_tail=False),
    )


def _block(matrix: list[list[float]], index: Sequence[int]) -> list[list[float]]:
    return [[matrix[i][j] for j in index] for i in index]


def _quadratic_form(x: Sequence[float], matrix: list[list[float]]) -> float:
    return sum(a * row[j] * x[j] for a, row in zip(x, matrix, strict=True) for j in range(len(x)))


class _SplinePrintInfo(Protocol):
    @property
    def nterm(self) -> int: ...
    @property
    def degree(self) -> int: ...
    @property
    def boundary(self) -> tuple[float, float] | None: ...
    @property
    def intercept(self) -> bool: ...


def _pspline_print(
    label: str,
    term: _SplinePrintInfo,
    coef: list[float],
    var: list[list[float]],
    var2: list[list[float]],
    df: float,
    history: Any,
    digits: int = 7,
) -> tuple[list[dict[str, Any]], str]:
    """pspline()'s ``printfun``: the spline's linear trend (a weighted regression of
    the coefficients on the basis centres ``cbase``) and the test of the rest on
    ``df - 1`` degrees of freedom; theta is formatted to the ``digits`` of the caller's
    ``options(digits)``.  ``cbase`` has a centre for every basis column but the first,
    so as in R a pspline that keeps its intercept column fails coxph.wtest's length
    check."""

    nvar = len(coef) + (0 if term.intercept else 1)
    if term.boundary is None:
        raise ValueError("spline reporting requires basis boundaries")
    cbase = _pspline_cbase(term.nterm, term.degree, term.boundary, nvar)
    test1 = coxph_wtest(var, coef).test[0]
    xmat = [[1.0, centre] for centre in cbase]
    xsig = _as_rows(coxph_wtest(var, xmat).solve, "spline solution")
    xvx = [
        [sum(x[a] * v[b] for x, v in zip(xmat, xsig, strict=True)) for b in (0, 1)] for a in (0, 1)
    ]
    cmat = _as_rows(
        coxph_wtest(xvx, [list(row) for row in zip(*xsig, strict=True)]).solve, "spline weights"
    )[1]
    linear = sum(c * b for c, b in zip(cmat, coef, strict=True))
    lvar1 = _quadratic_form(cmat, var)
    test2 = linear * linear / lvar1 if lvar1 > 0.0 else math.nan
    nonlinear = test1 - test2
    rows = [
        _penal_row(
            f"{label}, linear",
            linear,
            math.sqrt(lvar1),
            math.sqrt(_quadratic_form(cmat, var2)),
            test2,
            1.0,
            _core.pchisq(test2, 1.0, lower_tail=False),
        ),
        _penal_row(
            f"{label}, nonlin",
            math.nan,
            math.nan,
            math.nan,
            nonlinear,
            df - 1.0,
            _core.pchisq(nonlinear, max(0.5, df - 1.0), lower_tail=False),
        ),
    ]
    return rows, f"Theta= {_r_format_number(history.theta, digits)}"


def _frailty_wald(coef: Sequence[float], variance: Sequence[float]) -> float:
    """Diagonal frailty test with R's NaN/Inf behavior at zero variance."""
    return sum(
        b * b / v if v else (math.nan if b == 0 else math.inf)
        for b, v in zip(coef, variance, strict=True)
    )


def _frailty_print(
    label: str, distribution: str | None, test: float, df: float, history: Any, digits: int = 7
) -> tuple[dict[str, Any], str]:
    """The frailty distributions' ``printfun``: the Wald test of the random effects on
    the term's df, and the variance of the random effect."""

    theta = history.history[-1][0] if history.history else history.theta
    text = f"Variance of random effect= {_r_format_number(theta, digits)}"
    if distribution == "gamma":
        text += f"   I-likelihood = {_r_format_number(round(history.c_loglik, 1), 10)}"
    p = _core.pchisq(test, max(df, 0.5), lower_tail=False)
    return _penal_row(label, math.nan, math.nan, math.nan, test, df, p), text


def summary_coxph_penal(
    fit: CoxphModel,
    conf_int: Any = 0.95,
    scale: Any = 1.0,
    terms: Any = False,
    *,
    _print_digits: int = 7,
) -> SummaryCoxphPenalResult:
    """R's ``summary.coxph.penal``.

    ``coefficients`` has one row per term with columns ``coef``, ``se(coef)``,
    ``se2`` (from the sandwich variance ``var2``), ``Chisq``, ``DF`` and ``p``: a
    pspline gives its linear and nonlinear parts, a frailty the Wald test of its
    random effects on the term's df (``print2`` holds their theta), and any other
    coefficient a Wald test on 1 df; ``terms`` makes a multi-column unpenalized
    term one row.  There is no score, Wald or R-squared test.
    """

    penalized = fit.penalized
    if penalized is None:
        raise TypeError("summary_coxph_penal requires a penalized Cox fit")
    term_tests = _normalize_bool_option(terms, "terms")
    beta = fit.coefficients
    factors = _scale_factors(scale, len(beta))
    if not beta and penalized.frail is None:
        raise ValueError("Penalized summary function can't be used for a null model")
    var, var2 = fit.var, penalized.var2
    histories = {history.term: history for history in penalized.history}
    rows: list[dict[str, Any]] = []
    print2: list[str] = []
    for i, (label, term) in enumerate(_model_terms(fit)):
        columns, df = penalized.assign2[i], penalized.df[i]
        penalty = term.kind if isinstance(term, _PenaltyDesignTerm) and term.penalized else None
        coef = [] if penalized.pterms[i] == 2 else [beta[col] for col in columns]
        if isinstance(term, _PenaltyDesignTerm) and term.report is not None:
            report = (
                term.report(penalized.frail, penalized.fvar, None, df, _print_digits)
                if penalized.pterms[i] == 2
                else term.report(
                    coef, _block(var, columns), _block(var2, columns), df, _print_digits
                )
            )
            names = report["names"]
            report_rows = report["coefficients"]
            rows.extend(
                _penal_row(label if name is None else f"{label}, {name}", *values)
                for name, values in zip(names, report_rows, strict=True)
            )
            print2.extend(report["history"] or [])
        elif penalty == "pspline" and isinstance(term, _PenaltyDesignTerm):
            spline_rows, text = _pspline_print(
                label,
                term,
                coef,
                _block(var, columns),
                _block(var2, columns),
                df,
                histories[i],
                _print_digits,
            )
            rows.extend(spline_rows)
            print2.append(text)
        elif penalty == "frailty" and isinstance(term, _PenaltyDesignTerm):
            if penalized.pterms[i] == 2:
                test = _frailty_wald(penalized.frail, penalized.fvar)
            else:
                test = coxph_wtest(_block(var, columns), coef).test[0]
            row, text = _frailty_print(
                label, term.penalty.distribution, test, df, histories[i], _print_digits
            )
            rows.append(row)
            print2.append(text)
        elif penalized.pterms[i] == 2:
            test = _frailty_wald(penalized.frail, penalized.fvar)
            rows.append(
                _penal_row(
                    label,
                    math.nan,
                    math.nan,
                    math.nan,
                    test,
                    df,
                    _core.pchisq(test, df, lower_tail=False),
                )
            )
        elif term_tests and len(columns) > 1:
            test = coxph_wtest(_block(var, columns), coef).test[0]
            p = _core.pchisq(test, 1.0, lower_tail=False)
            rows.append(_penal_row(label, math.nan, math.nan, math.nan, test, df, p))
        else:
            rows.extend(
                _wald_row(fit.coefficient_names[col], beta[col], var[col][col], var2[col][col])
                for col in columns
            )
    logtest = -2.0 * (fit.loglik[0] - fit.loglik[1])
    df_total = _coxph_df(fit)
    return SummaryCoxphPenalResult(
        n=fit.n,
        nevent=fit.nevent,
        na_action=fit.na_action,
        loglik=list(fit.loglik),
        iter=list(penalized.iter),
        df=list(penalized.df),
        coefficients=rows,
        conf_int=_conf_int_rows(
            fit.coefficient_names,
            [value * factor for value, factor in zip(beta, factors, strict=True)],
            [_r_sqrt(var[idx][idx]) * factors[idx] for idx in range(len(beta))],
            conf_int,
        )
        if conf_int and beta
        else None,
        print2=print2,
        logtest={
            "test": logtest,
            "df": df_total,
            "pvalue": _core.pchisq(logtest, df_total, lower_tail=False),
        },
        concordance={"C": fit.concordance["concordance"], "se(C)": fit.concordance["std"]},
        columns=["coef", "se(coef)", "se2", "Chisq", "DF", "p"],
        method=fit.method,
    )


def _wtest_b(b: Any) -> tuple[list[list[float | None]], bool]:
    raw = _coerce_array_like(b, "b")
    if raw and isinstance(raw[0], list | tuple):
        width = len(raw[0])
        rows: list[list[float | None]] = []
        for row in raw:
            if not isinstance(row, list | tuple) or len(row) != width:
                raise ValueError("b matrix rows must be rectangular")
            rows.append([None if _is_missing_value(value) else float(value) for value in row])
        return rows, True
    return [[None if _is_missing_value(value) else float(value)] for value in raw], False


def coxph_wtest(var: Any, b: Any, toler_chol: Any = 1e-9) -> CoxphWtestResult:
    """R's ``coxph.wtest``: the Wald statistic ``b' var^-1 b`` for each column of ``b``."""

    toler = _finite_float(toler_chol, "toler_chol")
    b_rows, b_is_matrix = _wtest_b(b)
    keep = [idx for idx, row in enumerate(b_rows) if all(value is not None for value in row)]
    raw_var = _coerce_array_like(var, "var")
    if raw_var and isinstance(raw_var[0], list | tuple):
        matrix = _as_matrix_rows(raw_var, "var", allow_empty_columns=False)
        var_length = len(matrix) * len(matrix[0])
    else:
        matrix = [[float(value)] for value in raw_var]
        var_length = len(raw_var)
    if len(keep) < len(b_rows):
        b_rows = [b_rows[idx] for idx in keep]
        matrix = [[matrix[row][col] for col in keep] for row in keep] if var_length > 1 else matrix
        var_length = len(matrix) * (len(matrix[0]) if matrix else 0)
    nvar = len(b_rows)
    ntest = len(b_rows[0]) if b_rows else 1
    b_values = [[value for value in row if value is not None] for row in b_rows]
    if var_length == 0:
        if nvar == 0:
            return CoxphWtestResult(test=[], df=0, solve=0.0)
        raise ValueError("Argument lengths do not match")
    if var_length == 1:
        if nvar != 1:
            raise ValueError("Argument lengths do not match")
        variance = matrix[0][0]
        if not math.isfinite(variance):
            raise ValueError("infinite argument in coxph.wtest")
        values = b_values[0]
        return CoxphWtestResult(
            test=[value * value / variance for value in values],
            df=1,
            solve=[value / variance for value in values],
        )
    if any(len(row) != len(matrix) for row in matrix):
        raise ValueError("First argument must be a square matrix")
    if len(matrix) != nvar:
        raise ValueError("Argument lengths do not match")
    if any(not math.isfinite(value) for row in b_values for value in row) or any(
        not math.isfinite(value) for row in matrix for value in row
    ):
        raise ValueError("infinite argument in coxph.wtest")
    tests = [[b_values[row][col] for row in range(nvar)] for col in range(ntest)]
    result = _core.coxph_wtest(matrix, tests, toler)
    solve_rows = [list(row) for row in result.solve]
    solve: list[float] | list[list[float]] = (
        solve_rows if b_is_matrix and ntest > 1 else [row[0] for row in solve_rows]
    )
    return CoxphWtestResult(test=list(result.test), df=int(result.df), solve=solve)


def _prediction_newdata(
    fit: CoxphModel,
    newdata: Any,
    *,
    need_strata: bool,
    need_response: bool,
    na_action: str,
    allow_missing_predictors: bool = False,
    extra_missing: Sequence[int] = (),
) -> _NewData:
    return _newdata_frame(
        fit.design,
        _strata_specs(fit.terms),
        fit.strata_levels,
        newdata,
        need_strata=need_strata,
        need_response=need_response,
        na_action=na_action,
        allow_missing_predictors=allow_missing_predictors,
        extra_missing=extra_missing,
        as_array=True,
    )


def _terms_selection(terms: Any | None, names: Sequence[str]) -> list[int]:
    """R's ``terms=`` argument of ``predict``: names or 1-based indices of ``assign``."""

    if terms is None:
        return list(range(len(names)))
    values, kind = _term_subscript(terms)
    if kind == "NULL":
        return []
    if kind in {"integer", "double"}:
        try:
            numeric = [math.nan if _is_missing_value(value) else float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid terms argument") from exc
        if any(
            not math.isnan(value)
            and (
                not math.isfinite(value)
                or not float(value).is_integer()
                or value < 1
                or value > len(names)
            )
            for value in numeric
        ):
            raise ValueError("Invalid terms argument")
        if any(math.isnan(value) for value in numeric):
            raise ValueError("missing value where TRUE/FALSE needed")
        return [int(value) - 1 for value in numeric]
    selected: list[int] = []
    for value in values:
        name = _term_subscript_name(value)
        if name is None or name not in names:
            raise ValueError("a name given in the terms argument not found in the model")
        position = (
            list(names).index(name) if kind != "factor" else (_categories(terms) or []).index(value)
        )
        if position >= len(names):
            raise ValueError("subscript out of bounds")
        selected.append(position)
    return selected


def _rowsum(values: list[Any], codes: Sequence[int], *, squares: bool = False) -> list[Any]:
    """Sum already encoded groups with the shared Rust kernel."""
    import numpy as np

    matrix = bool(values) and isinstance(values[0], list)
    array = np.asarray(values, dtype=float)
    if not matrix:
        array = array.reshape(-1, 1)
    result = _core.grouped_sum(array, codes, squares=squares)
    return result.tolist() if matrix else result[:, 0].tolist()


def _restore_prediction_groups(
    values: Any,
    codes: Sequence[int],
    fitted_codes: Sequence[int],
    gaps: Sequence[int],
    n_groups: int,
    width: int | None,
) -> Any:
    """Restore groups containing omitted rows after summing retained rows natively."""
    if not gaps:
        return values
    missing = {codes[row] for row in gaps}
    output: Any = (
        np.full((n_groups, *values.shape[1:]), _NA_REAL)
        if isinstance(values, np.ndarray)
        else [_NA_REAL if width is None else [_NA_REAL] * width for _ in range(n_groups)]
    )
    for code, value in zip(sorted(set(fitted_codes)), values, strict=True):
        if code not in missing:
            output[code] = value
    return output


def predict_coxph(
    fit: CoxphModel,
    newdata: Any | None = None,
    *,
    type: str = "lp",
    se_fit: Any = False,
    na_action: str | None = "na.pass",
    terms: Any | None = None,
    collapse: Any | None = None,
    reference: str | None = None,
    **kwargs: Any,
) -> Any:
    """R's ``predict.coxph``: ``lp``, ``risk``, ``expected``, ``terms`` or ``survival``.

    Returns the predictions (a list, or a :class:`TermsPrediction` of one row per
    observation for ``terms``), or a :class:`PredictResult` of predictions and standard
    errors when ``se_fit``.  Without
    ``newdata`` a ``na.exclude`` fit's predictions are NaN at the rows it removed
    (``napredict``); ``na_action`` applies to ``newdata``, whose incomplete rows are NaN
    (``na.pass``, ``na.exclude``), dropped (``na.omit``) or refused (``na.fail``).  A
    multi-state fit's predictions are :func:`survival.r._coxphms.predict_coxphms`'s.
    """

    from ._coxphms import CoxphmsModel, predict_coxphms

    se_fit = _pop_dotted_keyword(kwargs, "se.fit", "se_fit", se_fit, False)
    with_group_names = kwargs.pop("_with_group_names", False)
    with_row_names = kwargs.pop("_with_row_names", False)
    as_arrays = kwargs.pop("_as_arrays", False)
    na_action = _pop_dotted_keyword(kwargs, "na.action", "na_action", na_action, "na.pass")
    if kwargs:
        raise TypeError(f"predict got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
    newdata, supplied = _prepare_formula_inputs(newdata, collapse=collapse)
    collapse = supplied["collapse"]
    if isinstance(fit, CoxphmsModel):
        return predict_coxphms(
            fit,
            newdata,
            type=type,
            se_fit=se_fit,
            na_action=na_action,
            terms=terms,
            collapse=collapse,
            reference=reference,
        )
    if fit.tt:
        raise ValueError("function not defined for models with tt() terms")
    predict_type = _match_string_arg(
        type,
        "type",
        ("lp", "risk", "expected", "terms", "survival"),
        "type must be one of lp, risk, expected, terms, survival",
    )
    include_se = _normalize_bool_option(se_fit, "se_fit")
    selected = (
        _terms_selection(terms, _term_labels(fit))
        if terms is not None or predict_type == "terms"
        else []
    )
    if reference is None:
        reference_name = "sample" if predict_type == "terms" else "strata"
    else:
        reference_name = _match_string_arg(
            reference,
            "reference",
            ("strata", "sample", "zero"),
            "reference must be one of strata, sample, zero",
        )
    if predict_type in {"expected", "survival"}:
        reference_name = "sample"

    action = _normalize_na_action(na_action)
    sparse_only = (
        predict_type in {"lp", "risk", "terms"} and _sparse_term(fit) is not None and not fit.assign
    )
    new: _NewData | None = None
    group_names = None
    if newdata is not None:
        collapse_missing: list[int] = []
        if collapse is not None and collapse is not False:
            collapse_values = _materialize_labels(collapse, "collapse")
            n = (
                _data_row_count(newdata)
                if sparse_only
                else _formula_design_row_count(newdata, fit.design)
            )
            if len(collapse_values) != n:
                raise ValueError("Collapse vector is the wrong length")
            if action != "pass":
                collapse_missing = [
                    i for i, value in enumerate(collapse_values) if _is_missing_value(value)
                ]
        need_response = predict_type in {"expected", "survival"}
        need_strata = _has_strata(fit) and (
            include_se
            or predict_type in {"terms", "expected", "survival"}
            or reference_name == "strata"
            or (reference_name == "zero" and any(value != 0.0 for value in fit.means))
        )
        if sparse_only:
            new = _NewData(newdata, np.empty((_data_row_count(newdata), 0)), None, None, None)
        else:
            new = _prediction_newdata(
                fit,
                newdata,
                need_strata=need_strata,
                need_response=need_response,
                na_action=action,
                allow_missing_predictors=True,
                extra_missing=collapse_missing,
            )
        if (
            _has_strata(fit)
            and new.strata is None
            and (reference_name == "strata" or need_response or include_se)
        ):
            raise ValueError("New data must contain the strata variable(s) of the model")
        if need_response and new.y is None:
            raise ValueError("newdata must contain the response variables for type = 'expected'")
        if need_response and new.y is not None and new.y.type != fit.y.type:
            raise ValueError("New data has a different survival type than the model")

    pred: Any
    se: Any
    width = len(selected) if predict_type == "terms" and not sparse_only else None
    if new is None:
        gaps = _excluded_rows(fit.na_action)
        nrows = fit.n
    else:
        gaps = [] if action == "omit" else list(new.missing)
        nrows = new.n
        if new.missing and action == "omit" and collapse is not None and collapse is not False:
            missing = set(new.missing)
            kept = [row for row in range(new.n + len(missing)) if row not in missing]
            collapse = _subset_optional_sequence(collapse, kept, "collapse")
    codes = fitted_codes = None
    if collapse is not None and collapse is not False:
        codes, group_names = _rowsum_groups(
            collapse, nrows + len(gaps), "Collapse vector is the wrong length"
        )
        missing = set(gaps)
        fitted_codes = [code for row, code in enumerate(codes) if row not in missing]
    if new is not None and new.n == 0:
        pred = _empty_prediction(width, as_arrays)
        se = _empty_prediction(width, as_arrays) if include_se else None
    elif sparse_only:
        pred, se = _frailty_prediction(fit, new, include_se)
        if predict_type == "risk":
            pred = [_r_exp(value) for value in pred]
        if fitted_codes is not None:
            pred = _rowsum(pred, fitted_codes)
            se = None if se is None else _rowsum(se, fitted_codes, squares=True)
        if as_arrays:
            pred = np.asarray(pred, dtype=float)
            se = None if se is None else np.asarray(se, dtype=float)
    elif predict_type == "terms":
        pred, se = _predict_terms(
            fit, new, include_se, reference_name, selected, fitted_codes, as_arrays
        )
    else:
        result = fit.fit.predict(
            predict_type,
            newdata=None if new is None else new.x,
            new_strata=None if new is None else new.strata,
            new_offset=None if new is None else new.offset,
            new_time=None if new is None or new.y is None else new.y._time_array(),
            new_entry=None if new is None or new.y is None else new.y._start_array(),
            se_fit=include_se,
            reference=reference_name,
            collapse=fitted_codes,
        )
        pred, se = _prediction_values(result, as_arrays)

    if codes is not None and fitted_codes is not None and group_names is not None:
        pred = _restore_prediction_groups(pred, codes, fitted_codes, gaps, len(group_names), width)
        if se is not None:
            se = _restore_prediction_groups(se, codes, fitted_codes, gaps, len(group_names), width)
    else:
        pred = _pad_rows(pred, gaps, width)
        se = None if se is None else _pad_rows(se, gaps, width)
    terms_constant = (
        _terms_constant(fit)
        if predict_type == "terms"
        and group_names is None
        and (_sparse_term(fit) is None or (new is not None and not sparse_only))
        and not (gaps and (new is None or action == "exclude"))
        else None
    )
    if predict_type == "terms" and not as_arrays:
        pred = TermsPrediction(pred, terms_constant)
    output = PredictResult(pred, se) if include_se else pred
    if with_row_names and group_names is None:

        def row_result(fit_names: list[str] | None, se_names: list[str] | None) -> dict[str, Any]:
            metadata = _prediction_row_result(output, fit_names, se_names)
            metadata["terms_constant"] = terms_constant
            return metadata

        if new is not None and new.n == 0:
            return row_result(None, None)
        uses_x = (
            include_se
            or (_has_strata(fit) and reference_name == "strata")
            or (reference_name == "zero" and any(value != 0.0 for value in fit.means))
        )
        if sparse_only:
            fit_named = se_named = False
        elif predict_type in {"expected", "survival"}:
            fit_named = new is None
            se_named = fit_named and predict_type == "survival"
        else:
            fit_named = new is not None or predict_type == "terms" or uses_x
            se_named = fit_named
        se_named = include_se and se_named
        if not (fit_named or se_named):
            return row_result(None, None)
        if new is None:
            labels = _fitted_row_labels(fit._prediction_rows, fit.n, fit.na_action)
        else:
            count = new.n + len(new.missing)
            labels = _prediction_row_labels(
                _data_row_labels(newdata, count), count, new.missing, action != "omit"
            )
        return row_result(labels if fit_named else None, labels if se_named else None)
    return {"values": output, "group_names": group_names} if with_group_names else output


def _frailty_prediction(
    fit: CoxphModel, new: _NewData | None, se_fit: bool
) -> tuple[list[float], list[float] | None]:
    """predict.coxph.penal for a model of a sparse frailty alone: the linear predictor
    (for types lp, risk and terms), with the frailties' standard errors ``sqrt(fvar)``
    (not rescaled for the risk, as in R), and 0 for new data."""

    if new is not None:
        return [0.0] * new.n, [0.0] * new.n if se_fit else None
    penalized = fit.penalized
    if penalized is None:
        raise ValueError("frailty prediction requires a penalized fit")
    se = [_r_sqrt(penalized.fvar[group]) for group in penalized.frail_index]
    return fit.linear_predictors, se if se_fit else None


def _predict_terms(
    fit: CoxphModel,
    new: _NewData | None,
    se_fit: bool,
    reference: str,
    selected: list[int],
    collapse: list[int] | None = None,
    as_arrays: bool = False,
) -> tuple[Any, Any]:
    """The ``terms`` predictions of the ``selected`` model terms (positions among
    :func:`_model_terms`).  As in predict.coxph.penal, a sparse frailty's column holds
    the subjects' frailties (with standard errors ``sqrt(fvar)``), and 0 for new
    data."""

    active = _active_assign(fit)
    position = _sparse_term(fit)
    engine_terms = [
        idx if position is None or idx < position else idx - 1
        for idx in selected
        if idx != position
    ]
    result = fit.fit.predict_terms(
        newdata=None if new is None else new.x,
        new_strata=None if new is None else new.strata,
        new_offset=None if new is None else new.offset,
        se_fit=se_fit,
        reference=reference,
        assign=[active[idx] for idx in engine_terms],
        collapse=collapse,
    )
    rows, se_rows = _prediction_values(result, as_arrays)
    columns = [column for column, idx in enumerate(selected) if idx == position]
    if columns:
        penalized = fit.penalized
        if penalized is None:
            raise ValueError("sparse frailty terms require a penalized fit")
        if new is None:
            frail, fvar = penalized.frail, penalized.fvar
            values = [frail[group] for group in penalized.frail_index]
            errors = [_r_sqrt(fvar[group]) for group in penalized.frail_index] if se_fit else None
        else:
            values = [0.0] * new.n
            errors = [0.0] * new.n if se_fit else None
        if collapse is not None:
            values = _rowsum(values, collapse)
            errors = None if errors is None else _rowsum(errors, collapse, squares=True)
        if as_arrays:
            dense = [column for column in range(len(selected)) if column not in columns]

            def insert_frailty(matrix: np.ndarray, values: Any) -> np.ndarray:
                output = np.empty((len(matrix), len(selected)))
                output[:, dense] = matrix
                output[:, columns] = np.asarray(values)[:, None]
                return output

            return insert_frailty(rows, values), (
                None if se_rows is None else insert_frailty(se_rows, errors)
            )
        for i, row in enumerate(rows):
            for column in columns:
                row.insert(column, values[i])
                if se_rows is not None and errors is not None:
                    se_rows[i].insert(column, errors[i])
    return rows, se_rows


def _terms_constant(fit: CoxphModel) -> float:
    """``attr(predict(fit, type='terms'), 'constant')``: ``sum(coef * means)``."""

    return sum(
        coefficient * mean
        for coefficient, mean in zip(fit.coefficients, fit.means, strict=True)
        if not math.isnan(coefficient)
    )


_RESIDUAL_TYPES = (
    "martingale",
    "deviance",
    "score",
    "schoenfeld",
    "dfbeta",
    "dfbetas",
    "scaledsch",
    "partial",
)


def _collapse_groups(
    fit: CoxphModel, collapse: Any, n: int
) -> tuple[list[int], list[str | None]] | None:
    """The groups of R's ``rowsum(rr, collapse)``: ``TRUE`` means the fit's cluster
    (or id), and a vector must have the ``n`` rows of the residuals."""

    if collapse is None or collapse is False:
        return None
    if collapse is True:
        source_labels = fit.cluster if fit.cluster is not None else fit.id
        if source_labels is None:
            raise ValueError("no cluster or id is available for collapse=TRUE")
        levels = fit.cluster_levels if fit.cluster is not None else fit.id_levels
        return _rowsum_groups(source_labels, len(source_labels), levels=levels)
    return _rowsum_groups(collapse, n)


def _drop_single_column(rows: list[Any], nvar: int) -> Any:
    return [row[0] for row in rows] if nvar == 1 else rows


@dataclass(frozen=True)
class CoxSchoenfeldResiduals:
    """``residuals(fit, type = "schoenfeld" | "scaledsch")``: one row of ``values`` per
    death (a vector for a one-variable model, as in R), labelled as R labels the matrix:
    ``time`` holds the death times (its row names), ``colnames`` the coefficient names,
    and ``strata`` the deaths per stratum in level order (``attr(, "strata")``, R's
    ``table(strata[deaths])``), ``None`` for an unstratified fit."""

    values: Any = field(repr=False)
    time: list[float] = field(repr=False)
    strata: dict[str, int] | None
    colnames: list[str]


def _schoenfeld_result(fit: CoxphModel, residuals: Any) -> CoxSchoenfeldResiduals:
    strata: dict[str, int] | None = None
    if residuals.strata is not None and fit.strata_levels:
        strata = dict.fromkeys(fit.strata_levels, 0)
        for code in residuals.strata:
            strata[fit.strata_levels[code]] += 1
    return CoxSchoenfeldResiduals(
        values=_drop_single_column(residuals.residuals, fit.nvar),
        time=residuals.time,
        strata=strata,
        colnames=list(fit.coefficient_names),
    )


def residuals_coxph(
    fit: CoxphModel,
    *,
    type: str = "martingale",
    collapse: Any | None = None,
    weighted: Any | None = None,
    **kwargs: Any,
) -> Any:
    """R's ``residuals.coxph``.

    Score and dfbeta residuals are matrices (one row per observation) that drop to a
    vector for a one-variable model, as in R; Schoenfeld residuals come as a
    :class:`CoxSchoenfeldResiduals`, one row per death.  A ``na.exclude`` fit's
    residuals other than Schoenfeld's are NaN at the rows it removed (``naresid``),
    and a ``collapse`` vector then covers those rows too.  A multi-state fit's
    residuals are :func:`survival.r._coxphms.residuals_coxphms`'s, which also takes
    ``na_action``.
    """

    from ._coxphms import CoxphmsModel, residuals_coxphms

    with_group_names = kwargs.pop("_with_group_names", False)

    if isinstance(fit, CoxphmsModel):
        na_action = _pop_dotted_keyword(
            kwargs, "na.action", "na_action", kwargs.pop("na_action", None), None
        )
        if kwargs:
            raise TypeError(
                f"residuals got unexpected keyword argument(s): {', '.join(sorted(kwargs))}"
            )
        return residuals_coxphms(
            fit, type=type, collapse=collapse, weighted=weighted, na_action=na_action
        )
    if kwargs:
        raise TypeError(
            f"residuals got unexpected keyword argument(s): {', '.join(sorted(kwargs))}"
        )
    otype = _match_string_arg(
        type, "type", _RESIDUAL_TYPES, f"type must be one of {', '.join(_RESIDUAL_TYPES)}"
    )
    weighted_value = _normalize_optional_bool_option(weighted, "weighted")
    if weighted_value is None:
        weighted_value = otype in {"dfbeta", "dfbetas"}
    if (
        not fit.coefficient_names
        and fit.penalized is None
        and otype not in {"martingale", "deviance"}
    ):
        raise ValueError(f"'{otype}' residuals are not defined for a null model")
    if fit.method == "exact" and otype in {"score", "schoenfeld", "scaledsch", "dfbeta", "dfbetas"}:
        raise ValueError(f"{otype} residuals are not available for the exact method")
    excluded = _excluded_rows(fit.na_action)
    engine = fit.fit
    nvar = fit.nvar
    if otype in {"schoenfeld", "scaledsch"}:
        residuals = (
            engine.schoenfeld_residuals(weighted=weighted_value)
            if otype == "schoenfeld"
            else engine.scaled_schoenfeld_residuals(weighted=weighted_value)
        )
        result = _schoenfeld_result(fit, residuals)
        return {"values": result, "group_names": None} if with_group_names else result
    groups = _collapse_groups(fit, collapse, engine.n + len(excluded))
    codes, group_names = (None, None) if groups is None else groups
    padded_codes = codes if excluded and collapse is not True else None
    fit_codes = codes
    if padded_codes is not None:
        gaps = set(excluded)
        fit_codes = [code for row, code in enumerate(padded_codes) if row not in gaps]
    values: list[Any]
    if otype == "martingale":
        values = engine.martingale_residuals(weighted=weighted_value, collapse=fit_codes)
    elif otype == "deviance":
        values = engine.deviance_residuals(weighted=weighted_value, collapse=fit_codes)
    elif otype == "partial":
        values = engine.partial_residuals(
            assign=_active_assign(fit), weighted=weighted_value, collapse=fit_codes
        )
    else:
        method = {
            "score": engine.score_residuals,
            "dfbeta": engine.dfbeta,
            "dfbetas": engine.dfbetas,
        }[otype]
        values = method(weighted=weighted_value, collapse=fit_codes)
    if codes is None:
        values = _pad_rows(values, excluded)
    elif padded_codes is not None:
        values = _rowsum_excluded(values, padded_codes, excluded)
    output = (
        values
        if otype in {"martingale", "deviance", "partial"}
        else _drop_single_column(values, nvar)
    )
    if not with_group_names:
        return output
    # R names the rows as names(object$residuals) and the partial residuals' columns by
    # term, with attr(, "constant") unless naresid padded them.
    labelled: dict[str, Any] = {"values": output, "group_names": group_names}
    if group_names is None:
        labelled["row_names"] = _fitted_row_labels(fit._prediction_rows, fit.n, fit.na_action)
    if otype == "partial":
        labelled["column_names"] = list(fit.assign)
        if group_names is None and not excluded and _sparse_term(fit) is None:
            labelled["constant"] = _terms_constant(fit)
    return labelled


_SURVFIT_TYPES = (
    "kalbfleisch-prentice",
    "aalen",
    "efron",
    "kaplan-meier",
    "breslow",
    "fleming-harrington",
    "greenwood",
    "tsiatis",
    "exact",
)
_SURVFIT_TYPE_STYPE = (1, 2, 2, 1, 2, 2, 2, 2, 2)
_SURVFIT_TYPE_CTYPE = (1, 1, 2, 1, 1, 2, 1, 1, 1)


def _survfit_types(fit: CoxphModel, type_: Any, stype: Any, ctype: Any) -> tuple[int, int]:
    """``survfit.coxph``'s ``stype`` and ``ctype``: those of the old-style ``type`` when
    neither is given, else stype 2 and the ctype of the fit's ties (2 for Efron)."""

    if type_ is not None:
        if stype is not None or ctype is not None:
            _warn_outside_package("type argument ignored", RuntimeWarning)
        else:
            choices = ", ".join(f'"{name}"' for name in _SURVFIT_TYPES)
            matched = _match_string_arg(
                type_, "type", _SURVFIT_TYPES, f"'type' should be one of {choices}"
            )
            index = _SURVFIT_TYPES.index(matched)
            stype = _SURVFIT_TYPE_STYPE[index]
            if stype != 1:
                ctype = _SURVFIT_TYPE_CTYPE[index]
    if ctype is None:
        ctype_value = 2 if fit.method == "efron" else 1
    else:
        ctype_value = _integer_scalar(ctype, "ctype")
        if ctype_value not in (1, 2):
            raise ValueError("ctype must be 1 or 2")
    stype_value = 2 if stype is None else _integer_scalar(stype, "stype")
    if stype_value not in (1, 2):
        raise ValueError("stype must be 1 or 2")
    return stype_value, ctype_value


def _check_interaction_margins(fit: CoxphModel) -> None:
    """``survfit.coxph`` refuses a model with an interaction whose lower-order terms are
    not all in it (a 2 in ``attr(Terms, "factors")``); strata terms do not count."""

    terms = [
        frozenset(term.term.factors)
        if isinstance(term.term, _InteractionTerm)
        else frozenset([term.term])
        for term in fit.terms.model_terms
        if isinstance(term, _ModelCovariateTerm)
        and not any(
            factor.strata
            for factor in (
                term.term.factors if isinstance(term.term, _InteractionTerm) else [term.term]
            )
        )
    ]
    present = set(terms)
    if any(len(term) > 1 and any(term - {v} not in present for v in term) for term in terms):
        raise ValueError(
            "not able to create a curve for models that contain an interaction without "
            "the lower order effect"
        )


def _curve_matrix(arrays: list[dict[str, Any]], name: str) -> np.ndarray | None:
    """One matrix of the curves (``surv``, ``cumhaz`` or ``std_err``) as R stores it: the
    curves' rows end to end, ``ntime x ncurve``."""

    blocks = [values[name] for values in arrays]
    if not blocks or any(block is None for block in blocks):
        return None
    width = max(block.shape[1] for block in blocks)
    return np.vstack([block if len(block) else np.empty((0, width)) for block in blocks])


def _curve_field(matrix: np.ndarray) -> Any:
    """A curve matrix as ``CoxSurvfitResult`` stores it: a vector for one column,
    held as an array until it is read as lists. A curve without times is the empty
    list it reads as."""

    return _stored_curve(matrix[:, 0] if matrix.ndim == 2 and matrix.shape[1] == 1 else matrix)


def _confidence_limits(
    surv: np.ndarray, std_err: np.ndarray, conf_type: str, conf_int: float
) -> tuple[Any, Any]:
    """``survfit_confint`` on the whole ``surv`` matrix at once, as R calls it (it works
    elementwise), with the limits cut back into rows."""

    band = _core.survfit_confint(surv.ravel(), std_err.ravel(), True, conf_type, conf_int)
    limits = band.to_arrays()
    return (
        _curve_field(limits["lower"].reshape(surv.shape)),
        _curve_field(limits["upper"].reshape(surv.shape)),
    )


def _row_names(data: Any, rows: Sequence[int]) -> list[str]:
    """R's ``row.names`` of ``data`` at the 0-based ``rows``: a data frame's own index
    labels when they can be R row names (none missing, no two alike under
    ``as.character``), else the 1-based row numbers (R's automatic row names, which is
    also what ``rbind`` gives two data frames that have them)."""

    labels = _data_row_labels(data, 0 if isinstance(data, Mapping) else len(data))
    if labels is not None:
        return [labels[row] for row in rows]
    return [str(row + 1) for row in rows]


def _survfit_newdata(
    fit: CoxphModel, newdata: Any, *, individual: bool, id: Any | None, na_action: str
) -> tuple[_NewData, list[int], list[Any] | None]:
    """R's ``model.frame(Terms2, newdata, id = id, na.action = na.omit)`` (``na_action``):
    the newdata pieces at the rows without a missing value in a variable the curves read
    (the ``id`` included), those rows (0-based, for the curve names) and their ``id``."""

    newdata, supplied = _prepare_formula_inputs(newdata, id=id)
    id_values = supplied["id"]
    n = _formula_design_row_count(newdata, fit.design)
    rows = list(range(n))
    ids = None
    if id_values is not None:
        ids = _materialize_labels(_column_or_values(newdata, id_values, "id"), "id")
        if len(ids) != n:
            raise ValueError("id must have one value per newdata row")
        rows = [row for row in rows if not _is_missing_value(ids[row])]
        if len(rows) < n:
            newdata = _data_rows(newdata, _newdata_columns(newdata), rows, n)
    new = _prediction_newdata(
        fit, newdata, need_strata=_has_strata(fit), need_response=individual, na_action=na_action
    )
    if new.missing:
        dropped = set(new.missing)
        rows = [row for position, row in enumerate(rows) if position not in dropped]
    if not rows:
        raise ValueError("all rows of newdata have missing values")
    return new, rows, None if ids is None else [ids[row] for row in rows]


def _survfit_curves(
    fit: CoxphModel,
    newdata: Any | None,
    *,
    individual: bool,
    id: Any | None,
    stype: int,
    ctype: int,
    se_fit: bool,
    censor: bool,
    start_time: float | None = None,
    na_action: str = "na.omit",
) -> tuple[list[Any], list[str], list[str] | None]:
    """The engine curves for ``survfit.coxph``, the name of each block (R's
    ``names(fit$strata)``: the strata levels, the id values or the newdata row names) and
    the name of each column when every block holds a curve per newdata row (the row names,
    R's ``colnames(fit$surv)``).  ``na_action = "na.fail"`` refuses the newdata rows
    ``na.omit`` would leave out."""

    newdata, supplied = _prepare_formula_inputs(newdata, id=id)
    _check_interaction_margins(fit)
    if newdata is None and any(
        isinstance(term, _InteractionDesignTerm)
        and any(factor.term.strata for factor in term.factors)
        for term in fit.design.covariates
    ):
        raise ValueError("Models with strata by covariate interaction terms require newdata")
    engine = fit.penalized if fit.penalized is not None else fit.fit
    options: dict[str, Any] = {
        "stype": stype,
        "ctype": ctype,
        "se_fit": se_fit,
        "censor": censor,
        "start_time": start_time,
    }
    if newdata is None:
        if any(":" in name for name in fit.assign):
            _warn_outside_package(
                "the model contains interactions; the default curve based on columm means "
                "of the X matrix is almost certainly not useful. Consider adding a newdata "
                "argument.",
                RuntimeWarning,
            )
        curves = engine.survfit(**options)
        names = [fit.strata_levels[c.stratum] for c in curves] if _has_strata(fit) else []
        return curves, names, None
    new, rows, ids = _survfit_newdata(
        fit, newdata, individual=individual, id=supplied["id"], na_action=na_action
    )
    if individual:
        if new.y is None:
            raise ValueError("newdata must contain the response variables when id is given")
        if new.y.type != fit.y.type:
            raise ValueError("Survival type of newdata does not match the fitted model")
        start_arr = new.y._start_array()
        if start_arr is None:
            raise ValueError("Individual=TRUE is only valid for counting process data")
        if ids is None:
            codes, labels = [0] * new.n, []
        else:
            levels = _label_levels(ids, "id")
            index = {label: code for code, label in enumerate(levels)}
            codes = [index[label] for label in ids]
            labels = _make_unique([_as_character(label) for label in levels])
        curves = engine.survfit_individual(
            new.x,
            start_arr,
            new.y._time_array(),
            codes,
            new_strata=new.strata,
            new_offset=new.offset,
            **options,
        )
        return curves, labels if len(curves) > 1 else [], None
    curves = engine.survfit(newdata=new.x, new_strata=new.strata, new_offset=new.offset, **options)
    if new.strata is not None:
        return curves, _row_names(newdata, rows), None
    names = [fit.strata_levels[c.stratum] for c in curves] if _has_strata(fit) else []
    return curves, names, _row_names(newdata, rows)


def survfit_coxph(
    fit: CoxphModel,
    newdata: Any | None = None,
    *,
    se_fit: Any | None = None,
    conf_int: Any = 0.95,
    individual: Any | None = None,
    stype: Any | None = None,
    ctype: Any | None = None,
    conf_type: str = "log",
    censor: Any = True,
    start_time: Any | None = None,
    id: Any | None = None,
    type: str | None = None,
    **kwargs: Any,
) -> CoxSurvfitResult | CoxSurvfitMultiStateResult:
    """R's ``survfit.coxph``: predicted survival curves from a Cox model.

    Without ``newdata`` the curve is for the average covariate (``fit$means``); with
    ``newdata`` there is one curve per row (per row in its own stratum when the
    strata variables are present, otherwise every stratum for every row), and rows
    with a missing value are left out (R's ``na.omit``).  ``id`` (with
    counting-process ``newdata``) gives one time-dependent curve per subject.
    ``stype``/``ctype`` default to 2 and the tie method; the old-style ``type``
    (``"kalbfleisch-prentice"``, ``"aalen"``, ``"efron"``, ...) sets them when neither is
    given.  ``start_time`` builds the curves from the rows still at risk at that time.
    ``se_fit`` defaults to true.  A multi-state fit goes to
    :func:`survival.r._coxphms.survfit_coxphms`, with the further keywords of that method.
    """

    from ._coxphms import CoxphmsModel, survfit_coxphms

    if isinstance(fit, CoxphmsModel):
        if se_fit is not None:
            kwargs["se_fit"] = se_fit
        return survfit_coxphms(
            fit,
            newdata,
            conf_int=conf_int,
            individual=False if individual is None else individual,
            stype=stype,
            ctype=ctype,
            conf_type=conf_type,
            censor=censor,
            start_time=start_time,
            id=id,
            type=type,
            **kwargs,
        )
    conf_int = _pop_dotted_keyword(kwargs, "conf.int", "conf_int", conf_int, 0.95)
    conf_type = _pop_dotted_keyword(kwargs, "conf.type", "conf_type", conf_type, "log")
    se_fit = _pop_dotted_keyword(kwargs, "se.fit", "se_fit", se_fit, None)
    se_fit = True if se_fit is None else se_fit
    start_time = _pop_dotted_keyword(kwargs, "start.time", "start_time", start_time, None)
    if kwargs:
        raise TypeError(f"survfit got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
    if isinstance(fit, ClogitModel):
        raise ValueError("predicted survival curves are not defined for a clogit model")
    if fit.tt:
        raise ValueError("The survfit function can not process coxph models with a tt term")
    stype_value, ctype_value = _survfit_types(fit, type, stype, ctype)
    include_se = _normalize_bool_option(se_fit, "se_fit")
    conf_type_name = "none"
    if include_se:
        conf_type_name = _match_string_arg(
            conf_type,
            "conf_type",
            ("log", "log-log", "plain", "none", "logit", "arcsin"),
            "conf.type must be one of log, log-log, plain, none, logit, arcsin",
        )
    level = _normalize_conf_level(conf_int, "conf_int")
    censor_value = _normalize_bool_option(censor, "censor")
    individual_value = id is not None
    if individual is not None:
        _warn_outside_package("the `id' option supersedes `individual'", RuntimeWarning)
        individual_value = _normalize_bool_option(individual, "individual") or individual_value
    if individual_value and newdata is None:
        raise ValueError("the id option only makes sense with new data")
    start = _start_time_value(start_time)

    curves, strata_names, column_names = _survfit_curves(
        fit,
        newdata,
        individual=individual_value,
        id=id,
        stype=stype_value,
        ctype=ctype_value,
        se_fit=include_se,
        censor=censor_value,
        start_time=start,
    )
    arrays = [curve.to_arrays() for curve in curves]
    surv_matrix = _curve_matrix(arrays, "surv")
    std_err_matrix = _curve_matrix(arrays, "std_err") if include_se else None
    cumhaz_matrix = _curve_matrix(arrays, "cumhaz")
    # The curves stay arrays until they are read as lists (see ``_CurveField``).
    surv = [] if surv_matrix is None else _curve_field(surv_matrix)
    std_err = None if std_err_matrix is None else _curve_field(std_err_matrix)
    cumhaz = [] if cumhaz_matrix is None else _curve_field(cumhaz_matrix)
    # A curve field accepts its ``_CurveArray`` where the list is declared.
    lower: Any = None
    upper: Any = None
    if surv_matrix is not None and std_err_matrix is not None and conf_type_name != "none":
        lower, upper = _confidence_limits(surv_matrix, std_err_matrix, conf_type_name, level)
    return CoxSurvfitResult(
        n=[curve.n for curve in curves],
        time=[t for curve in curves for t in curve.time],
        n_risk=[v for curve in curves for v in curve.n_risk],
        n_event=[v for curve in curves for v in curve.n_event],
        n_censor=[v for curve in curves for v in curve.n_censor],
        surv=surv,
        cumhaz=cumhaz,
        type=fit.y.type,
        strata={name: len(curve.time) for name, curve in zip(strata_names, curves, strict=True)}
        if strata_names
        else None,
        std_err=std_err,
        std_chaz=std_err if stype_value == 2 else None,
        lower=lower,
        upper=upper,
        logse=True,
        conf_type=conf_type_name,
        conf_int=level if conf_type_name != "none" else None,
        start_time=start,
        newdata=newdata,
        colnames=column_names
        if surv_matrix is not None
        and surv_matrix.ndim == 2
        and surv_matrix.shape[0] > 0
        and surv_matrix.shape[1] > 1
        else None,
    )


def basehaz(fit: Any, newdata: Any | None = None, centered: Any = True) -> BasehazResult:
    """R's ``basehaz``: the cumulative hazard of ``survfit(fit)`` as a data frame."""

    from ._coxphms import CoxphmsModel

    if not isinstance(fit, CoxphModel):
        raise TypeError("must be a coxph object")
    if isinstance(fit, ClogitModel):
        raise ValueError("predicted survival curves are not defined for a clogit model")
    if isinstance(fit, CoxphmsModel):
        raise ValueError("the basehaz function is not implemented for multi-state models")
    sfit = survfit_coxph(fit, newdata, se_fit=False)
    hazard: Any = sfit.cumhaz
    if newdata is None and not _normalize_bool_option(centered, "centered"):
        offset = _r_exp(-_terms_constant(fit))
        hazard = [value * offset for value in hazard]
    strata = None
    if sfit.strata is not None:
        strata = [name for name, count in sfit.strata.items() for _ in range(count)]
    return BasehazResult(hazard=hazard, time=list(sfit.time), strata=strata)


def cox_zph(
    fit: Any,
    transform: Any = "km",
    terms: Any = True,
    singledf: Any = False,
    global_test: Any = True,
    **kwargs: Any,
) -> CoxZphResult:
    """R's ``cox.zph``: test the proportional hazards assumption of a Cox model.

    ``transform`` is ``"km"``, ``"rank"``, ``"identity"``, ``"log"`` or a function
    of the (stop) times, which receives them as a list; the result is labelled
    by the function's name, or ``"user"`` for an anonymous one.  For a penalized
    fit the penalty enters the information matrix and the degrees of freedom are
    ``fit$df``, as in R.

    A multi-state fit is tested on its stacked data (coxph.getdata stacks it), with
    one term per model term and transition; its ``strata`` are the stacked strata
    ``"1"``, ``"2"``, ...  Unlike R, this works for models with ``strata()`` terms or
    ``ph()`` coefficients.
    """

    global_test = _pop_dotted_keyword(kwargs, "global", "global_test", global_test, True)
    if kwargs:
        raise TypeError(f"cox_zph got unexpected keyword argument(s): {', '.join(sorted(kwargs))}")
    from ._coxphms import CoxphmsModel, _stacked_strata_labels, _zph_assign

    if not isinstance(fit, CoxphModel):
        raise TypeError("argument must be the result of a coxph fit")
    multistate = isinstance(fit, CoxphmsModel)
    if not fit.coefficient_names:
        raise ValueError("there are no score residuals for a Null model")
    if fit.tt:
        raise ValueError("function not defined for models with tt() terms")
    transform_arg: str | list[float]
    if isinstance(transform, str):
        transform_name = _match_string_arg(
            transform, "transform", ("km", "rank", "identity", "log"), "Unrecognized transform"
        )
        transform_arg = transform_name
    elif callable(transform):
        name = getattr(transform, "__name__", "")
        # A lambda or a callable without a name is "user"; other names are kept.
        transform_name = name if isinstance(name, str) and name and name[0] != "<" else "user"
        times = fit.fit.time if multistate else fit.y.time
        transform_arg = [float(value) for value in transform(list(times))]
    else:
        raise TypeError("transform must be one of km, rank, identity, log, or a function")
    use_terms = _normalize_bool_option(terms, "terms")
    groups: list[tuple[str, Sequence[int]]]
    if not use_terms:
        groups = [(name, [col]) for col, name in enumerate(fit.coefficient_names)]
    elif isinstance(fit, CoxphmsModel):
        groups = list(_zph_assign(fit))
    else:
        groups = list(fit.assign.items())
    aliased = _aliased(fit)
    groups = [(name, [col for col in cols if not aliased[col]]) for name, cols in groups]
    names = [name for name, cols in groups if cols]
    assign = [list(cols) for _name, cols in groups if cols]
    result = _core.cox_zph(
        fit.penalized if fit.penalized is not None else fit.fit,
        transform=transform_arg,
        terms=use_terms,
        singledf=_normalize_bool_option(singledf, "singledf"),
        global_test=_normalize_bool_option(global_test, "global"),
        assign=assign,
    )
    table: list[dict[str, float | str]] = [
        {"name": name, "chisq": float(row.chisq), "df": float(row.df), "p": float(row.p)}
        for name, row in zip(names, result.table, strict=True)
    ]
    if result.global_test is not None:
        table.append(
            {
                "name": "GLOBAL",
                "chisq": float(result.global_test.chisq),
                "df": float(result.global_test.df),
                "p": float(result.global_test.p),
            }
        )
    strata = None
    if result.strata is not None and multistate:
        strata = _stacked_strata_labels(result.strata)
    elif result.strata is not None and fit.strata_levels:
        strata = [fit.strata_levels[int(code)] for code in result.strata]
    # Each engine getter returns new lists, so they pass straight through.
    return CoxZphResult(
        table=table,
        x=result.x,
        time=result.time,
        y=result.y,
        var=result.var,
        transform=transform_name,
        names=list(names),
        strata=strata,
    )


def _detail_response(
    start: Sequence[float] | None, time: Sequence[float], status: Sequence[Any]
) -> np.ndarray:
    """``coxph.detail``'s ``y``: always in (start, stop, status) form, one row per
    observation."""

    stop = np.asarray(time, dtype=float)
    if start is None:
        mintime = float(stop.min()) if stop.size else 0.0
        begin = np.full(stop.size, 2 * mintime - 1 if mintime < 0 else -1.0)
    else:
        begin = np.asarray(start, dtype=float)
    return np.column_stack([begin, stop, np.asarray(status, dtype=float)])


def coxph_detail(
    fit: Any = _MISSING, riskmat: Any = False, rorder: str = "data", **kwargs: Any
) -> CoxphDetailResult:
    """R's ``coxph.detail``: the per-event-time pieces of the Cox partial likelihood.

    A multi-state fit is described on its stacked data (coxph.getdata stacks it): ``x``
    and ``y`` have one row per stacked row, and ``strata`` counts the times of each
    stacked stratum ``"1"``, ``"2"``, ...  Unlike R, this works for models with
    ``strata()`` terms.
    """

    fit = _first_argument(fit, kwargs, "fit", "object", "coxph_detail")
    if kwargs:
        raise TypeError(
            f"coxph_detail got unexpected keyword argument(s): {', '.join(sorted(kwargs))}"
        )

    from ._coxphms import CoxphmsModel, _stacked_strata_labels

    if not isinstance(fit, CoxphModel):
        raise TypeError("coxph_detail requires a fitted coxph model")
    multistate = isinstance(fit, CoxphmsModel)
    if fit.method not in {"breslow", "efron"}:
        raise ValueError(f"Detailed output is not available for the {fit.method} method")
    order_name = _match_string_arg(
        rorder, "rorder", ("data", "time"), "rorder must be 'data' or 'time'"
    )
    include_riskmat = _normalize_bool_option(riskmat, "riskmat")
    detail = _core.coxph_detail(fit.fit, riskmat=include_riskmat)
    engine = fit.fit
    response = (
        _detail_response(engine.entry, engine.time, engine.status)
        if multistate
        else _detail_response(fit.y.start, fit.y.time, fit.y.event)
    )
    # Every engine getter returns new lists, so its values pass straight through.
    x = engine.x
    weights = engine.weights
    weighted = bool(np.any(np.asarray(weights) != 1.0))
    order: list[int] = []
    if order_name == "time" or weighted:
        # (stratum, time, -status) with ties in row order: lexsort is stable.
        keys = [-response[:, 2], response[:, 1]]
        if engine.strata is not None:
            keys.append(np.asarray(engine.strata))
        sort_index = np.lexsort(keys)
        order = sort_index.tolist()
        if order_name == "time":
            response = response[sort_index]
    strata_codes = detail.strata
    strata_table: dict[str, int] | None = None
    if strata_codes is not None and (multistate or fit.strata_levels):
        labels = (
            _stacked_strata_labels(strata_codes)
            if multistate
            else [fit.strata_levels[int(code)] for code in strata_codes]
        )
        strata_table = {}
        for label in labels:
            strata_table[label] = strata_table.get(label, 0) + 1
    risk_rows = detail.riskmat
    if order_name == "time":
        x = [x[idx] for idx in order]
        if risk_rows is not None:
            risk_rows = [risk_rows[idx] for idx in order]
    return CoxphDetailResult(
        time=detail.time,
        nevent=detail.nevent,
        nrisk=detail.nrisk,
        hazard=detail.hazard,
        varhaz=detail.varhaz,
        wtrisk=detail.wtrisk,
        means=detail.means,
        score=detail.score,
        imat=detail.imat,
        x=x,
        y=response.tolist(),
        strata=strata_table,
        riskmat=risk_rows,
        sortorder=order if order_name == "time" and include_riskmat else None,
        weights=[weights[idx] for idx in order] if weighted else None,
        nevent_wt=detail.nevent_wt if weighted else None,
        nrisk_wt=detail.wtrisk if weighted else None,
    )


def _cox_anova_result(native: Any, row_names: list[str], heading: list[str]) -> AnovaResult:
    rows = list(native.rows)
    columns: dict[str, list[Any]] = {
        "loglik": [float(row.loglik) for row in rows],
        "Chisq": [math.nan if row.chisq is None else float(row.chisq) for row in rows],
        "Df": [math.nan if row.df is None else float(row.df) for row in rows],
    }
    if native.test is not None:
        columns["Pr(>|Chi|)"] = [
            math.nan if row.p_value is None else float(row.p_value) for row in rows
        ]
    return AnovaResult(columns, row_names, heading)


def _cox_response(fit: CoxphModel) -> str:
    return fit.formula.split("~", 1)[0].strip()


def _model_matrix_by_term(fit: CoxphModel) -> list[tuple[list[str], list[list[float]]]]:
    """``model.matrix(fit)`` split by term: each term's column names and columns.  A
    penalized term enters with its basis columns, a sparse frailty with its group
    codes (``as.numeric(factor(x))``), which is how R's model matrix holds them."""

    x = fit.x
    blocks = [
        ([fit.coefficient_names[col] for col in cols], [[row[col] for row in x] for col in cols])
        for cols in fit.assign.values()
    ]
    position = _sparse_term(fit)
    if position is not None:
        if fit.penalized is None:
            raise ValueError("sparse frailty terms require a penalized fit")
        codes = (
            list(fit._sparse_values)
            if fit._sparse_values is not None
            else [float(group + 1) for group in fit.penalized.frail_index]
        )
        blocks.insert(position, ([_term_labels(fit)[position]], [codes]))
    return blocks


def _nested_frame(fit: CoxphModel, names: list[str], columns: list[list[float]]) -> _ModelFrame:
    """The reduced model anova.coxph refits, ``Y ~ X[, assign <= k] + strata + offset``:
    plain numeric columns, so every term is refitted unpenalized."""

    return _ModelFrame(
        formula=fit.formula,
        data=None,
        y=fit.y,
        x=[list(row) for row in zip(*columns, strict=True)],
        design=replace(fit.design, covariates=(), term_assignments=()),
        terms=fit.terms,
        names=names,
        assign={name: (idx,) for idx, name in enumerate(names)},
        strata=fit.fit.strata,
        strata_levels=fit.strata_levels,
        offset=fit.offset,
        weights=None,
        cluster=None,
        id=None,
        istate=None,
    )


def _anova_single(fit: CoxphModel, test: Any) -> AnovaResult:
    """anova.coxph for one model.  As in R, where anova.coxph.penal is not registered,
    the leading terms of a penalized model are refitted unpenalized and the full model
    counts ``sum(fit$df)``, so a step's Df can be fractional or negative."""

    if fit.rscore is not None:
        raise ValueError("Can't do anova tables with robust variances")
    blocks = _model_matrix_by_term(fit)
    logliks = [fit.loglik[0]]
    dfs = [0.0]
    for k in range(1, len(blocks)):
        nested = _coxph_fit_frame(
            _nested_frame(
                fit,
                [name for names, _ in blocks[:k] for name in names],
                [column for _, columns in blocks[:k] for column in columns],
            ),
            method=fit.method,
            init=None,
            iter_max=20,
            eps=None,
            toler_chol=None,
            timefix=False,
            robust=False,
            singular_ok=True,
            nocenter=[-1.0, 0.0, 1.0],
            tt=None,
            keep_model=False,
        )
        logliks.append(nested.loglik[1])
        dfs.append(_coxph_df(nested))
    if blocks:
        logliks.append(fit.loglik[1])
        dfs.append(_coxph_df(fit))
    names = ["NULL", *_term_labels(fit)]
    native = _core.anova_coxph(
        logliks, dfs, names, sequential=True, test="Chisq" if test == "Chisq" else None
    )
    heading = [
        "Analysis of Deviance Table",
        f" Cox model: response is {_cox_response(fit)}",
        "Terms added sequentially (first to last)",
    ]
    return _cox_anova_result(native, names[: len(logliks)], heading)


def _anova_list(fits: Sequence[CoxphModel], test: Any) -> AnovaResult:
    if any(fit.rscore is not None for fit in fits):
        raise ValueError("Can't do anova tables with robust variances")
    if any(fit.method != fits[0].method for fit in fits):
        raise ValueError("all models must have the same ties option")
    if any(len(fit.residuals) != len(fits[0].residuals) for fit in fits):
        raise ValueError("models were not all fit to the same size of dataset")
    if any(fit.terms.strata != fits[0].terms.strata for fit in fits):
        raise ValueError("models do not have the same strata")
    responses = [fit.formula.split("~", 1)[0].strip() for fit in fits]
    keep = [idx for idx, response in enumerate(responses) if response == responses[0]]
    if len(keep) < len(fits):
        _warn_outside_package(
            "Models with a different response were removed because response differs from model 1",
            RuntimeWarning,
        )
        fits = [fits[idx] for idx in keep]
    if len(fits) == 1:
        return _anova_single(fits[0], test)
    logliks = [fit.loglik[-1] for fit in fits]
    dfs = [_coxph_df(fit) for fit in fits]
    with_test = test is not None and test is not False
    native = _core.anova_coxph(
        logliks, dfs, None, sequential=False, test="Chisq" if with_test else None
    )
    numbers = [str(i) for i in range(1, len(fits) + 1)]
    width = max(len(number) for number in numbers)
    heading = [
        "Analysis of Deviance Table",
        f" Cox model: response is  {_cox_response(fits[0])}",
        *(
            f" Model {number.rjust(width)}: ~ {fit.formula.split('~', 1)[1].strip()}"
            for number, fit in zip(numbers, fits, strict=True)
        ),
    ]
    return _cox_anova_result(native, numbers, heading)


def anova(*fits: Any, test: Any = "Chisq") -> AnovaResult:
    """R's ``anova.coxph``: sequential terms of one model, or a list of nested
    models (survreg fits go to ``anova_survreg``).

    As in R, one model gets p-values for ``test="Chisq"`` only and a list of models for
    any ``test`` but None."""

    if len(fits) == 1 and isinstance(fits[0], list | tuple):
        fits = tuple(fits[0])
    if not fits:
        raise TypeError("anova requires at least one fitted model")
    from ._coxphms import CoxphmsModel

    if any(isinstance(fit, CoxphmsModel) for fit in fits):
        raise NotImplementedError("anova not yet available for multistate")
    if not isinstance(fits[0], CoxphModel):
        from ._survreg import SurvregModel, anova_survreg

        if not isinstance(fits[0], SurvregModel):
            raise TypeError("anova requires fitted coxph or survreg models")
        return anova_survreg(*fits, test=test)
    if any(not isinstance(fit, CoxphModel) for fit in fits):
        raise TypeError("All arguments must be Cox models")
    if len(fits) == 1:
        return _anova_single(fits[0], test)
    return _anova_list(list(fits), test)
