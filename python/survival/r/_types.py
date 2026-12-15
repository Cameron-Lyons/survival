"""Result containers and formula/design dataclasses shared by the R-style API."""

from __future__ import annotations

import copy
import math
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import MISSING, Field, dataclass, field
from dataclasses import fields as dataclasses_fields
from operator import index
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast

from .. import _survival as _core

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ._surv import Surv, Surv2


FineGrayOutput = _core.FineGrayOutput
RateTable = _core.RateTable
TcutResult = _core.TcutResult


class _MissingArgument:
    __slots__ = ()

    def __repr__(self) -> str:
        return "..."


_MISSING = _MissingArgument()


@dataclass(frozen=True)
class _CovariateTerm:
    """One factor of a formula term.

    ``call`` keeps a categorising or penalty expression; ``column`` is its
    first data column (or the first column of its ``arithmetic`` argument).
    ``strata`` describes a grouping expression used alone or in an interaction;
    its call label, arguments and underlying data columns stay distinct.
    ``special`` wraps an offset or cluster variable during formula expansion.
    """

    column: str
    categorical: bool = False
    categorical_wrapper: str | None = None
    transform: str | None = None
    arithmetic: str | None = None
    call: str | None = None
    strata: _StrataSpec | None = None
    special: str | None = None


@dataclass(frozen=True)
class _StrataSpec:
    """A parsed strata call, including named expressions and literal options."""

    call: str
    arguments: tuple[tuple[str, _CovariateTerm], ...]
    columns: tuple[str, ...]
    shortlabel: bool | None = None
    na_group: bool = False
    sep: str = ", "


@dataclass(frozen=True)
class _InteractionTerm:
    factors: tuple[_CovariateTerm, ...] = field(compare=False)
    _identity: frozenset[_CovariateTerm] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_identity", frozenset(self.factors))


_CovariateSpec = _CovariateTerm | _InteractionTerm


@dataclass(frozen=True)
class _ModelCovariateTerm:
    term: _CovariateSpec


@dataclass(frozen=True)
class _ModelStrataTerm:
    spec: _StrataSpec


@dataclass(frozen=True)
class _ModelOffsetTerm:
    term: _CovariateTerm


@dataclass(frozen=True)
class _ModelClusterTerm:
    term: _CovariateTerm


_FormulaModelTerm = _ModelCovariateTerm | _ModelStrataTerm | _ModelOffsetTerm | _ModelClusterTerm


@dataclass(frozen=True)
class _FormulaTerms:
    """Fitted terms plus all model-frame variables, including removed terms."""

    covariates: list[_CovariateSpec]
    strata: list[str]
    offsets: list[_CovariateTerm]
    clusters: list[str]
    model_terms: list[_FormulaModelTerm] = field(default_factory=list)
    intercept: bool = True
    variables: tuple[_CovariateTerm, ...] = ()


@dataclass(frozen=True)
class _CachedFormulaTerms:
    covariates: tuple[_CovariateSpec, ...]
    strata: tuple[str, ...]
    offsets: tuple[_CovariateTerm, ...]
    clusters: tuple[str, ...]
    model_terms: tuple[_FormulaModelTerm, ...] = ()
    intercept: bool = True
    variables: tuple[_CovariateTerm, ...] = ()


@dataclass(frozen=True)
class _NumericDesignTerm:
    term: _CovariateTerm


@dataclass(frozen=True)
class _MatrixDesignTerm:
    """An evaluated numeric matrix variable, with one name per design column."""

    term: _CovariateTerm
    names: tuple[str, ...]


@dataclass(frozen=True)
class _CategoricalDesignTerm:
    term: _CovariateTerm
    levels: tuple[Any, ...]
    full: bool = False
    contrasts: tuple[tuple[float, ...], ...] = ()
    contrast_names: tuple[str, ...] = ()
    contrast_label: str | None = None
    contrast_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class CoxPenaltyBasis:
    """A time-transform's numeric basis and native Cox penalty.

    ``basis`` accepts the same numeric vector/matrix inputs as ``coxph``'s
    callbacks. ``column_names``, when supplied, names the fitted columns in
    full. A sparse penalty takes one column of numeric group labels.
    """

    basis: Any
    penalty: _core.CoxPenalty
    column_names: Sequence[str] | None = None


@dataclass(frozen=True)
class _PenaltyDesignTerm:
    """A fitted penalty basis, including the state needed to transform new data.

    ``nterm``, ``degree``, ``boundary``, ``intercept`` and ``combine`` (the group of every
    basis column when pspline's ``combine`` sums them) describe a pspline basis, whose
    ``penalty`` is ``None`` for ``pspline(penalty=FALSE)``; ``levels`` are a frailty's groups.
    """

    term: _CovariateTerm
    columns: tuple[str, ...]
    names: tuple[str, ...]
    penalty: Any
    degree: int = 3
    boundary: tuple[float, float] | None = None
    levels: tuple[Any, ...] = ()
    intercept: bool = False
    nterm: int = 0
    combine: tuple[int, ...] | None = None
    report: Callable[..., Any] | None = None
    controller_history: Callable[[], Any] | None = None
    matrix_names: tuple[str, ...] = ()
    contrast_metadata: dict[str, Any] | None = None
    basis: str | None = None
    knots: tuple[float, ...] = ()
    coefs: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    raw: bool = False

    @property
    def penalized(self) -> bool:
        """False for ``pspline(penalty=FALSE)``, whose basis is an ordinary matrix term."""
        return self.penalty is not None

    @property
    def kind(self) -> str:
        """The penalty function: ``"ridge"``, ``"pspline"`` or ``"frailty"``, or the
        basis function ``"ns"``, ``"bs"``, ``"poly"`` or ``"nsk"`` of an unpenalized term."""
        if self.basis is not None:
            return self.basis
        return self.penalty.kind if self.penalized else "pspline"


_SingleDesignTerm = (
    _NumericDesignTerm | _MatrixDesignTerm | _CategoricalDesignTerm | _PenaltyDesignTerm
)


@dataclass(frozen=True)
class _InteractionDesignTerm:
    factors: tuple[_SingleDesignTerm, ...]


_DesignTerm = _SingleDesignTerm | _InteractionDesignTerm


@dataclass(frozen=True)
class _FormulaDesign:
    response: _SurvResponseSpec | None
    covariates: tuple[_DesignTerm, ...]
    offsets: tuple[_CovariateTerm, ...]
    term_assignments: tuple[int, ...] = ()
    strata: tuple[str, ...] = ()
    intercept: bool = False
    variables: tuple[_CovariateTerm, ...] = ()
    variable_labels: tuple[str, ...] = ()
    logical_offsets: tuple[str, ...] = ()


@dataclass(frozen=True)
class CchModel:
    """R's ``cch`` object: the engine fit plus the formula metadata ``cch()`` keeps.

    ``sc_ids`` are the ids of the rows of the Borgan estimators' ``sc`` (R's rownames), in
    R's ``rowsum`` order: numbers ascending, factor ids in level order, other labels sorted.
    """

    fit: _core.CchFitResult
    formula: str
    design: _FormulaDesign
    coefficient_names: tuple[str, ...]
    y: Surv
    id: tuple[Any, ...]
    subcoh: tuple[int, ...]
    stratum: tuple[Any, ...] | None
    cohort_size: tuple[int, ...]
    subcohort_size: tuple[int, ...]
    sc_ids: tuple[Any, ...] | None
    stratum_names: tuple[str, ...] | None = None

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "coef_names" in state:
            state = {**state, "coefficient_names": state["coef_names"]}
            del state["coef_names"]
        self.__dict__.update(state)

    @property
    def coefficients(self) -> list[float]:
        return list(self.fit.coefficients)

    @property
    def var(self) -> list[list[float]]:
        return [list(row) for row in self.fit.var]

    @property
    def naive_var(self) -> list[list[float]]:
        return [list(row) for row in self.fit.naive_var]

    @property
    def phase2var(self) -> list[list[float]]:
        return [list(row) for row in self.fit.phase2var]

    @property
    def sc(self) -> list[list[float]] | None:
        """The Borgan estimators' weighted score residuals collapsed by id, one row per id."""

        sc = self.fit.sc
        return None if sc is None else [list(row) for row in sc]

    @property
    def method(self) -> str:
        return str(self.fit.method)

    @property
    def stratified(self) -> bool:
        return bool(self.fit.stratified)


@dataclass(frozen=True)
class AaregModel:
    n: list[int]
    times: list[float] = field(repr=False)
    n_risk: list[float] = field(repr=False)
    coefficient: list[list[float]] = field(repr=False)
    coefficient_names: list[str]
    test_statistic: list[float]
    test_statistic_names: list[str]
    test_variance: list[list[float]] = field(repr=False)
    test: str
    time_weights: list[list[float]] = field(repr=False)
    dfbeta: list[list[list[float]]] | None = field(default=None, repr=False)
    robust_test_variance: list[list[float]] | None = field(default=None, repr=False)
    formula: str | None = None
    weights: list[float] | None = field(default=None, repr=False)
    cluster: list[Any] | None = field(default=None, repr=False)
    cluster_levels: list[Any] | None = field(default=None, repr=False)
    model: dict[str, Any] | None = field(default=None, repr=False)
    x: list[list[float]] | None = field(default=None, repr=False)
    y: Surv | None = field(default=None, repr=False)
    term_labels: tuple[str, ...] = ()
    na_action: NaAction | None = field(default=None, repr=False)

    @property
    def nrisk(self) -> list[float]:
        return self.n_risk

    @property
    def coefficients(self) -> list[list[float]]:
        return self.coefficient

    @property
    def tweight(self) -> list[list[float]]:
        return self.time_weights

    @property
    def test_var(self) -> list[list[float]]:
        return self.test_variance

    @property
    def test_var2(self) -> list[list[float]] | None:
        return self.robust_test_variance


def _call_label(call: str) -> str:
    """The label of *call*, without the backquotes that mark ``pi`` as a column."""

    return call.replace("`pi`", "pi")


@dataclass(frozen=True)
class _SurvResponseSpec:
    """The left-hand side of a formula: a ``Surv(...)`` call, or a plain numeric response.

    ``surv`` is ``False`` for a formula such as ``time ~ 1`` (``pyears``, ``survexp``),
    whose single argument is the follow-up expression.  ``timeline`` marks a
    ``Surv2(time, event)`` response, whose ``repeated`` option it keeps.  ``stored``
    marks a response that is already a ``Surv`` (or, with ``timeline``, ``Surv2``)
    object, the data column (or variable) a bare name such as ``y ~ x`` reads; its only
    column is that name, and ``type``/``origin`` are the object's own.
    """

    arguments: tuple[str, ...]
    columns: tuple[str, ...]
    type: str | None
    origin: float = 0.0
    surv: bool = True
    timeline: bool = False
    repeated: bool | str = False
    stored: bool = False

    @property
    def name(self) -> str:
        """R's name of the response column in the model frame."""

        if self.stored and not self.arguments[0].startswith("("):
            # R deparses a symbol bare (`my y` is my y) and keeps a parenthesized one.
            return self.columns[0]
        if self.stored or not self.surv:
            return _call_label(self.arguments[0])
        call = "Surv2" if self.timeline else "Surv"
        return _call_label(f"{call}({', '.join(self.arguments)})")


@dataclass(frozen=True)
class NaAction:
    """R's ``na.action`` attribute of a model frame (a fit's ``fit$na.action``): the
    1-based rows ``na.omit`` or ``na.exclude`` removed, and which of the two did (R's
    class, ``"omit"`` or ``"exclude"``).  The ``residuals`` and ``predict`` methods pad
    an ``"exclude"`` fit's values back to every row, with NaN at these (``naresid``)."""

    rows: tuple[int, ...]
    kind: str

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class ModelFrame:
    """R's ``model.frame`` for a survival formula.

    ``data`` is the caller's data or, when ``subset`` or the ``na.action`` removed rows,
    a mapping of the formula's variables at the kept rows; ``response`` is the ``Surv``
    (or ``Surv2``) response (``y`` a numeric vector or NumPy matrix response, or both
    ``None`` for ``~ x``); the R-style extra arguments (``weights``, ``offset``, ``id``,
    ``cluster``, ``istate``) are row aligned with it.  ``na_action`` records the rows the
    ``na.action`` removed (``None`` when it removed none).
    """

    formula: str
    data: Any
    n: int
    spec: _SurvResponseSpec | None
    response: Surv | Surv2 | None
    y: list[float] | NDArray[np.float64] | None
    terms: _FormulaTerms
    weights: list[Any] | None = None
    offset: list[float] | None = None
    id: list[Any] | None = None
    cluster: list[Any] | None = None
    istate: list[Any] | None = None
    na_action: NaAction | None = None
    extra: dict[str, Sequence[Any]] = field(default_factory=dict)

    @property
    def response_name(self) -> str | None:
        return None if self.spec is None else self.spec.name

    @property
    def response_columns(self) -> tuple[str, ...]:
        return () if self.spec is None else self.spec.columns


@dataclass(frozen=True)
class ConcordanceResult:
    """R's ``concordance`` object.

    ``concordance``, ``var``, ``cvar`` and ``dfbeta`` are scalars/vectors for one
    predictor and vectors/matrices for several, exactly as ``concordancefit`` returns
    them; ``count`` is one named row of ``concordant``/``discordant``/``tied.x``/
    ``tied.y``/``tied.xy`` (a list of rows when several predictors or kept strata),
    and ``names`` labels those rows (predictor names or stratum levels).  With a
    cluster, ``dfbeta`` has one row per cluster in sorted cluster order.  ``ranks`` is
    R's data frame as the columns ``time``/``rank``/``timewt``/``casewt`` (a list of
    such tables for several predictors; for several fits one table led by a ``fit``
    column, as ``cord.work`` stacks them).
    """

    concordance: float | list[float]
    count: dict[str, float] | list[dict[str, float]]
    n: int
    names: list[str] | None = None
    var: float | list[list[float]] | None = None
    cvar: float | list[float] | None = None
    dfbeta: list[float] | list[list[float]] | None = None
    influence: list[list[float]] | list[list[list[float]]] | None = None
    ranks: dict[str, list[Any]] | list[dict[str, list[float]]] | None = None
    formula: str | None = None
    na_action: NaAction | None = None

    @property
    def std(self) -> float | list[float] | None:
        """``sqrt(var)`` (``sqrt(diag(var))`` for several predictors), as ``print`` reports."""

        if self.var is None:
            return None
        if isinstance(self.var, list):
            return [math.sqrt(self.var[idx][idx]) for idx in range(len(self.var))]
        return math.sqrt(self.var)


@dataclass(frozen=True)
class SurvConcordanceResult:
    """R's deprecated ``survConcordance`` object.

    ``stats`` is ``survConcordance.fit``'s row of ``concordant``/``discordant``/
    ``tied.risk``/``tied.time``/``std(c-d)``, or one such row per stratum keyed by its
    level; ``std_err`` is R's ``std.err``, the summed ``std(c-d)`` over twice the number
    of comparable pairs.
    """

    concordance: float
    stats: dict[str, float] | dict[str, dict[str, float]]
    n: int
    std_err: float
    na_action: NaAction | None = None


def _anova_cell(value: Any) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.5g}"
    return str(value)


@dataclass(frozen=True, repr=False)
class AnovaResult:
    """R's ``anova`` table of Cox and parametric survival models (an ``anova`` data frame).

    ``columns`` holds the table under R's column names, in R's order: ``loglik``,
    ``Chisq``, ``Df`` and ``Pr(>|Chi|)`` for coxph; ``Df``, ``Deviance``, ``Resid. Df``,
    ``-2*LL`` and ``Pr(>Chi)`` for survreg, with ``Terms`` and ``Test`` for a list of
    models.  The p-value column is absent without a test, and NaN stands for R's NA.
    ``row_names`` are the table's row names and ``heading`` the lines R prints above it.
    ``result["Chisq"]`` is a column.
    """

    columns: dict[str, list[Any]]
    row_names: list[str]
    heading: list[str]

    def __getitem__(self, column: str) -> list[Any]:
        return self.columns[column]

    def __contains__(self, column: object) -> bool:
        return column in self.columns

    def frame(self) -> dict[str, list[Any]]:
        """The table as columns, with R's column names."""

        return {name: list(values) for name, values in self.columns.items()}

    @property
    def loglik(self) -> list[float] | None:
        """The log-likelihoods of a Cox table."""

        return self.columns.get("loglik")

    @property
    def neg2loglik(self) -> list[float] | None:
        """The ``-2*LL`` column of a survreg table."""

        return self.columns.get("-2*LL")

    def __repr__(self) -> str:
        header = ["", *self.columns]
        body = [
            [name, *(_anova_cell(values[i]) for values in self.columns.values())]
            for i, name in enumerate(self.row_names)
        ]
        widths = [max(len(row[j]) for row in [header, *body]) for j in range(len(header))]
        lines = [
            " ".join(
                cell.ljust(widths[j]) if j == 0 else cell.rjust(widths[j])
                for j, cell in enumerate(row)
            ).rstrip()
            for row in [header, *body]
        ]
        return "\n".join([*self.heading, "", *lines])


class _ModelSummary(Mapping[str, Any]):
    """Read-only ``summary["component"]`` access to a model summary's fields.

    The keys are the field names; R's dotted spelling (``"conf.int"``) is accepted too.
    A component R leaves out (``NULL``) is None as an attribute and absent as a key.
    """

    __slots__ = ()
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def __getitem__(self, key: str) -> Any:
        name = key.replace(".", "_")
        if name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is not None:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name in self.__dataclass_fields__ if getattr(self, name) is not None)

    def __len__(self) -> int:
        return sum(1 for _ in self)


@dataclass(frozen=True)
class SummaryCoxphResult(_ModelSummary):
    """R's ``summary.coxph``.

    ``coefficients`` has one row per coefficient with R's columns ``coef``,
    ``exp(coef)``, ``se(coef)``, ``robust se`` (robust fits), ``z`` and ``Pr(>|z|)``;
    ``conf_int`` has ``exp(coef)``, ``exp(-coef)`` and the limits named for the level
    (``lower .95``, ``upper .95``).  ``loglik`` is the null and final log-likelihood.
    """

    n: int
    nevent: float
    loglik: list[float]
    coefficients: list[dict[str, Any]]
    logtest: dict[str, float]
    sctest: dict[str, float]
    rsq: dict[str, float]
    used_robust: bool
    concordance: dict[str, float]
    columns: list[str]
    method: str
    na_action: NaAction | None = None
    conf_int: list[dict[str, Any]] | None = None
    waldtest: dict[str, float] | None = None
    robscore: dict[str, float] | None = None
    cmap: Any | None = None
    states: list[str] | None = None


@dataclass(frozen=True)
class SummaryCoxphPenalResult(_ModelSummary):
    """R's ``summary.coxph.penal``: one row per term with R's columns ``coef``,
    ``se(coef)``, ``se2``, ``Chisq``, ``DF`` and ``p``, the penalty reports in
    ``print2`` and the other components of :class:`SummaryCoxphResult`."""

    n: int
    nevent: float
    loglik: list[float]
    iter: list[int]
    df: list[float]
    coefficients: list[dict[str, Any]]
    logtest: dict[str, float]
    concordance: dict[str, float]
    columns: list[str]
    method: str
    na_action: NaAction | None = None
    conf_int: list[dict[str, Any]] | None = None
    print2: list[str] | None = None
    waldtest: dict[str, float] | None = None


@dataclass(frozen=True)
class SummarySurvregResult(_ModelSummary):
    """R's ``summary.survreg``.

    ``coefficients`` is R's named coefficient vector, as a dict from name to value;
    ``table`` has one row per coefficient and log-scale with R's columns ``Value``,
    ``Std. Error``, ``z`` and ``p`` (``Std. Err`` and ``(Naive SE)`` for a robust fit).
    ``scale`` is the scale, or a dict of the scale of each stratum, and ``parms`` the
    distribution line R prints.  ``fixed_scale``, ``distribution``,
    ``distribution_parameters`` and ``chi_df`` are what the printed summary shows.
    """

    coefficients: dict[str, float]
    table: list[dict[str, Any]]
    var: list[list[float]]
    df: Any
    loglik: list[float]
    iter: Any
    idf: int
    scale: float | dict[str, float]
    parms: str
    n: int
    chi: float
    robust: bool
    fixed_scale: bool
    distribution: str
    chi_df: float
    na_action: NaAction | None = None
    correlation: list[list[float]] | None = None
    distribution_parameters: list[float] | None = None


@dataclass(frozen=True)
class SummaryAaregResult(_ModelSummary):
    """R's ``summary.aareg``: ``table`` has one row per coefficient with R's columns
    ``slope``, ``coef``, ``se(coef)``, ``robust se`` (with a robust variance), ``z`` and
    ``p``; ``chisq`` is the test of the covariates (the intercept excluded) on ``df``
    degrees of freedom, with p-value ``p``."""

    table: list[dict[str, Any]]
    test: str
    test_statistic: list[float]
    test_var: list[list[float]]
    chisq: float
    n: list[int]
    df: int
    p: float
    test_var2: list[list[float]] | None = None


@dataclass(frozen=True)
class SummaryCchResult(_ModelSummary):
    """R's ``summary.cch``: ``coefficients`` has one row per coefficient with R's
    columns ``Value``, ``SE``, ``Z`` and ``p``."""

    method: str
    cohort_size: list[int]
    subcohort_size: list[int]
    coefficients: list[dict[str, Any]]
    stratified: bool
    stratum_names: list[str] | None = None


class TermsPrediction(list):
    """``predict(fit, type="terms")`` for a Cox model: one row of term contributions
    per observation.

    ``constant`` is R's ``attr(, "constant")``, ``sum(coef * means)``, which the
    terms add up to the linear predictor less.  It is None where R drops the
    attribute: rows padded for ``na.exclude``, ``collapse`` sums and a sparse
    frailty without new data.
    """

    constant: float | None

    def __init__(self, rows: Any = (), constant: float | None = None) -> None:
        super().__init__(rows)
        self.constant = constant


@dataclass(frozen=True)
class PredictResult:
    fit: Any
    se_fit: Any

    def __iter__(self):
        yield self.fit
        yield self.se_fit

    @property
    def predictions(self) -> Any:
        return self.fit

    @property
    def se(self) -> Any:
        return self.se_fit


class StrataFactor:
    codes: list[int | None]
    levels: list[str]
    labels: list[str | None]
    counts: list[int]
    _codes_array: NDArray[np.int64] | None

    def __init__(
        self,
        codes: list[int | None] | None,
        levels: list[str],
        labels: list[str | None] | None,
        counts: list[int],
        *,
        _codes_array: NDArray[np.int64] | None = None,
    ) -> None:
        if codes is None and _codes_array is None:
            raise ValueError("StrataFactor requires codes or _codes_array")
        if codes is not None:
            object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "levels", levels)
        if labels is not None:
            object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "counts", counts)
        if _codes_array is not None:
            object.__setattr__(self, "_codes_array", _codes_array)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"cannot delete field {name!r}")

    def __getattr__(self, name: str) -> Any:
        if name == "_codes_array":
            return None
        if name == "codes":
            arr = self.__dict__.get("_codes_array")
            if arr is None:
                return []
            if (arr < 0).any():
                codes: list[int | None] = [None if c < 0 else c for c in arr.tolist()]
            else:
                codes = arr.tolist()
            object.__setattr__(self, "codes", codes)
            return codes
        if name == "labels":
            levels = self.levels
            labels: list[str | None] = [
                None if code is None else levels[code] for code in self.codes
            ]
            object.__setattr__(self, "labels", labels)
            return labels
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def categories(self) -> tuple[str, ...]:
        """Declared levels for factor consumers, returned as an immutable snapshot."""

        return tuple(self.levels)

    def __iter__(self) -> Iterator[str | None]:
        return iter(self.labels)

    def __len__(self) -> int:
        codes = self.__dict__.get("codes")
        if codes is not None:
            return len(codes)
        arr = self.__dict__.get("_codes_array")
        return 0 if arr is None else int(len(arr))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StrataFactor):
            return NotImplemented
        return (
            self.levels == other.levels
            and self.counts == other.counts
            and self.codes == other.codes
            and self.labels == other.labels
        )

    def __repr__(self) -> str:
        return (
            f"StrataFactor(codes={self.codes!r}, levels={self.levels!r}, "
            f"labels={self.labels!r}, counts={self.counts!r})"
        )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "codes": self.codes,
            "levels": self.levels,
            "labels": self.labels,
            "counts": self.counts,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "codes", state["codes"])
        object.__setattr__(self, "levels", state["levels"])
        object.__setattr__(self, "labels", state["labels"])
        object.__setattr__(self, "counts", state["counts"])


@dataclass(frozen=True)
class SurvexpResult:
    """R's ``survexp`` object: expected survival at ``time`` for each group.

    ``surv`` and ``n_risk`` are vectors for one curve and row-major
    ``ntime x ngroup`` matrices (``strata`` naming the columns) otherwise; the
    individual methods return a plain list instead.

    ``model=True`` retains the evaluated model frame in ``model``. Otherwise,
    ``x=True`` retains a ``StrataFactor`` (a vector of ones without groups), and
    ``y=True`` retains the numeric follow-up times. ``formula`` and ``term_labels``
    identify the original formula regardless of the retention flags.
    """

    time: list[float]
    surv: list[float] | list[list[float]]
    n_risk: list[float] | list[list[float]]
    method: str
    n: int
    strata: list[str] | None = None
    formula: str | None = None
    term_labels: list[str] = field(default_factory=list)
    model: dict[str, Any] | None = None
    x: StrataFactor | list[float] | None = None
    y: list[float] | None = None

    @property
    def cumhaz(self) -> list[float] | list[list[float]]:
        """``-log(surv)``, preserving missing survival and infinite zero-survival hazards."""

        def negative_log(value: float) -> float:
            if value > 0.0:
                return -math.log(value)
            return math.inf if value == 0.0 else math.nan

        if self.surv and isinstance(self.surv[0], list):
            matrix = cast(list[list[float]], self.surv)
            return [[negative_log(value) for value in row] for row in matrix]
        return [negative_log(value) for value in cast(list[float], self.surv)]


@dataclass(frozen=True)
class SummarySurvexpResult:
    """Selected expected-survival rows, with one vector or a time-by-curve matrix.

    ``strata`` names the curve columns, as in :class:`SurvexpResult`.
    """

    time: list[float]
    surv: list[float] | list[list[float]]
    n_risk: list[float] | list[list[float]]
    method: str
    strata: list[str] | None = None


@dataclass(frozen=True)
class PyearsResult:
    """R's ``pyears`` object.

    ``pyears``, ``n``, ``event`` and ``expected`` are the R arrays as row-major
    nested lists over ``dim`` (a flat list for one dimension, a scalar list for no
    grouping); ``dimnames`` maps each term label to its level labels, in formula
    order.  ``data`` is the ``data.frame = TRUE`` layout instead.  ``na_action``
    records the rows the ``na.action`` removed (``None`` when it removed none).

    ``model=True`` retains the evaluated model frame in ``model``. Otherwise,
    ``x=True`` retains the one-based grouping codes and raw ``tcut`` times as a
    row-major matrix (a vector of ones without groups), and ``y=True`` retains
    the ``Surv`` response or a numeric matrix. ``formula`` and
    ``term_labels`` identify the formula regardless of the retention flags.
    """

    pyears: Any
    n: Any
    offtable: float
    observations: int
    tcut: bool
    dim: list[int]
    dimnames: dict[str, list[str]]
    event: Any = None
    expected: Any = None
    data: dict[str, list[Any]] | None = None
    na_action: NaAction | None = None
    formula: str | None = None
    term_labels: list[str] = field(default_factory=list)
    model: dict[str, Any] | None = None
    x: list[float] | list[list[float]] | None = None
    y: Surv | list[list[float]] | None = None
    summary: str | None = None

    @property
    def group(self) -> list[str]:
        """The cell labels in column-major order."""

        if not self.dimnames:
            return ["(all)"]
        labels = [""] * math.prod(self.dim)
        for cell in range(len(labels)):
            parts = []
            remainder = cell
            for extent, levels in zip(self.dim, self.dimnames.values(), strict=True):
                parts.append(levels[remainder % extent])
                remainder //= extent
            labels[cell] = ", ".join(parts)
        return labels


class FinegrayFrame(dict[str, list[Any]]):
    """Column-oriented Fine-Gray expansion with the selected endpoint attached."""

    event: Any

    def __init__(
        self,
        columns: Mapping[str, Sequence[Any]] | None = None,
        *,
        event: Any = None,
    ) -> None:
        super().__init__()
        if columns is not None:
            for name, values in columns.items():
                self[str(name)] = values if isinstance(values, list) else list(values)
        self.event = event

    def copy(self) -> FinegrayFrame:
        """Return a shallow copy that retains the selected endpoint."""

        return FinegrayFrame(self, event=self.event)


@dataclass(frozen=True)
class TmergeOperation:
    """A time-dependent update consumed by :func:`tmerge`."""

    kind: str
    time: Any
    value: Any | None = None
    default: Any | None = None
    censor: Any | None = None


@dataclass(frozen=True)
class TmergeFrame(Mapping[str, list[Any]]):
    """Column-oriented start/stop data with retained ``tmerge`` metadata.

    ``tcount`` holds each argument's counts by name (the last call's for a repeated
    name); ``tcount_rows`` keeps every argument's row in order, repeats included, as
    R's ``tcount`` matrix does."""

    columns: dict[str, list[Any]]
    tname: dict[str, str]
    tevent: dict[str, Any]
    tdcvar: tuple[str, ...]
    tcount: dict[str, dict[str, int]]
    tcount_rows: tuple[tuple[str, dict[str, int]], ...] = ()

    def __getitem__(self, key: str) -> list[Any]:
        return self.columns[key]

    def __iter__(self):
        return iter(self.columns)

    def __len__(self) -> int:
        return len(self.columns)

    def copy(self) -> TmergeFrame:
        return TmergeFrame(
            columns={name: values.copy() for name, values in self.columns.items()},
            tname=dict(self.tname),
            tevent=dict(self.tevent),
            tdcvar=tuple(self.tdcvar),
            tcount={name: dict(counts) for name, counts in self.tcount.items()},
            tcount_rows=tuple((name, dict(counts)) for name, counts in self.tcount_rows),
        )


@dataclass(frozen=True)
class CoxZphResult:
    """R's ``cox.zph`` object: ``table`` rows (``name``, ``chisq``, ``df``, ``p``), the
    transformed times ``x``, the death times ``time``, the scaled Schoenfeld residual
    matrix ``y`` (one column per term, named by ``names``) and its variance ``var``.
    ``df`` is a float: a penalized fit's terms have fractional degrees of freedom."""

    table: list[dict[str, float | str]]
    x: list[float] = field(repr=False)
    time: list[float] = field(repr=False)
    y: list[list[float]] = field(repr=False)
    var: list[list[float]] = field(repr=False)
    transform: str
    names: list[str]
    strata: list[Any] | None = field(default=None, repr=False)

    def subset(
        self, indices: Sequence[int], table_indices: Sequence[int] | None = None
    ) -> CoxZphResult:
        """``[.cox.zph``: keep the selected terms (0-based), dropping deaths that
        played no role in them (strata by covariate interactions).  ``table_indices``
        are the rows of the table the same subscript selects (R applies it to the
        table too, so a negative subscript keeps the GLOBAL row); the selected terms
        by default."""

        selected = [index(value) for value in indices]
        if any(value < 0 or value >= len(self.names) for value in selected):
            raise IndexError("invalid variable requested")
        rows = selected if table_indices is None else [index(value) for value in table_indices]
        if any(value < 0 or value >= len(self.table) for value in rows):
            raise IndexError("invalid variable requested")
        y = [[row[col] for col in selected] for row in self.y]
        keep = list(range(len(y)))
        if self.strata is not None:
            keep = [idx for idx, row in enumerate(y) if not all(math.isnan(v) for v in row)]
        return CoxZphResult(
            table=[self.table[row] for row in rows],
            x=[self.x[idx] for idx in keep],
            time=[self.time[idx] for idx in keep],
            y=[y[idx] for idx in keep],
            var=[[self.var[row][col] for col in selected] for row in selected],
            transform=self.transform,
            names=[self.names[col] for col in selected],
            strata=None if self.strata is None else [self.strata[idx] for idx in keep],
        )


@dataclass(frozen=True)
class CoxphDetailResult:
    """R's ``coxph.detail`` list: one entry per unique event time (``time``,
    ``nevent``, ``nrisk``, ``hazard``, ``varhaz``, ``wtrisk``, ``means``, ``score``,
    ``imat``) plus the ``x``/``y`` data in ``rorder`` order."""

    time: list[float]
    nevent: list[int]
    nrisk: list[int]
    hazard: list[float]
    varhaz: list[float]
    wtrisk: list[float]
    means: list[list[float]]
    score: list[list[float]]
    imat: list[list[list[float]]]
    x: list[list[float]]
    y: list[list[float]]
    strata: dict[str, int] | None = None
    riskmat: list[list[int]] | None = None
    sortorder: list[int] | None = None
    weights: list[float] | None = None
    nevent_wt: list[float] | None = None
    nrisk_wt: list[float] | None = None

    @property
    def cumhaz(self) -> list[float]:
        total = 0.0
        values: list[float] = []
        for increment in self.hazard:
            total += increment
            values.append(total)
        return values


@dataclass(frozen=True)
class CoxphWtestResult:
    """R's ``coxph.wtest`` list."""

    test: list[float]
    df: int
    solve: list[float] | list[list[float]] | float


@dataclass(frozen=True)
class BasehazResult:
    """R's ``basehaz`` data frame: ``hazard`` (one column per newdata row when
    ``newdata`` had several), ``time`` and the ``strata`` labels."""

    hazard: list[float] | list[list[float]]
    time: list[float]
    strata: list[str] | None = None


class _CurveArray:
    """A curve field held as a float64 array until it is read as lists.

    ``values`` is 1-D for one curve and ``ntime x ncurve`` otherwise, the shapes
    ``tolist()`` turns into R's vector or matrix rows. The lists are built once,
    under a lock, so fields that share one ``_CurveArray`` (``std_chaz`` and
    ``std_err`` of a cumulative-hazard curve) and concurrent readers all get one list
    object. Once built, the lists are the curve: callers may edit them in place, as
    they could edit the stored lists before, so readers (:meth:`current`), pickling
    and copying use the lists from then on.
    """

    __slots__ = ("_lists", "values")

    def __init__(self, values: NDArray[np.float64]) -> None:
        self.values = values
        self._lists: list[Any] | None = None

    def lists(self) -> list[Any]:
        lists = self._lists
        if lists is None:
            with _CURVE_LISTS_LOCK:
                if self._lists is None:
                    self._lists = self.values.tolist()
                lists = self._lists
        return lists

    def current(self) -> Any:
        """The lists once they have been built, else the array."""

        return self.values if self._lists is None else self._lists

    def __reduce__(self) -> tuple[Any, tuple[Any]]:
        # A plain tuple of arguments pickles under every protocol; built (and
        # possibly edited) lists are kept as the plain lists they read as.
        if self._lists is not None:
            return (list, (self._lists,))
        return (_CurveArray, (self.values,))

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        # A deep copy of the lists shares their float objects, as a deep copy of the
        # stored lists always did, so a copy still compares equal when a curve
        # holds NaN.
        return copy.deepcopy(self.lists(), memo)


class _CurveField:
    """A ``CoxSurvfitResult`` curve field: read as nested lists, stored as given.

    The value lives in the instance ``__dict__`` under the field's own name, so
    pickles made before curve fields were lazy (whose state holds the lists) load
    unchanged. A stored :class:`_CurveArray` becomes its lists on first read.
    """

    def __init__(self, name: str, default: Any) -> None:
        self.name = name
        self.default = default

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            if self.default is _NO_DEFAULT:
                raise AttributeError(self.name)
            return self.default
        value = instance.__dict__.get(self.name)
        return value.lists() if isinstance(value, _CurveArray) else value

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__[self.name] = value


_CURVE_FIELD_USE: dict[tuple[type, str], bool] = {}


def _uses_curve_field(cls: type, name: str) -> bool:
    """Whether ``cls`` reads field ``name`` through :class:`_CurveField`; a dataclass
    subclass that redeclares the field, or one with ``slots=True``, does not."""

    key = (cls, name)
    uses = _CURVE_FIELD_USE.get(key)
    if uses is None:
        attribute = next(
            (klass.__dict__[name] for klass in cls.__mro__ if name in klass.__dict__), None
        )
        uses = _CURVE_FIELD_USE[key] = isinstance(attribute, _CurveField)
    return uses


_CURVE_LISTS_LOCK = threading.Lock()


def _stored_curve(values: NDArray[np.float64]) -> _CurveArray | list[Any]:
    """A curve field's value as ``CoxSurvfitResult`` stores it: the array, until it is
    read as lists, or the empty list a curve without times reads as."""

    import numpy as np

    if not len(values):
        return values.tolist()
    return _CurveArray(np.ascontiguousarray(values, dtype=np.float64))


def _present_curve(values: Any) -> Any:
    """A curve field, or ``None`` when it is absent or empty: ``values or None`` for
    lists, without testing an array's truth."""

    return None if values is None or len(values) == 0 else values


_NO_DEFAULT = object()
_CURVE_FIELDS = ("surv", "cumhaz", "std_err", "std_chaz", "lower", "upper")
_COUNT_FIELDS = ("time", "n_risk", "n_event", "n_censor")


@dataclass(frozen=True)
class CoxSurvfitResult:
    """R's ``survfit.coxph`` object (class ``survfitcox``).

    ``time``/``n_risk``/``n_event``/``n_censor`` are the strata blocks laid end to end
    (``strata`` maps each block's name to its length, ``n`` is the size of each);
    ``surv``, ``cumhaz``, ``std_err``, ``std_chaz``, ``lower`` and ``upper`` are vectors
    for one curve, or ``ntime x ncurve`` matrices (one column per ``newdata`` row, named
    by ``colnames``, R's ``colnames(fit$surv)``).

    The curve fields read as nested lists. ``survfit`` stores them as arrays and builds
    each list on its first read, so callers that want arrays should use
    :meth:`to_arrays`, which never builds the lists.
    """

    n: list[int]
    time: list[float] = field(repr=False)
    n_risk: list[float] = field(repr=False)
    n_event: list[float] = field(repr=False)
    n_censor: list[float] = field(repr=False)
    surv: list[float] | list[list[float]] = field(repr=False)
    cumhaz: list[float] | list[list[float]] = field(repr=False)
    type: str
    strata: dict[str, int] | None = None
    std_err: list[float] | list[list[float]] | None = field(default=None, repr=False)
    std_chaz: list[float] | list[list[float]] | None = field(default=None, repr=False)
    lower: list[float] | list[list[float]] | None = field(default=None, repr=False)
    upper: list[float] | list[list[float]] | None = field(default=None, repr=False)
    logse: bool = True
    conf_type: str = "none"
    conf_int: float | None = None
    start_time: float | None = None
    newdata: Any | None = field(default=None, repr=False)
    colnames: list[str] | None = None
    strata_labels: list[str] | None = field(default=None, repr=False)

    @property
    def strata_names(self) -> list[str]:
        return self.strata_labels if self.strata_labels is not None else list(self.strata or {})

    def _stored_curve_value(self, name: str) -> Any:
        if _uses_curve_field(type(self), name):
            return self.__dict__.get(name)
        return getattr(self, name)

    def _curve_values(self, name: str) -> Any:
        """A curve field for the package's readers: the float64 array ``survfit``
        stored, without building its lists, or the lists once they exist (they may
        have been edited), or else the value the field was given."""

        value = self._stored_curve_value(name)
        return value.current() if isinstance(value, _CurveArray) else value

    def _curve_is_lazy(self, name: str) -> bool:
        """Whether a curve field is still only its stored array."""

        value = self._stored_curve_value(name)
        return isinstance(value, _CurveArray) and value._lists is None

    def _curve_reads_as_list(self, name: str) -> bool:
        """Whether a curve field reads as a list (stored as one, or as its array)."""

        return isinstance(self._stored_curve_value(name), list | _CurveArray)

    def to_arrays(self) -> dict[str, NDArray[np.float64]]:
        """Independent writable NumPy snapshots of the time grid and curves.

        ``time``, ``n_risk``, ``n_event`` and ``n_censor`` are vectors over the strata
        blocks; ``surv``, ``cumhaz``, ``std_err``, ``std_chaz``, ``lower`` and
        ``upper`` are vectors for one curve or ``ntime x ncurve`` matrices, as the
        fields are. Fields that are absent (``None``) are left out. Reading curves
        this way never builds their nested lists.
        """

        import numpy as np

        arrays = {name: np.array(getattr(self, name), dtype=np.float64) for name in _COUNT_FIELDS}
        for name in _CURVE_FIELDS:
            value = self._curve_values(name)
            if value is not None:
                arrays[name] = np.array(value, dtype=np.float64)
        return arrays

    @property
    def has_data_margin(self) -> bool:
        if self.logse is None and self.newdata is None:
            return False
        surv = self._curve_values("surv")
        ndim = getattr(surv, "ndim", None)
        if ndim is not None:
            return bool(ndim == 2)
        return isinstance(surv[0], list) if surv else self.colnames is not None

    @property
    def dim(self) -> dict[str, int]:
        dims = {"strata": len(self.strata)} if self.strata is not None else {}
        if self.has_data_margin:
            dims["data"] = self.ncurve
        return dims

    @property
    def ncurve(self) -> int:
        surv = self._curve_values("surv")
        ndim = getattr(surv, "ndim", None)
        if ndim is not None:
            shape: Any = getattr(surv, "shape", None)
            return int(shape[1]) if ndim == 2 else 1
        if not surv and self.colnames is not None:
            return len(self.colnames)
        return len(surv[0]) if surv and isinstance(surv[0], list) else 1

    def subset(
        self, *, strata: Any | None = None, data: Any | None = None, drop: bool = True
    ) -> CoxSurvfitResult:
        """Select stratum blocks and prediction rows using labels or zero-based indices."""
        from ._survfit import _subset_cox_survfit

        return _subset_cox_survfit(self, strata=strata, data=data, drop=drop)


def _install_curve_fields(cls: type[CoxSurvfitResult]) -> None:
    """Route the dataclass's curve fields through :class:`_CurveField`.

    Installed after ``@dataclass`` so the fields keep their declared defaults and
    ``repr=False``: the generated ``__init__`` sets them with ``object.__setattr__``,
    which a data descriptor on the class intercepts.
    """

    defaults = {item.name: item.default for item in dataclasses_fields(cls)}
    for name in _CURVE_FIELDS:
        default = defaults[name]
        setattr(cls, name, _CurveField(name, _NO_DEFAULT if default is MISSING else default))


_install_curve_fields(CoxSurvfitResult)


@dataclass(frozen=True)
class SurvfitCall:
    """The parts of R's ``fit$call`` that ``residuals.survfit`` and ``pseudo`` re-read.

    ``terms`` are the right-hand side term labels; ``strata(mf[terms])`` is the curve factor.
    ``stype`` and ``ctype`` give the curve that was fitted; ``type`` is the old-style ``type``
    argument as given, in which case R's call carries no ``stype`` or ``ctype``.
    """

    terms: tuple[str, ...] = ()
    stype: int = 1
    ctype: int = 1
    timefix: bool = True
    start_time: float | None = None
    p0: list[float] | None = None
    id: str | None = None
    type: str | None = None


class _EngineInfluence(NamedTuple):
    """Pickled in place of influence matrices that are views of the ``engine``'s own.

    ``pickle`` and ``copy`` would otherwise store each matrix twice, once in the fit's
    list and once in the encoded engine, and a restored fit would hold two copies;
    ``__setstate__`` takes the matrices from the restored engine instead (and names the
    rows of a Kaplan-Meier curve's matrices by ``clname``, as ``_km_result`` does).
    """

    clname: Sequence[Any] | None


def _views_of_engine(mine: Sequence[Any] | None, engines: Sequence[Any] | None) -> bool:
    """Whether each influence matrix of ``mine`` is a view of the engine curve's matrix."""

    if not mine or engines is None or len(mine) != len(engines):
        return False
    return all(
        curve.values.__array_interface__ == engine.values.__array_interface__
        for curve, engine in zip(mine, engines, strict=True)
    )


@dataclass(frozen=True)
class SurvfitInfluenceMatrix:
    """One curve's ``influence.surv`` or ``influence.chaz`` matrix of a ``survfit`` object.

    ``values[k]`` is the influence of cluster ``cluster[k]`` at each time of the curve;
    ``cluster`` holds R's row names: the ``cluster`` (else ``id``) values, in order of first
    appearance, or the observation numbers ``1..n`` when the observations are the clusters.
    Like ``survfitKM``, which names the rows ``clname[clusterid]``, it holds the engine's
    ``survival.surv_analysis.SurvfitInfluence`` (0-based cluster codes) and ``clname``, the
    levels every curve of the fit shares, or ``None`` when the engine's labels are already
    the observation numbers.  ``values`` is a read-only NumPy view of the engine's matrix.
    """

    influence: _core.SurvfitInfluence
    clname: Sequence[Any] | None = field(default=None, repr=False)

    @property
    def cluster(self) -> list[Any]:
        codes = self.influence.cluster
        return codes if self.clname is None else [self.clname[code] for code in codes]

    @property
    def values(self) -> NDArray[np.float64]:
        return self.influence.values


@dataclass(frozen=True)
class SurvfitResult:
    """R's ``survfit`` object for a single-endpoint curve (``survfitKM`` / ``survfitTurnbull``).

    Curves are stacked as in R: ``strata`` maps each curve's label to its number of rows.
    ``std_err`` is the standard error of ``log(surv)`` when ``logse`` is true and of ``surv``
    otherwise (the robust variance); ``std_chaz`` is always that of ``cumhaz``.  ``model`` is
    the model frame of the call (R re-evaluates it through ``model.frame``) and ``engine`` the
    Rust result the summary methods work from (for Turnbull curves, whose ``cumhaz``,
    ``std_chaz`` and ``t0`` are the values R's ``survfit0`` derives, it holds the curves as
    fitted).  As in R, a ``start.time`` of a Kaplan-Meier fit shows only as ``t0`` and
    ``time0`` marks a curve that already starts with its ``t0`` row, the result of
    ``survfit0``. ``na_action`` retains omitted model-frame positions so residuals
    and pseudo values can restore rows removed by ``na.exclude``.
    """

    n: list[int]
    time: list[float] = field(repr=False)
    n_risk: list[float] = field(repr=False)
    n_event: list[float] = field(repr=False)
    n_censor: list[float] = field(repr=False)
    surv: list[float] = field(repr=False)
    cumhaz: list[float] = field(repr=False)
    type: str
    t0: float
    n_enter: list[float] | None = field(default=None, repr=False)
    counts: _core.SurvfitCounts | None = field(default=None, repr=False)
    std_err: list[float] | None = field(default=None, repr=False)
    std_chaz: list[float] | None = field(default=None, repr=False)
    lower: list[float] | None = field(default=None, repr=False)
    upper: list[float] | None = field(default=None, repr=False)
    strata: dict[str, int] | None = None
    n_id: list[int] | None = None
    logse: bool | None = None
    conf_int: float | None = None
    conf_type: str | None = None
    conf_lower: str | None = None
    influence_surv: list[SurvfitInfluenceMatrix] | None = field(default=None, repr=False)
    influence_chaz: list[SurvfitInfluenceMatrix] | None = field(default=None, repr=False)
    time0: bool = False
    call: SurvfitCall = field(default_factory=SurvfitCall)
    model: dict[str, Any] | None = field(default=None, repr=False)
    engine: _core.SurvfitKMResult | None = field(default=None, repr=False, compare=False)
    na_action: NaAction | None = None

    @property
    def strata_names(self) -> list[str]:
        """The curve labels (``names(fit$strata)``), ``[]`` for a single unnamed curve."""

        return list(self.strata) if self.strata else []

    @property
    def dim(self) -> dict[str, int]:
        """R's ``dim(fit)``: the number of curves."""

        return {"strata": len(self.strata) if self.strata else 1}

    def subset(self, *, strata: Any | None = None, drop: bool = True) -> SurvfitResult:
        """R's ``fit[strata]``: the curves selected by label or 0-based index, in that
        order; one selected curve loses its stratum label unless ``drop=False``."""

        from ._models import _subset_survfit

        return cast(SurvfitResult, _subset_survfit(self, strata=strata, drop=drop))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        for name in ("influence_surv", "influence_chaz"):
            matrices = state[name]
            if _views_of_engine(
                [matrix.influence for matrix in matrices or ()], getattr(self.engine, name, None)
            ) and all(matrix.clname is matrices[0].clname for matrix in matrices):
                state[name] = _EngineInfluence(matrices[0].clname)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name in ("influence_surv", "influence_chaz"):
            if isinstance(state[name], _EngineInfluence):
                clname = state[name].clname
                state[name] = [
                    SurvfitInfluenceMatrix(curve, clname)
                    for curve in getattr(state["engine"], name)
                ]
        self.__dict__.update(state)


@dataclass(frozen=True)
class SurvfitMultiStateResult:
    """R's ``survfitms`` object: Aalen-Johansen probability-in-state curves.

    Row-major matrices have one row per time; the columns of ``n_risk``, ``n_event``,
    ``n_censor``, ``pstate``, ``std_err``, ``lower`` and ``upper`` are ``states``, those of
    ``n_transition``, ``cumhaz`` and ``std_chaz`` the observed transitions ``hazard_names``
    (R's ``"from:to"`` column names).  ``p0`` has one row per curve and ``transitions`` is
    ``survcheck``'s table of observed transitions (from state x to state or censored), which
    ``fit[, states]`` drops, as it drops ``n_id`` from a fit without strata.  The rows of
    each ``influence_pstate`` array are named, as in R, by the clusters' numbers ``1, 2, ...``
    in order of first appearance. ``na_action`` retains omitted model-frame positions
    for observation-level residual and pseudo-value outputs.
    """

    n: list[int]
    time: list[float] = field(repr=False)
    n_risk: list[list[float]] = field(repr=False)
    n_event: list[list[float]] = field(repr=False)
    n_censor: list[list[float]] = field(repr=False)
    n_transition: list[list[float]] = field(repr=False)
    pstate: list[list[float]] = field(repr=False)
    cumhaz: list[list[float]] = field(repr=False)
    p0: list[list[float]] = field(repr=False)
    states: list[str]
    hazard_names: list[str]
    transitions: NamedMatrix | None
    n_id: list[int] | None
    type: str
    t0: float
    n_enter: list[list[float]] | None = field(default=None, repr=False)
    counts: _core.SurvfitAJCounts | None = field(default=None, repr=False)
    std_err: list[list[float]] | None = field(default=None, repr=False)
    std_chaz: list[list[float]] | None = field(default=None, repr=False)
    std_auc: list[list[float]] | None = field(default=None, repr=False)
    se0: list[list[float]] | None = field(default=None, repr=False)
    lower: list[list[float]] | None = field(default=None, repr=False)
    upper: list[list[float]] | None = field(default=None, repr=False)
    strata: dict[str, int] | None = None
    logse: bool | None = None
    conf_int: float | None = None
    conf_type: str | None = None
    influence_pstate: list[_core.SurvfitAJInfluence] | None = field(default=None, repr=False)
    start_time: float | None = None
    time0: bool = False
    call: SurvfitCall = field(default_factory=SurvfitCall)
    model: dict[str, Any] | None = field(default=None, repr=False)
    engine: _core.SurvfitAJResult | None = field(default=None, repr=False, compare=False)
    oldstate: tuple[str, ...] | None = None
    clabel: str | None = None
    na_action: NaAction | None = None

    @property
    def strata_names(self) -> list[str]:
        return list(self.strata) if self.strata else []

    @property
    def dim(self) -> dict[str, int]:
        """R's ``dim(fit)``: the numbers of curves and states."""

        return {"strata": len(self.strata) if self.strata else 1, "states": len(self.states)}

    def subset(
        self,
        *,
        strata: Any | None = None,
        states: Any | None = None,
        drop: bool = True,
    ) -> SurvfitMultiStateResult:
        """R's ``fit[strata, states]``: the curves and states selected by label or 0-based
        index, in that order."""

        from ._models import _subset_survfit

        return cast(
            SurvfitMultiStateResult,
            _subset_survfit(self, strata=strata, states=states, drop=drop),
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if _views_of_engine(self.influence_pstate, getattr(self.engine, "influence_pstate", None)):
            state["influence_pstate"] = _EngineInfluence(None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if isinstance(state["influence_pstate"], _EngineInfluence):
            state["influence_pstate"] = state["engine"].influence_pstate
        self.__dict__.update(state)


@dataclass(frozen=True)
class CoxSurvfitMultiStateResult:
    """R's ``survfit.coxphms`` object (class ``c("survfitcoxms", "survfitms",
    "survfit")``): probability-in-state curves predicted from a multi-state Cox model.

    ``pstate[t, i, s]`` is the probability of state ``states[s]`` at ``time[t]`` for
    newdata row ``i``, and ``cumhaz[t, i, k]`` the cumulative hazard of transition
    ``cumhaz_names[k]`` (every transition of the model).  The counts (``n_risk``,
    ``n_event``, ``n_censor``: time x state; ``n_transition``: time x the observed
    transitions of ``transitions``) are the Aalen-Johansen ones of the data, as are
    ``n``, ``n_id`` and ``p0`` (one entry or row per stratum).  Strata stack their
    times, ``strata`` giving each block's length.  ``newdata`` holds the rows the curves
    are for (or the group labels after ``aggregate``).  ``engine`` holds the counts and
    time grid and follows stratum/state selections. A state subset drops ``cumhaz``
    and ``n_transition``; ``oldstate`` then records the original states. Probability
    mass in selected states is preserved without renormalization.
    """

    n: list[int]
    time: list[float] = field(repr=False)
    n_risk: list[list[float]] = field(repr=False)
    n_event: list[list[float]] = field(repr=False)
    n_censor: list[list[float]] = field(repr=False)
    n_transition: list[list[float]] | None = field(repr=False)
    n_id: list[int]
    pstate: NDArray[np.float64] = field(repr=False, compare=False)
    cumhaz: NDArray[np.float64] | None = field(repr=False, compare=False)
    cumhaz_names: list[str]
    p0: list[list[float]] = field(repr=False)
    states: list[str]
    transitions: NamedMatrix | None
    type: str
    t0: float
    start_time: float | None
    strata: dict[str, int] | None
    # Per-row values; a Surv or Surv2 column stays one object.
    newdata: dict[str, Any] | None = field(repr=False)
    stype: int = 2
    ctype: int = 1
    time0: bool = False
    oldstate: tuple[str, ...] | None = None
    engine: _core.SurvfitAJResult | None = field(default=None, repr=False, compare=False)

    @property
    def strata_names(self) -> list[str]:
        return list(self.strata) if self.strata else []

    @property
    def dim(self) -> dict[str, int]:
        """R's ``dim(fit)``: the strata (when stratified), newdata rows and states."""

        dims = {"strata": len(self.strata)} if self.strata else {}
        dims["data"] = int(self.pstate.shape[1])
        dims["states"] = len(self.states)
        return dims

    def subset(
        self,
        *,
        strata: Sequence[int | str] | None = None,
        data: Sequence[int] | None = None,
        states: Sequence[int | str] | None = None,
    ) -> CoxSurvfitMultiStateResult:
        """Select strata, prediction rows and states by zero-based indices or names.

        Omitted dimensions keep every value. Results retain counts for summaries,
        reports and ``survfit0``; their arrays and count rows are independent.
        Repeated stratum labels receive unique suffixes (``a``, ``a.1``, ...).
        """

        from ._models import _subset_coxms_curves

        return _subset_coxms_curves(self, strata=strata, data=data, states=states)


@dataclass(frozen=True)
class SummarySurvfitCoxmsResult:
    """R's ``summary.survfitms`` of a :class:`CoxSurvfitMultiStateResult`: the curves at
    their event times (or at ``times``), ``pstate``/``cumhaz`` arrays of shape (time,
    newdata row, state/transition), and ``survmean2``'s table (one row per stratum,
    newdata row and state, the stratum varying fastest)."""

    time: list[float]
    n_risk: list[list[float]]
    n_event: list[list[float]]
    n_censor: list[list[float]]
    n_transition: list[list[float]] | None
    pstate: NDArray[np.float64] = field(repr=False, compare=False)
    cumhaz: NDArray[np.float64] | None = field(repr=False, compare=False)
    strata: list[str] | None
    table: NamedMatrix
    rmean_endtime: list[float] | None
    states: list[str]
    # Per-row values; a Surv or Surv2 column stays one object.
    newdata: dict[str, Any] | None = field(repr=False)
    start_time: float | None = None
    strata_levels: list[str] | None = None


@dataclass(frozen=True)
class SummarySurvfitResult:
    """R's ``summary.survfit``: the fit at its event times or at ``times``, plus the table."""

    time: list[float]
    n_risk: list[float] | list[list[float]]
    n_event: list[float] | list[list[float]]
    n_censor: list[float] | list[list[float]]
    surv: list[float] | list[list[float]] | None
    cumhaz: list[float] | list[list[float]]
    strata: list[str] | None
    table: NamedMatrix
    n: list[int]
    n_enter: list[float] | list[list[float]] | None = None
    std_err: list[float] | list[list[float]] | None = None
    std_chaz: list[float] | list[list[float]] | None = None
    lower: list[float] | list[list[float]] | None = None
    upper: list[float] | list[list[float]] | None = None
    rmean_endtime: list[float] | None = None
    conf_int: float | None = None
    conf_type: str | None = None
    pstate: list[list[float]] | None = None
    states: list[str] | None = None
    n_transition: list[list[float]] | None = None
    type: str | None = None
    start_time: float | None = None
    strata_levels: list[str] | None = None


@dataclass(frozen=True)
class NamedMatrix:
    """An R matrix with dimnames: ``summary(fit)$table``, ``fit$transitions``, a
    multi-state fit's ``cmap``."""

    rownames: list[str] | None
    colnames: list[str]
    values: list[list[float]] | list[list[int]]


@dataclass(frozen=True)
class ModelPrint:
    """Full-precision model/test tables, statistics and independently formatted text.

    ``tables`` contains ``coefficients`` and, for summaries, optional ``conf_int``
    or ``correlation`` matrices, depending on the model. Diagnostics instead use
    ``tests``, ``test``, ``concordance`` or ``counts``; ``primary_table`` selects the
    table converted by ``as_data_frame``, with its row names under ``row_label``.
    ``statistics`` holds the numerical footer fields. Neither constructing a report
    nor converting it to a string writes to stdout. Original R calls are omitted.
    """

    tables: dict[str, NamedMatrix]
    statistics: dict[str, Any]
    digits: int
    lines: list[str]
    primary_table: str = "coefficients"
    row_label: str = "term"

    def __str__(self) -> str:
        return "\n".join(self.lines) + "\n"


@dataclass(frozen=True)
class YatesPrint(ModelPrint):
    """A marginal-means report with typed level columns and numeric test tables.

    ``as_data_frame`` returns independent ``estimates`` columns, without the
    blank padding used to align estimates and tests in the displayed report.
    """

    estimates: dict[str, list[Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ResponsePrint:
    """Response labels and formatted text, with independent numeric source columns."""

    data: dict[str, list[Any]]
    labels: list[str]
    lines: list[str]
    displayed: int

    def __str__(self) -> str:
        return "\n".join(self.lines) + "\n"


@dataclass(frozen=True)
class RatetablePrint:
    """Full-precision rates in column-major order plus bounded array display.

    ``max_print`` limits text only. ``rates`` retains every cell, and
    ``as_data_frame`` expands dimension labels in R's first-index-fastest order.
    """

    dims: list[int]
    dimid: list[str]
    dimnames: list[list[str]]
    rates: list[float]
    digits: int
    lines: list[str]
    displayed: int

    def __str__(self) -> str:
        return "\n".join(self.lines) + "\n"


@dataclass(frozen=True)
class QuantileSurvfitResult:
    """``quantile.survfit``: rows are curves, columns ``probs``; the limits when requested."""

    probs: list[float]
    quantile: list[list[float]]
    strata: list[str] | None = None
    lower: list[list[float]] | None = None
    upper: list[list[float]] | None = None


@dataclass(frozen=True)
class ResidualsSurvfitResult:
    """``residuals.survfit``: ``resid[row][time]``, or ``resid[row][column][time]`` for a
    multi-state curve where ``columns`` are the states (or the transitions of ``cumhaz``).

    ``id`` labels the rows (subjects when collapsed, observations otherwise) and ``curve`` is
    the 1-based curve each row belongs to (``None`` for a single curve).
    """

    resid: list[Any]
    time: list[float]
    id: list[Any]
    curve: list[int | float] | None = None
    columns: list[str] | None = None
    column_name: str | None = None
    id_name: str | None = None


@dataclass(frozen=True)
class SurvdiffResult:
    """R's ``survdiff`` object.

    ``obs`` and ``exp`` are per group, or ``groups x strata`` matrices when multiple strata
    have observations. ``var`` is the ``groups x groups`` variance of ``obs - exp``. The
    one-sample test (an ``offset()`` of expected survival) has a single group.
    """

    n: list[int]
    obs: list[Any]
    exp: list[Any]
    var: list[list[float]]
    chisq: float
    pvalue: float
    df: int
    groups: list[str]
    strata: dict[str, int] | None = None
    na_action: NaAction | None = None


SurvfitConfidenceIntervalResult = _core.ConfidenceBands


@dataclass(frozen=True)
class SurvcheckProblem:
    """Rows and subjects of one kind of data problem (R's ``overlap``, ``gap``, ``jump``,
    ``teleport``): 1-based row numbers of the data given to ``survcheck`` (after ``subset``,
    before ``na.action``) as R reports them, and the distinct subject identifiers involved.
    """

    row: list[int]
    id: list[Any]


@dataclass(frozen=True)
class SurvcheckResult:
    """R's ``survcheck`` object."""

    states: list[str]
    transitions: _core.SurvCheckTransitions
    events: _core.SurvCheckEvents | None
    flag: _core.SurvCheckFlags
    istate: list[str]
    n_id: int
    n_observations: int
    n_transitions: int
    overlap: SurvcheckProblem | None
    gap: SurvcheckProblem | None
    jump: SurvcheckProblem | None
    teleport: SurvcheckProblem | None
    y: Surv
    id: list[Any]
    na_action: list[int] | None

    @property
    def n(self) -> dict[str, int]:
        """R's ``fit$n``: ``c(id=, observations=, transitions=)``."""

        return {
            "id": self.n_id,
            "observations": self.n_observations,
            "transitions": self.n_transitions,
        }


@dataclass(frozen=True)
class BrierResult:
    """R's ``brier`` list; ``p0``, ``phat`` and ``eff_n`` are filled in with ``detail=True``.

    ``phat[i][j]`` is the model's predicted probability of an event by ``times[i]`` for subject
    ``j`` (R's ``ntime`` by ``n`` matrix).  Components can also be read by their R names,
    ``result["eff.n"]``, as R's ``fit[["eff.n"]]`` does.
    """

    rsquared: list[float]
    brier: list[float]
    times: list[float]
    p0: list[float] | None = None
    phat: list[list[float]] | None = None
    eff_n: list[float] | None = None

    def __getitem__(self, name: str) -> Any:
        attribute = name.replace(".", "_")
        if attribute not in {"rsquared", "brier", "times", "p0", "phat", "eff_n"}:
            raise KeyError(name)
        return getattr(self, attribute)


@dataclass(frozen=True)
class StatefigResult:
    """R's ``statefig`` value: the box centres it returns invisibly (``positions``, one
    ``(x, y)`` pair per state, ``states`` being R's row names) and the arrows it draws.
    """

    states: list[str]
    positions: list[tuple[float, float]]
    arrows: list[_core.StateFigArrow]


@dataclass(frozen=True)
class YatesResult:
    """R's ``yates`` object (population marginal means).

    ``estimate`` is R's data frame: one column per tested variable listing its levels, then
    ``pmm`` and ``std`` (``pmm`` is NaN for a level the fit cannot estimate).  ``test`` rows
    carry R's row names (``global``, ``1 vs 2``, ...; ``chisq`` NaN and ``df`` None for R's
    NA).  ``cmat`` is the population-averaged design over the coefficient columns
    ``cmat_names`` (empty for a simulated prediction or when no level is estimable).
    ``summary`` holds the simulated curves of ``predict="survival"``: the baseline
    ``survfit`` object with one column of ``surv``, ``cumhaz``, ``std_err``, ``lower`` and
    ``upper`` per level.
    With ``method="sgtt"``, ``sas`` holds the estimable SAS hypothesis matrix,
    with column names in ``sas_names`` and row names in ``sas_row_names``.
    """

    estimate: dict[str, list[Any]]
    test: list[_core.YatesContrast]
    mvar: list[list[float]]
    cmat: list[list[float]]
    cmat_names: list[str]
    summary: CoxSurvfitResult | None = None
    sas: list[list[float]] | None = None
    sas_names: list[str] = field(default_factory=list)
    sas_row_names: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PsplineResult:
    """R's ``pspline`` term: the basis matrix and the attributes ``coxph`` reads from it.

    ``basis`` drops the first column unless ``intercept`` (as R does); ``dmat`` is the
    second-difference penalty matrix (R's ``pparm``) and ``cbase`` the basis centres used by
    R's ``printfun``.  ``theta`` is set for ``method="fixed"``, ``combine`` when it was given.
    """

    basis: list[list[float]]
    knots: list[float]
    nterm: int
    degree: int
    boundary_knots: tuple[float, float]
    intercept: bool
    penalty: bool
    df: int | float
    eps: float
    method: str
    dmat: list[list[float]]
    cbase: list[float]
    theta: float | None = None
    combine: list[int] | None = None

    @property
    def n_cols(self) -> int:
        return len(self.basis[0]) if self.basis else 0
