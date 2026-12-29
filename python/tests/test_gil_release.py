"""The core kernels run without the GIL, and NumPy inputs cross the boundary as lists do.

Each heavy binding converts its arguments while attached and releases the GIL around the
kernel (``py.detach``), so Python threads keep running during a fit and fits on several
threads overlap.  The typed boundary (``FloatVec``/``IntVec``/``FloatMatrix``) reads NumPy
arrays of any layout without a ``.tolist()``, and gives the same fit as nested lists.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from .helpers import setup_survival_import

survival = setup_survival_import()
core = survival.core
population = survival.population
regression = survival.regression
sa = survival.surv_analysis


def _cox_data(n: int, p: int = 2, seed: int = 1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    time_ = rng.exponential(size=n) * np.exp(-0.3 * x[:, 0])
    status = (rng.uniform(size=n) < 0.7).astype(np.int32)
    return time_, status, x


def _python_steps_during(call: Callable[[], object]) -> tuple[int, float]:
    """How many loop steps a Python thread completes while ``call`` runs, and its duration.

    A binding that holds the GIL for its kernel blocks the thread for the whole call; one
    that detaches lets it run throughout.
    """

    steps = 0
    running = threading.Event()
    done = threading.Event()

    def spin() -> None:
        nonlocal steps
        running.set()
        while not done.is_set():
            steps += 1

    spinner = threading.Thread(target=spin)
    spinner.start()
    running.wait()
    try:
        before = steps
        started = time.perf_counter()
        call()
        return steps - before, time.perf_counter() - started
    finally:
        done.set()
        spinner.join()


def _assert_detaches(call: Callable[[], object]) -> None:
    best_share = 0.0
    elapsed = 0.0
    for _ in range(3):
        idle_steps, idle_time = _python_steps_during(lambda: time.sleep(0.02))
        steps, elapsed = _python_steps_during(call)
        share = (steps / elapsed) / (idle_steps / idle_time)
        best_share = max(best_share, share)
        if share > 0.1:
            return
    assert best_share > 0.1, (
        f"the thread ran for at most {best_share:.1%} across three measurements "
        f"(last call: {elapsed:.3f} s)"
    )


def test_survobrien_releases_the_gil():
    n = 1800
    times = np.arange(n, dtype=float)
    events = np.ones(n, dtype=np.int32)
    columns = [np.sin(times), np.cos(times)]
    _assert_detaches(lambda: survival.kernels.survobrien(times, events, columns))


def test_confidence_bands_release_the_gil():
    probabilities = np.full(2_000_000, 0.5)
    standard_errors = np.full(len(probabilities), 0.1)
    _assert_detaches(
        lambda: survival.kernels.survfit_confint(
            probabilities, standard_errors, conf_type="log-log"
        )
    )


def test_penalty_controller_releases_the_gil():
    events = np.arange(2_000_000, dtype=float) % 19
    controller = regression.PenaltyController("gamma", theta=0.4)
    old = controller.initial()
    _assert_detaches(lambda: controller.step(old, 1, loglik=-100, events_by_group=events))


def test_grouped_sum_releases_the_gil():
    values = np.ones((1_000_000, 8))
    groups = np.arange(len(values), dtype=np.int32) % 1000
    _assert_detaches(lambda: core.grouped_sum(values, groups, squares=True))


def test_aggregate_multistate_numpy_input_releases_the_gil():
    values = np.random.default_rng(44).uniform(size=(20, 150_000, 3))
    _assert_detaches(lambda: survival.kernels.aggregate_survfit(pstate=values, fun="median"))


def test_grouped_term_predictions_release_the_gil():
    time_, status, x = _cox_data(2000, p=16)
    fit = survival.kernels.coxph_fit(time_, status, x)
    newdata = np.ones((400_000, 16))
    groups = np.arange(len(newdata), dtype=np.int32) % 257
    _assert_detaches(lambda: fit.predict_terms(newdata=newdata, se_fit=True, collapse=groups))


def test_cox_detail_releases_the_gil():
    time_, status, x = _cox_data(50_000, p=12)
    fit = survival.kernels.coxph_fit(time_, status, x, iter_max=0)
    _assert_detaches(lambda: survival.kernels.coxph_detail(fit))


def test_rttright_releases_the_gil():
    rng = np.random.default_rng(42)
    times = rng.exponential(size=200_000).tolist()
    status = rng.integers(0, 2, size=len(times)).tolist()
    _assert_detaches(lambda: survival.kernels.rttright(times, status, times=[0.5, 1.0, 2.0]))


def test_aft_constructor_releases_the_gil():
    n = 500_000
    x = np.ones((n, 8))
    times = np.ones(n)
    status = np.ones(n, dtype=np.int32)
    _assert_detaches(lambda: regression.SurvregData(times, status, x))


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="needs four cores to overlap four fits")
def test_cox_fits_on_four_threads_overlap():
    # Stay below the internal Rayon threshold so each fit is single-threaded
    # and the timing ratio measures Python thread overlap rather than Rayon contention.
    time_, status, x = _cox_data(8_000, p=16)
    survival.kernels.coxph_fit(time_, status, x)

    started = time.perf_counter()
    sequential = [survival.kernels.coxph_fit(time_, status, x) for _ in range(4)]
    sequential_time = time.perf_counter() - started

    started = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        threaded = list(pool.map(lambda _: survival.kernels.coxph_fit(time_, status, x), range(4)))
    threaded_time = time.perf_counter() - started

    assert all(fit.coefficients == sequential[0].coefficients for fit in threaded)
    assert threaded_time < 0.75 * sequential_time, (sequential_time, threaded_time)


def test_finegray_preparation_releases_the_gil():
    n = 20000
    times = np.arange(1, n + 1, dtype=float)
    status = np.arange(n, dtype=np.int32) % 3
    strata = np.arange(n, dtype=np.int32) % 100
    _assert_detaches(lambda: regression.finegray_expand(times, status, strata=strata))


def test_logrank_convenience_binding_releases_the_gil():
    time_, status, x = _cox_data(2_000_000)
    group = (x[:, 0] > 0).astype(np.int32)
    _assert_detaches(lambda: survival.kernels.survdiff(time_, status, group))


def test_one_sample_survdiff_releases_the_gil():
    status = np.ones(4_000_000, dtype=np.int32)
    expected = np.linspace(0.1, 0.9, len(status))
    _assert_detaches(lambda: sa.survdiff_one_sample(status, expected, rho=1.5))


def test_survmean_releases_the_gil():
    n = 2_000_000
    time_values = np.arange(1, n + 1, dtype=float)
    fit = survival.kernels.SurvfitKMResult.from_stacked(
        time_values,
        time_values[::-1],
        np.ones(n),
        np.linspace(1.0, 0.0, n),
        [n],
    )
    _assert_detaches(lambda: sa.survmean(fit))


def test_survmean_curves_releases_the_gil():
    n = 2_000_000
    times = np.arange(1, n + 1, dtype=float)
    survival_values = np.linspace(1.0, 0.0, n)
    events = np.ones(n)
    _assert_detaches(
        lambda: survival.validation.survmean_curves(
            times, survival_values, times[::-1], events, [n]
        )
    )


def test_rmst_comparison_releases_the_gil():
    times, status, x = _cox_data(600_000)
    groups = (x[:, 0] > 0).astype(np.int32)
    _assert_detaches(lambda: survival.validation.rmst_comparison(times, status, groups, 1.0))


def test_heavy_kernels_release_the_gil():
    time_, status, x = _cox_data(50_000)
    fit = survival.kernels.coxph_fit(time_, status, x)
    design = np.column_stack([np.ones(len(time_)), x])
    survreg_data = regression.SurvregData(time_ + 0.01, status, design)
    weibull = regression.SurvregDistribution("weibull")
    survreg = survival.kernels.survreg_fit(survreg_data, weibull)
    right = core.SurvivalData(time_, status)
    predictor = core.CovariateMatrix(x[:, 0], len(time_), 1)
    group = (x[:, 0] > 0).astype(np.int32)
    aj_time, aj_status, aj_x = _cox_data(1_000)
    states = (aj_status * (1 + (aj_x[:, 1] > 0))).astype(np.int32)
    transition_curve = sa.survfitkm(time_, status, se_fit=False)
    yates_prediction = survival.validation.YatesPrediction(
        np.linspace(0, 2, 1024), np.linspace(0, 1, 1024), 2.0
    )

    calls = {
        "YatesPrediction.predict": lambda: yates_prediction.predict(np.linspace(-1, 1, 4096)),
        "coxph_fit": lambda: survival.kernels.coxph_fit(time_, status, x),
        "coxph_fit_raw": lambda: regression.coxph_fit_raw(time_, status, x, resid=False),
        "CoxPHFit.dfbeta": lambda: fit.dfbeta(),
        "CoxPHFit.survfit": lambda: fit.survfit(x[:5]),
        "coxsurv_fit": lambda: survival.kernels.coxsurv_fit(
            np.column_stack([time_, status]),
            x,
            np.ones(len(time_)),
            np.ones(len(time_)),
            group,
            2,
            x[:5],
            np.ones(5),
            varmat=np.eye(2),
        ),
        "CoxPHFit.predict_survival_at": lambda: fit.predict_survival_at(np.linspace(0.0, 3.0, 128)),
        "CoxPHFit.brier": lambda: fit.brier(time_, status, np.linspace(0.1, 3.0, 128)),
        "cox_zph": lambda: survival.kernels.cox_zph(fit),
        "cox_zph_smooth": lambda: regression.cox_zph_smooth(time_, x, [1.0, 1.0]),
        "survreg_fit": lambda: survival.kernels.survreg_fit(survreg_data, weibull),
        "survpenal_fit": lambda: survival.kernels.survpenal_fit(
            survreg_data,
            weibull,
            [regression.CoxPenalty.ridge(theta=1)],
            [[1, 2]],
        ),
        "survreg_fit_raw": lambda: regression.survreg_fit_raw(
            survreg_data, regression.SurvregDistribution("gaussian")
        ),
        "survpenal_fit_raw": lambda: regression.survpenal_fit_raw(
            survreg_data,
            regression.SurvregDistribution("gaussian"),
            [regression.CoxPenalty.ridge(theta=1)],
            [[1, 2]],
        ),
        "SurvregFit.predict": lambda: survreg.predict(design, "quantile", se_fit=True),
        "SurvregFit.residuals": lambda: survreg.residuals("dfbeta"),
        "concordancefit": lambda: survival.kernels.concordancefit(right, predictor),
        "survdiff": lambda: survival.kernels.survdiff(time_, status, group),
        "survfitaj": lambda: sa.survfitaj(aj_time, states, ["censor", "a", "b"]),
        "survfit_matrix": lambda: sa.survfit_matrix(
            [[transition_curve], [transition_curve]], [0, 1], [1, 2], ["a", "b", "c"]
        ),
    }
    for name, call in calls.items():
        try:
            _assert_detaches(call)
        except AssertionError as err:
            pytest.fail(f"{name}: {err}")


def test_numpy_and_list_inputs_give_identical_cox_fits():
    time_, status, x = _cox_data(200, p=3)
    strata = (x[:, 2] > 0).astype(np.int64)
    weights = 0.5 + np.arange(200) % 3 / 2
    from_numpy = survival.kernels.coxph_fit(
        time_, status, np.asfortranarray(x), strata=strata, weights=weights
    )
    from_lists = survival.kernels.coxph_fit(
        time_.tolist(),
        status.tolist(),
        x.tolist(),
        strata=strata.tolist(),
        weights=weights.tolist(),
    )
    assert from_numpy.coefficients == from_lists.coefficients
    assert from_numpy.var == from_lists.var
    assert from_numpy.loglik == from_lists.loglik
    assert from_numpy.x == x.tolist()


def test_yates_sgtt_releases_the_gil():
    index = np.arange(200_000)
    a, b = index % 2, (index // 2) % 2
    x = np.column_stack(
        [
            np.ones(len(index)),
            a,
            1 - a,
            b,
            1 - b,
            a * b,
            (1 - a) * b,
            a * (1 - b),
            (1 - a) * (1 - b),
        ]
    )
    _assert_detaches(
        lambda: survival.validation.yates_sgtt(
            x,
            [0, 1, 1, 2, 2, 3, 3, 3, 3],
            [[3], [3], []],
            [2, 3, 4, 5],
            np.eye(4),
            [0, 1, 2, 3],
            [(1, "a")],
        )
    )


def test_rate_matching_releases_the_gil():
    labels = [f"group{i:04d}" for i in range(1024)]
    table = population.RateTable([1024], ["group"], [labels], [None], [1], [0.01] * 1024)
    observations = [labels[i % 1024] for i in range(500_000)]
    _assert_detaches(lambda: survival.kernels.match_ratetable(table, ["group"], [observations]))


@pytest.mark.parametrize("layout", ["fortran", "strided"])
def test_numpy_and_list_inputs_give_identical_survreg_fits(layout):
    time_, status, x = _cox_data(200)
    design = np.column_stack([np.ones(200), x])
    if layout == "fortran":
        array = np.asfortranarray(design)
    else:
        array = np.column_stack([design, x])[:, :3]
    assert not array.flags.c_contiguous
    weibull = regression.SurvregDistribution("weibull")
    from_numpy = survival.kernels.survreg_fit(
        regression.SurvregData(time_ + 0.01, status, array), weibull
    )
    from_lists = survival.kernels.survreg_fit(
        regression.SurvregData((time_ + 0.01).tolist(), status.tolist(), design.tolist()),
        weibull,
    )
    assert from_numpy.coefficients == from_lists.coefficients
    assert from_numpy.variance_matrix == from_lists.variance_matrix
    assert from_numpy.covariates == design.tolist()
    assert regression.SurvregData(time_, status, array).covariates == design.tolist()

    new = array[:7]
    for kind in ("response", "quantile", "terms"):
        numpy_pred = from_numpy.predict(new, kind, se_fit=True)
        list_pred = from_lists.predict(new.tolist(), kind, se_fit=True)
        assert numpy_pred.fit == list_pred.fit
        assert numpy_pred.se_fit == list_pred.se_fit
    assert from_numpy.predict(np.empty((0, 3)), "lp").fit == []
    assert from_numpy.predict([], "lp").fit == []
    with pytest.raises(ValueError, match="newdata must be 2 x 3, got 2 x 2"):
        from_numpy.predict(x[:2])


def test_numpy_and_list_inputs_give_identical_pyears():
    n = 300
    rng = np.random.default_rng(3)
    stop = rng.uniform(30, 3650, size=n)
    event = (rng.uniform(size=n) < 0.3).astype(float)
    group = 1.0 + (rng.uniform(size=n) < 0.5)
    age = rng.uniform(40, 70, size=n) * 365.25
    year = rng.uniform(10957, 12949, size=n)
    us = survival.kernels.survexp_us()
    positions = np.array(
        survival.kernels.match_ratetable(us, ["age", "sex", "year"], [age, group, year]).r
    )
    kwargs = {"factors": [1], "dims": [2], "cuts": [[]], "ratetable": us, "scale": 365.25}
    from_numpy = survival.kernels.pyears(
        stop,
        event=event,
        categories_data=group[:, None],
        ratetable_positions=np.asfortranarray(positions),
        **kwargs,
    )
    from_lists = survival.kernels.pyears(
        stop.tolist(),
        event=event.tolist(),
        categories_data=[[g] for g in group.tolist()],
        ratetable_positions=positions.tolist(),
        **kwargs,
    )
    assert from_numpy.pyears == from_lists.pyears
    assert from_numpy.expected == from_lists.expected


def test_pyears_reads_an_empty_categories_matrix_as_no_categories():
    stop = [365.25, 1826.25, 730.5]
    without = survival.kernels.pyears(stop, event=[1.0, 0.0, 1.0])
    for empty in ([], np.empty((0, 0)), np.empty((3, 0))):
        result = survival.kernels.pyears(stop, event=[1.0, 0.0, 1.0], categories_data=empty)
        assert result.pyears == without.pyears
        assert result.event == without.event


def test_ragged_nested_lists_are_rejected_at_the_boundary():
    with pytest.raises(ValueError, match="row 1 length mismatch"):
        survival.kernels.aggregate_survfit(surv=[[0.9, 0.8], [0.7]])


def test_matrix_conversion_does_not_repeat_custom_float_coercion():
    class Number:
        calls = 0

        def __float__(self):
            self.calls += 1
            return 1.0

    value = Number()
    with pytest.raises(TypeError, match="a float matrix"):
        regression.SurvregData([1.0, 2.0], [1, 0], [[value, 1.0], ["invalid", 2.0]])
    assert value.calls == 1
    value.calls = 0
    data = regression.SurvregData([1.0, 2.0], [1, 0], [[value, 2.0], [3.0, 4.0]])
    assert data.covariates == [[1.0, 2.0], [3.0, 4.0]]
    assert value.calls == 1


def test_matrix_conversion_preserves_custom_row_iteration():
    class Row(list):
        def __iter__(self):
            return iter([3.0, 4.0])

    data = regression.SurvregData([1.0, 2.0], [1, 0], [[1.0, 2.0], Row([9.0, 8.0])])
    assert data.covariates == [[1.0, 2.0], [3.0, 4.0]]


def test_numpy_and_list_inputs_give_identical_concordance():
    time_, status, x = _cox_data(300)
    right = core.SurvivalData(time_, status)
    predictor = core.CovariateMatrix(x[:, 0], 300, 1)
    strata = (x[:, 1] > 0).astype(np.int32)
    from_numpy = survival.kernels.concordancefit(right, predictor, strata=strata, influence=1)
    from_lists = survival.kernels.concordancefit(
        right, predictor, strata=strata.tolist(), influence=1
    )
    assert from_numpy.concordance == from_lists.concordance
    assert from_numpy.count_strata == from_lists.count_strata
    assert from_numpy.var == from_lists.var
    assert from_numpy.dfbeta == from_lists.dfbeta


def test_prepared_expected_survival_releases_the_gil():
    n = 20000
    grid = np.arange(1, 301, dtype=float)
    _assert_detaches(
        lambda: population.survexp_cox_prepared(
            grid,
            grid / 300,
            [len(grid)],
            np.linspace(0.5, 2, n),
            np.zeros(n, dtype=np.int32),
            np.arange(n, dtype=np.int32) % 4,
            np.ones(n),
            method="ederer",
        )
    )
