# Changelog

## Unreleased

### Breaking changes

- Removed the experimental `r/survivalr` R bridge package and the Python/Rust
  `survival.pybridge` / `src/pybridge/` bridge layer; stock CRAN R differential
  fixtures (`test/r/`) and reference generators (`scripts/generate_*_reference.R`)
  remain for verification against R `survival`.
- Removed legacy 2.x pickle class-rename shims (`_renamed_classes`) and
  bridge-only private hooks (`_EvaluatedModelFrame`, `_RSubset`, `_RDesignMatrix`,
  `_Timeline`, `_totimeline`, `_frailty_encoding`, `_survcheck_codes`,
  `_penalty_control`, `_parms_null` on Python d/p/q/rsurvreg).

### Added

- Generated `.pyi` type stubs for all seven core Python domain modules
  (`core.pyi`, `data_prep.pyi`, `interval.pyi`, `population.pyi`,
  `regression.pyi`, `surv_analysis.pyi`, `validation.pyi`) via
  `scripts/generate_binding_manifest.py`, and removed the catch-all
  `__getattr__` fallback from `python/survival/__init__.pyi`.
- Formula terms accept R's trigonometric and hyperbolic functions: `sin()`,
  `cos()`, `tan()`, `asin()`, `acos()`, `atan()`, `atan2()`, `sinh()`, `cosh()`,
  `tanh()`, `asinh()`, `acosh()` and `atanh()`.
- Formulas accept R's constant `pi`, in terms such as `sin(2 * pi * month / 12)` and
  in responses. A data column named `pi` still takes precedence.

### Performance

- Switched `royston` Python bindings to zero-copy NumPy extraction and GIL
  release.
- Rewrote `strata` with O(n) zero-heap flat-table paths, NumPy integer-array
  extraction, GIL release, and lazy `StrataFactor.labels` / contiguous NumPy
  codes for single-column numeric strata in `survfit` and `survdiff`.
- Optimized `survfitkm` and internal sorting with branchless packed `u64`
  total-order keys (raising the parallel sort threshold to 16,384), copy-on-write
  `aeqSurv`, zero-allocation unweighted right-censored sweeps, single-curve move
  assembly, and elimination of redundant validation.
- Optimized `concordancefit` with zero-copy response/stratum borrowing, O(n)
  `timewt="n"` extraction from the sweep order, zero-allocation single-predictor
  variance, and Rayon parallelization across strata and predictors.
- Parallelized `survreg` built-in likelihood/Gram sweeps, `pyears1` tabulations,
  `aareg_fit` retained-time moments, and `aeq_surv` / concordance tie sorts with
  deterministic chunk reduction; collapsed Efron tie steps in `cox_zph` to
  O(d + p²) and vectorized `summary_aareg`.
- Added direct Rust Python-list assembly (`FineGrayOutput._build_lists`) with
  bit-exact `PyFloat` sharing and covariate gathering, eliminating intermediate
  NumPy copies and Python row loops in `finegray`.
- Made `internal::simd::variance` zero-allocation, improved row-major cache
  locality in `standardize_row_major_matrix` and Cholesky solvers, eliminated
  redundant copies in `CoxphModel` / `martingale_residuals`, skipped unused NA
  scans in `predict(..., na_action="na.pass")`, and streamlined `Surv` status
  and origin handling.

## 2.1.0

### Breaking changes

**2.1.0 is a breaking minor release.** It removes public Python and Rust APIs
from 2.0.0 and changes the names and contents of some model results. Applications
that rely on the 2.0.0 contract can pin `survival==2.0.0` in Python or
`survival = "=2.0.0"` in Cargo until they migrate. The
[migration guide](docs/migration-2.1.md) lists the affected APIs and their replacements.
Numerical corrections are described under Fixed below.

### Added

- A response may be a `Surv` or `Surv2` object stored in the data, R's `y ~ x`
  idiom (`d$y <- Surv(time, status); coxph(y ~ age, d)`). It works in Python and in
  the R bridge, with survival's `Surv` matrices or survivalr's `Surv` as columns. Every
  formula fitter and data-preparation function reads it as R's model frame does;
  `survSplit` and `survcondense` store their result under the response's name.
  A survival-object column of `newdata` is kept whole through Cox curves, their
  subsets and `summary(data.frame = TRUE)`, as one `Surv` or `Surv2` column.
- Typed Rust multistate Cox fitting and curve APIs, available without Python,
  with named results and validation of mutable input fields.
- Spline and polynomial formula terms accept composed numeric inputs, including
  `ns(log(age), df=3)` and `poly(age / 10, 2)`. Fitted bases retain their knots
  and coefficients for prediction, with expressions evaluated before row selection.
- `coxph`, `survreg`, `survfit`, `survdiff`, `concordance`, `aareg` and `survcheck`
  read `survival::strata(...)`, `survival::cluster(...)`, `survival::pspline(...)`,
  `survival::tt(...)`, `survival::ridge(...)` and the `survival::frailty*` terms as
  the specials, as R's `removeDoubleColonSurv()` does: the fit is the unprefixed
  formula's, and stores that formula.
- Formulas accept namespaced calls such as `splines::ns(age, df = 2)`,
  `stats::poly(age, 2)`, `survival::nsk(age, df = 3)` and `base::log(age)`, which
  evaluate as the unqualified functions and keep the call as written in their
  names (`splines::ns(age, df = 2)1`), as R's model frame does.
- Penalty terms evaluate expression arguments as R's model frame does:
  `pspline(log(age))`, `ridge(age, I(age^2))` and `frailty(factor(inst))` fit as
  the same terms on precomputed columns, before row selection and with their
  missing values, in fits, predictions and model matrices. Coefficients carry R's
  deparsed names (`ps(log(age))3`, `ridge(I(age^2))`), and ridge's matrix columns
  follow `cbind()`'s names. Backquoted column names still read the column.
- `summary_survfit(..., data_frame=True)` supports ordinary and multi-state Cox
  curves, with requested-time selection and new-data columns.
- `survival.datasets.load_uspop2()` provides R's complete US population
  projections, with all age, sex and year labels, owned NumPy count arrays and
  copy/pickle support. Rust exposes the same data through `population::uspop2`.
- `survival.datasets` has generated type declarations, and stock-R checks cover
  the complete exported namespace and dataset inventory.
- `survival.kernels` has generated type declarations for its native functions and
  result classes, sharing the extension's signatures.
- R's first-argument names are accepted as keywords: `predict`, `coef`, `vcov`,
  `fitted`, `residuals`, `confint`, `logLik`, `nobs` and `summary` take
  `object=`, `coxph_detail` takes `object=`, `is_surv` takes `x=`, and
  `survfit` and `survdiff` take `formula=`.
- `survreg_control()` reads like R's control list: `control["iter.max"]`,
  `control["rel.tolerance"]`, ... (`SurvregControlResult`).
- `CoxPHFit.brier(time, status, times, ...)` returns the Brier scores of a Cox
  fit's own survival predictions without storing them; its `phat` is empty.
- Native classes report `survival._survival` as their module, and the kernel
  results `SurvDiffResult`, `SurvExpResult`, `PyearsResult` and `RateTable`
  (including `survexp_us()`) pickle and copy.
- `coef`, `vcov`, `concat_surv` and `model_summary` have precise return types.
- `PsplineBasis.to_arrays()` returns the basis matrix and knots as NumPy arrays.
- `CoxSurvfitResult.to_arrays()` returns the time grid and the `surv`, `cumhaz`,
  `std_err`, `std_chaz`, `lower` and `upper` curves as independent NumPy arrays,
  without building the fields' nested lists.

### Performance

- `survfit` on a Cox fit stores its curve matrices as arrays and builds a field's
  nested lists on first read; summaries, prints, quantiles, `survfit0`, subsets,
  aggregates, data frames and plot data read the arrays. `survfit(coxph,
  newdata=)` is 3-3.6x faster, 50 ms instead of 182 ms for 1,000 new rows at 10^4
  observations. The fields read as the same lists as before, and lists that have
  been read keep carrying in-place edits through every reader, pickle and copy;
  only `vars(fit)` now shows the stored arrays in a private wrapper.
- Formula calls on list columns, as the bundled datasets and the `survSplit`,
  `finegray` and `tmerge` results hold them, classify each column from its
  distinct value types: `coxph` on 100,000 list rows is 1.6x faster and `survreg`
  1.4x, approaching DataFrame input. Results are unchanged.
- `finegray` builds its weighted rows in bulk (1.4x faster at 10,000 subjects),
  and a counting-process `Surv` checks backward intervals with NumPy, so the
  follow-up `coxph` on 2 million `finegray` rows is 1.3x faster. The `tt()`
  risk-set expansion is built the same way; `pspline()` is 2.7x faster at 100,000
  rows, and `pspline()` formula terms read the native basis as an array.
- Small stratified Kaplan–Meier fits prepare curves sequentially, avoiding
  thread-dispatch overhead while larger fits retain parallel preparation.
- Rate-table matching checks string columns, and the model frame checks label
  columns, once per distinct value type; `survexp` and `pyears` with a date rate
  variable are 5-10% faster at 100,000 rows.
- Concordance is 3-5x faster at 10^4 to 10^6 rows with bitwise-identical
  results. This covers `concordance`, `concordancefit` and the concordance that
  every `coxph` fit reports; with the Cox fit changes below, `coxph` itself is
  1.8-2.8x faster. The risk-set and death trees share one array with
  fused walks, the final influence walks run once per tree node, predictors are
  ranked by one keyed sort, and rows are ordered by packed integer keys.
- Cox fits sort rows by packed total-order time keys, centre and scale
  covariates in row-major passes, and skip the tied-death sums that Breslow
  fits and single-death times never read. `coxph.fit` is 1.3-2.1x faster at
  10^6 rows with bitwise-identical results.
- Tied deaths add Efron's information in O(d + p²) per event time instead of
  R's O(d p²) loop over the d deaths, in ordinary Cox fits and in penalized fits
  without a sparse frailty, whose Breslow ties also looped over every death.
  Log-likelihoods and scores are unchanged bit for bit; information entries agree
  with the per-death sums to about 1e-15 of their second moments, coefficients to
  about 1e-13 and variances to about 1e-14 (2e-11 for ill-conditioned pspline
  information). With about 40 deaths per event time, a ten-covariate Efron `coxph`
  is 1.2x faster and pspline fits 1.3-1.4x.
- Right-censored Breslow and Efron fits with eight or more covariates build their
  information from two weighted Gram matrices, `X' diag(w) X` for each subject's
  hazard-weighted risk and the outer products of the death-time means, instead of
  R's running second-moment sums, which cost `p^2` per subject and per death time.
  At 10^5 rows `coxph.fit` is 1.1-2.2x faster for 10 to 50 covariates with
  continuous times and 1.5-3.8x with tied ones. Penalized fits without a sparse
  frailty do the same, so a pspline term (about 11 basis columns) makes `coxph`
  1.7-2x faster at 10^5 rows. Counting-process fits, penalized ones included,
  weight each `(start, stop]` row by a difference of double-double prefix sums
  over the death times: they are 1.1-1.5x faster for 12 to 32 covariates at
  2 x 10^5 rows, and a pspline fit on 1.6 x 10^5 rows 1.3x. Log-likelihoods and scores are unchanged bit for
  bit; the information agrees to about 1e-15 of its second moments, and fits
  whose sums overflow keep R's sweep.
- Robust and cluster variances, counting-process martingale residuals, and
  score, dfbeta and Schoenfeld residuals reuse the fit's row order and dense
  cluster ids instead of re-sorting and regrouping rows. `cox.zph` buckets
  deaths by stratum, so its cost no longer grows with strata × deaths: it is
  about 18x faster with 20,000 strata at 10^5 rows. `coxph_detail`, `cox_zph`,
  `residuals` and `fit$x` no longer copy engine results row by row in Python
  (`coxph_detail` about 4.5x faster).
- Formula fits on filtered, sliced or string-indexed data frames read row
  labels without per-value formatting, which makes `coxph`, `survreg` and
  `survfit` up to 4x faster on such frames. `coxph` with `tt()` terms expands
  into an array design without row names and is about 2.4x faster. Model frames
  count rows and missing responses without copying columns, and `survSplit`,
  `tmerge` and `survcondense` select rows through storage, not value by value
  (1.3-2x faster).
- `survreg` fits with eight or more covariates build the covariate block of
  their information, robust squared scores and starting values from weighted Gram
  products: 1.1-1.35x faster for 20 to 50 covariates at 10^5 rows. Log-likelihoods
  and scores are unchanged bit for bit; variances agree to about 1e-12.
- `survreg` is 1.4-1.6x faster with bitwise-identical results. Each built-in
  family's likelihood sweep is compiled separately, each stratum's scale and
  its logarithm are computed once per evaluation, the robust and cluster
  sandwich is built without materializing dfbeta rows, the response reaches
  the native fit as NumPy arrays, and labels are encoded in one pass.
- Penalized Cox fits stream their data in risk-set order with vectorized inner
  loops, skip Efron second moments that are multiplied by zero, and set up
  ridge, pspline and frailty terms without per-element Python loops: pspline
  fits are 1.9-2.7x and ridge fits 1.3x faster, with identical results.
  Frailty fits apply Efron's tie correction once per tie set instead of once
  per death, which makes tied frailty fits 3x faster at 10^5 rows and 12x
  faster at 10^6. Their results change at rounding level, by about as much as
  reordering the input rows changes them (up to 1e-9 relative).
- Clustered Kaplan-Meier robust variances keep running sums over the clusters
  instead of updating every cluster at every event time: O(n + t + c log n) per
  curve instead of O(t c), which makes clustered `survfit` 5-8x faster at 10^5
  to 10^6 rows. Results agree with the dense calculation to about 1e-11
  relative, and exactly where the curve reaches zero; fits with few clusters or
  one dominant cluster, counting-process data and influence requests keep the
  dense loop.
- Stratified Kaplan-Meier and Aalen-Johansen curves are fitted in parallel, the
  multi-state influence update shares one pass over the clusters, integer ids and
  clusters are numbered through tables, and `survfit` checks its inputs and passes
  integer labels without Python loops: clustered multi-state curves are 3.8-5.2x
  and counting-process multi-state curves with ids 2-4.7x faster at 10^5 to 10^6
  rows, with bitwise-identical results.
  `summary`, `quantile`, `print` and `survfit0` of `survfit.coxph(newdata=)` build
  their curve engines in one native call: requested-time summaries and
  quantiles are 3.5-5.7x faster, full summaries and `survfit0` 1.2-1.9x.
- `survexp` and `pyears` walk subjects through the rate table in parallel blocks
  and convert date rate variables by column: 2.5-3.3x faster at 10^6 rows, with
  bitwise-identical results. `brier` on a Cox fit scores each time's predictions
  as it computes them instead of building the times-by-subjects probability
  matrix (about 7.6 GB at 10^5 subjects), which also makes it 3.7-4.3x faster.
  Cox survival predictions at requested times fill their rows in parallel, and
  `aareg(dfbeta=TRUE)` skips rows outside the risk set (about 2x faster), both with
  bitwise-identical results.
- `interaction(..., drop=TRUE)` builds only observed factor combinations,
  avoiding Cartesian products of unused levels while retaining R's level order.
- Multistate summaries select rows directly from the fitted curve and synthesize
  the initial row only when needed, avoiding copies of the full curve.
- Breslow Cox detail calculations evaluate risk-set moments once per tied death
  time, retaining the weighted per-death hazard variance.
- Survival-summary data frames skip unused restricted-mean and quantile tables.
- Turnbull interval-censored curves store each observation's jump range instead
  of a dense observation-by-jump matrix. EM updates visit only covered jumps,
  preserving the accumulation order and convergence rule.
- `neardate` omits unrelated reference subjects for small query sets, avoiding
  unnecessary allocation and sorting while retaining its full-input path.
- `strata` materializes and factor-codes repeated input columns once per call.

- Stable Cox diagnostics use additive risk sweeps and hazard prefixes when all
  rows enter before follow-up, avoiding repeated tree updates in case-cohort
  fits while retaining protection against cancellation.
- `survreg` formula fits build an owned NumPy design directly, avoiding Python
  row lists while preserving the public representation of retained matrices.
- `concordancefit` passes numeric NumPy predictor matrices directly to the native
  matrix constructor, avoiding nested lists and per-element Python conversions.
  Numeric `concordance` formulas use the same array preparation path.
- `coxph_detail` and `rttright` release the GIL during their native computations.
- `neardate` with integer id arrays passes them to the kernel without per-element
  conversion: 100,000 rows take 9 ms instead of 34 ms (R: 10 ms).
- `yates(..., predict="risk")` and `predict="survival"` evaluate their simulated
  coefficient draws in parallel and fold them into the running moments in draw
  order, so results are bitwise identical. Survival predictions for 10,000 rows
  take 2.4 s instead of 12.5 s, and risk predictions for 100,000 rows take
  0.31 s instead of 0.91 s.
- `royston()` computes Gönen and Heller's concordance in O(n log n) work instead of
  summing all n²/2 pairs: pairs across sorted halves use separated Chebyshev
  expansions of the logistic kernel, saturated pairs count as one and small blocks
  are summed directly, with compensated sums throughout. The result is within a few
  ulps of the exact pair sum and no longer depends on the thread count. 100,000
  rows take 38 ms instead of 1.7 s.
- `yates` builds each level's population design, and the SGTT and estimability
  designs, as float64 arrays that the native kernels read directly, instead of
  lists of row lists that were then copied column by column. Results are bitwise
  identical; population means for 100,000 rows take 40 ms instead of 90 ms.

### Fixed

- The R bridge's `yates`:
  - runs on Cox fits with `pspline()` or `ridge()` terms, aligning their basis
    columns with the coefficients by position as R does, and on fits with ordered
    factors, which keep their polynomial contrasts. All three refused with
    "population design does not match fitted coefficients".
  - runs with `predict = "survival"` for survivalr Cox fits, which failed assigning
    into the immutable Python curve.
  - has R's `print.yates` layout, through the port's report.
- The R bridge's per-stratum Kaplan–Meier curves keep whole level labels when a
  term label holds commas: `survfit(Surv(time, status) ~ strata(sex, ph.ecog))`
  curves are `sex=1, ph.ecog=0` instead of `strata(sex, sex=1, 0`, and
  `factor(sex, levels = c(2, 1))` curves are `2` and `1`.
- R bridge results take R's shapes:
  - `brier(detail = TRUE)` names `phat`'s columns by the rows scored.
  - `concordancefit`'s `cvar` is a vector, and its `dfbeta` is named by cluster.
- The R bridge no longer registers a global `model.frame.formula` method, which
  rewrote every session's `model.frame()` calls, `lm` and `glm` and other packages'
  formulas included; `stats::model.frame()` now behaves as it does with survival
  loaded. The wrappers that build R model frames (`aareg`, `cch`, `finegray`,
  `pyears`, `survexp`, `survobrien`, `survSplit`, `survcheck`, `fromtimeline` and
  `totimeline`) bind survivalr's `Surv()` themselves, as survival does, so they work
  without survivalr attached; survSplit and survcheck read their response with the
  full `Surv()`, as that method had made them. A `Surv` proxy saved by survivalr
  2.1.0 or earlier keeps its methods, which convert it to survival's matrix, and
  `Surv(old)` converts it directly.
- R bridge arguments are matched as R matches them:
  - `coxph` and `survreg` take partial names of their formals and of their control
    options passed through `...`. Examples are `coxph(..., meth = "breslow")`,
    `coxph(..., iter = 2)` (R's `pmatch` against `coxph.control`) and
    `survreg(..., maxit = 1)`.
  - `brier(fit, times = 300)` takes a single time.
  - `concordance(formula, timewt = "n/G")` matches `"n/G2"`, and `concordance`
    ignores arguments its formula method lacks, such as `std.err`.
  - `survfit0(fit, start.time = 0)` ignores extra arguments, as R's
    `survfit0(x, ...)` does.
  - `cox.zph(transform = sqrt)` takes any R function, primitives included. It is
    labelled `deparse(substitute(transform))` as in R, also in Python's `cox_zph`
    for callables other than lambdas.
- `yates(population = "sas")` builds its population per model-frame variable, as R's
  `yates_xmat` does: categorical adjusters take their factorial levels and
  continuous adjusters their whole data-row values, so `I(age / 10)` adjusters no
  longer raise a KeyError, and `cut(age) + age`, `factor(sex) + sex:age` or
  `I(ph.ecog * sex)` beside a tested `factor(ph.ecog)` match R instead of
  re-evaluating one variable from a column another shares. `population =
  "factorial"` refuses a continuous adjuster with R's message.
- `ridge()` reads a factor argument's level codes, as R's `cbind()` does, and
  `pspline()` rejects a factor with R's "'range' not meaningful for factors";
  before, both read the factor's labels.
- `strata(x, na.group = TRUE)` keeps its missing-x stratum when the formula also
  has a transformed variable such as `log(ph.karno)`; the transformed variable's
  evaluation had returned x to the missing-value scan.
- `update()`, `getCall()`, `drop1()`, `add1()` and `step()` work on R bridge Cox and
  survreg fits. A fit records the call that made it, so it can be refit from that
  call. `step()`'s assignments to `fit$formula` and `fit$call` are kept on the R
  side, since the Python fit is immutable. `nobs()` accepts `use.fallback`.
- `summary(coxph, scale =)` multiplies each coefficient by its own element of a
  `scale` vector, recycled as R's `beta * scale` is, in Python and in the R bridge;
  the bridge applied the first element to every coefficient, and Python refused a
  vector.
- The R bridge's `summary(coxph)$waldtest` tests `coef - init`, as R's `wald.test`
  does; it tested `coef`, so fits with `init` (or `iter.max = 0`) reported the wrong
  statistic.
- R bridge results carry R's names and shapes:
  - Cox and survreg residuals are named by model-frame row, with the rows
    `na.exclude` pads named too. Partial residuals have their term columns (also
    with `strata()`) and `attr(, "constant")`.
  - `d/p/qsurvreg` keep the names R's arithmetic gives.
  - `cipoisson` names its rows and limits as R does, and returns NaN with R's
    warning for an Anscombe interval at `k = 0`.
  - `extractAIC` is unnamed.
  - `summary(coxph)$robscore` is a named vector.
  - `df.residual` of a Cox fit is `NULL`.
  - The coefficients of a Cox fit with no events are `NA`.
- A direct `cargo build --features extension-module` links on macOS: `build.rs`
  emits PyO3's extension-module link arguments, which only maturin supplied before.
- Native Python bindings, prepared matrix fitters and direct Cox curves preserve
  NumPy masks as missing values across designs, responses, risks, weights and
  covariance inputs. Ordinary arrays retain their direct conversion path.
- `coxph_detail` reports exactly zero information for a risk set of one subject,
  instead of the rounding left by its moment difference.
- Stratum-centered Cox predictions compute finite weighted means when intermediate
  sums overflow, preserving predictions and standard errors for large covariates.
- `tmerge` applies its update arguments in order, as R's `...` does, so a repeated
  name such as `infect = event(etime1), infect = event(etime2)` (the cgd vignette)
  adds every set of events to one column instead of keeping only the last; Python
  takes them as ordered `(name, operation)` pairs, and `TmergeFrame.tcount_rows`
  keeps R's per-argument `tcount` rows. A character `tdc` is missing (`None`, `NA`
  in R) before its first value instead of the string `"NaN"`.
- The R bridge's `survcheck` tabulates `(start, stop]` transitions without `istate`
  from the states it works out row by row, as R does, instead of placing every row
  in the initial state.
- Aalen–Johansen restricted-mean standard errors integrate retained probability
  influences, including truncation between fitted times and extension beyond the
  final observation. Fits and summaries support infinite time endpoints with R's
  time-in-state and uncertainty conventions.
- The Python package-layout example uses the current `survival.kernels` import.
- Optional ML builds use `chacha20` 0.10.2, fixing the RNG's use of an SSE4.1
  instruction in its SSE2 backend ([upstream fix](https://github.com/RustCrypto/stream-ciphers/pull/580)).
- Concordance formulas retain source columns used by logical or factor responses
  for explicit predictors, weights and clusters, while keeping R's `.` expansion.
- Release wheel smoke tests import the current `survival.r` interface.
- The R bridge reads formula variables that the data lacks from the formula's
  environment, as R's `model.frame` does, so `survfit(Surv(time, status) ~ sex)`
  without `data`, a vector beside a data frame, or variables local to a calling
  function work in `survfit`, `coxph`, `survreg`, `survdiff`, `concordance`,
  `rttright` and `survcondense`.
- Concordance treats positive and negative zero as tied times and predictions,
  preserving event/censor ordering and preventing a panic when ranks are requested.
- Spline formulas accept quoted column names containing spaces.
- Multi-state summary data frames work without confidence bounds.
- The R bridge forwards Cox summary data frames with factor columns and empty
  selections preserved.
- Multi-state Cox frames preserve state labels when prediction-column names
  collide with curve fields; the R bridge retains R's duplicate names.
- `neardate` treats negative and positive zero dates as ties, preserving R's
  first-row (`after`) and last-row (`prior`) tie rules.
- Three R bridge `survfit` lookups follow R:
  - `survfit(coxfit, newdata, id = pid)` reads `pid` from `newdata`, as R's model
    frame does. It failed with "object 'pid' not found", or silently used a
    calling-environment `pid` instead.
  - A selection of two or more strata of a grouped Kaplan–Meier or multi-state fit
    (`fit[1:2]`, `fit[c(1, 3), ]`) keeps the fit that `summary(times =)`, `survfit0`
    and the other whole-fit methods read; they failed with "function requires a
    survfit object", and `summary()` lost the strata.
  - Multi-state `summary(times =)` sorts and deduplicates the times and accumulates
    the event and censoring counts, as `summary.survfitms` does.
- `strata` accepts a shared one-shot iterator in multiple columns, including
  iterators with declared factor levels.

- Cox fits retain covariate and offset origins separately from relative risk
  totals. Large constant coefficients, changing risk-set scales and compensated
  predictor corrections preserve small effects and weighted tie multiplicities.
  Residuals, diagnostics, survival curves, expected counts and cohort predictions
  share the retained scale, including after copying or pickling.
- Cox risk-set fallbacks preserve small late risk sets and avoid overflowing
  exponentials. Kalbfleisch–Prentice curves keep survival increments in log
  scale, and event-free curves avoid evaluating irrelevant extreme risks.
- `survSplit` names, keeps and orders its columns as R's code does. The R bridge
  read `Surv()`'s arguments by position, so `Surv(event = status, time = time)`
  swapped the two names, and named expression arguments after their inner variables
  where R keeps `tstart`, `tstop` and `event`. It refused R's
  `survSplit(data, cut, end =, event =)` form and `Surv2` timelines. A `.`
  right-hand side now keeps the data's own columns (the unsplit response among
  them) when no rows are dropped, and the model frame's columns when `subset` or
  `na.action` drops some. A multi-state status has R's `"censor"` first level.
  `episode` and `added` names pass through `make.names` in Python and R. Python's
  `survSplit(id=)` adds only an id column it creates, as R does; a data column of
  that name stays only when the formula uses it. The bridge splits:
  - a single row
  - `Surv2` subjects with missing or character ids
  - a multi-state status with a state named `"censor"` (merged as R's
    `factor(labels =)` merges it)
  - a one-level factor status

  It checks `cut`, `zero` and `timefix` as R does, and reads `zero` only for
  `(time, status)` data. It is also faster than before, on par with stock R.
  In Python, `timefix` now runs before a `zero` vector becomes the start times,
  `zero = -Inf` is allowed, and `make.names` keeps names that start with a
  non-ASCII letter or number.
- Penalized Cox fits use consistent extreme risks for fitting and post-fit
  calculations; sparse frailty corrections avoid repeated work across tied deaths.
- Dense frailty formulas reject a single observed group consistently with the
  standalone constructor and R, while explicit sparse fits remain supported.
- `neardate` matches numeric and logical identifiers against their R character
  labels, including factor identifiers, distinct `NA`/`NaN` match groups and
  rounded numeric labels.
- The R bridge preserves `neardate`'s missing-identifier results separately from
  unmatched queries, including with a custom `nomatch` value.
- `lvcf` preserves factor levels, and `nostutter` returns a factor with the
  censoring level first, so downstream `Surv` calls retain multi-state events.
- `finegray` accepts a missing case weight under the default `na.pass`. As in R,
  where the weights only scale the expanded rows, it is NA in that subject's rows
  only; Python and the R bridge raised an error.
- The R bridge's `survexp` with a Cox rate table reads a numeric `newdata` column
  for a factor covariate as R does, with R's "is not a factor" warning. It used to
  fail with "contrasts apply only to factors".
- `royston` of a null Cox model gives `R.N` as NA, as R does, where it gave 0; the
  bridge's `D` and `R.D` are NA rather than NaN.
- The R bridge's `survConcordance` keeps R's `na.action` component.
- Raw `coxmart` and `agmart` residuals handle extreme finite risks and weights
  without overflowing or losing later small risk sets. Negative risks and
  positive-weight events with zero risk-set denominators raise errors.
- Aalen summaries restricted to events at time zero retain the valid coefficient
  tests and return undefined (`NaN`) slopes, as R does, instead of dividing by zero.
- `rttright` groups observed strata instead of allocating by the largest label;
  sparse labels, including the maximum Rust `usize`, no longer overflow or cause
  excessive allocation.
- The Rust `coxph_detail` entry point validates modified fitted-model dimensions,
  values and stored row ordering before constructing risk sets.
- The Python lockfile matches the current development and test dependency pins.
- `residuals()` and `predict()` of R bridge multi-state Cox fits return R's
  matrices, with one column per transition (`1:2`, `sexM_1:2`) and R's row names.
  They failed for every type except Schoenfeld residuals.
- The R bridge's `basehaz()` returns R's data frame, with `strata` a factor, so
  `head()` and data-frame code work on it.
- `neardate(nomatch=)` refuses a value that is also a zero-based row of `id2`
  (such as R's `nomatch=0`), which made a match and a non-match look alike.
- Warnings raised under the model generics report the caller's line, not a
  line inside the package.

- `bprobit()`'s inverse link clamps the linear predictor at
  `±qnorm(.Machine$double.eps)`, as R's probit link does.
- `survreg` on identical exact times stops with R's "initial iteration failed
  (use starting estimates?)"; the initial variance is summed with compensation,
  as R's long-double sums give, instead of leaving a degenerate fit.
- `survreg(..., y=True)` stores interval rows with a zero lower bound as the
  left-censored rows that were fitted, as R's `fit$y` does.
- R bridge print methods match R. Cox (ordinary, null, penalized, stratified,
  robust and `clogit`), survreg, survfit, survdiff, cox.zph and concordance
  objects print through the port's R-format reports, under R's call header and
  default digits; they used to print data frames or bare coefficients. `anova()`
  returns R's `anova` data frame (a plain data frame for several survreg fits),
  which prints as R prints it.
- R bridge: `agexact.fit` fits a design without columns, as R does, and leaves
  residuals unnamed for `rownames = NULL`; `survSplit` takes `timefix` and
  `added`, keeps the data's column order for `~ .` and returns a double event.
- Expression terms are labelled with R's deparsed text: `I(age>60)` gives the
  coefficient `I(age > 60)TRUE` and `I(age*1e-3)` gives `I(age * 0.001)`, as in
  R, instead of repeating the formula's spacing.
- A bare `cut()` term in `survfit`, `survdiff` and `survexp` formulas used the
  raw variable, giving one curve per distinct value. `cut()` terms are now R
  factors evaluated before subsetting, and `coxph`/`survreg` accept them.
- Character columns are factors, as in R: a column of digit strings was fitted
  as one numeric covariate. Character levels sort as strings ("10" before "9").
- The R bridge's `Surv()` returns survival's own `Surv` matrix, `identical()` to
  `survival::Surv()`: the same columns, `type`, `states`, `clabel`,
  `inputAttributes` (difftime units, names and labels included), NaN times and
  warnings, and `aeqSurv()` is `identical()` to survival's. A fit's `$y`, the
  response in `$model` and `cch$y` are survival `Surv` matrices too (without R's row
  names or `inputAttributes`), so base R, `saveRDS` and survival's own methods work
  on them without Python. A `Surv` passed straight to `coxph`,
  `survreg(x = matrix)`, `survfit`, `pyears` or a low-level fitter converts at the
  call, one-row responses included; `survreg.fit` keeps the fitter's status codes as
  given. `aeqSurv()` returns untied input unchanged, NaN included, and survSplit's
  and survcheck's own `Surv()` keeps multi-state events. Proxies saved by earlier
  builds still convert and print.
- The bundled data sets keep R's factor levels, so models on `veteran`,
  `colon`, `pbc` and others use R's reference levels and R's multi-state
  examples on `hoel` and `mgus1` run. Factor columns are `survival.r.Factor`
  lists.
- `survSplit`, `tmerge`, `survcondense`, `finegray` and `survobrien` keep factor
  levels; `tmerge` factor `event`/`tdc` arguments give factor columns.
- `summary()` of a Cox fit with a monotone likelihood, `basehaz(centered=FALSE)`
  and frailty standard errors return R's `Inf`/`NaN` instead of raising.
- `royston()` centers a stratified fit's linear predictor within strata.
- `Surv(time, event = status)` matches named arguments first, as R does.
- `predict.survreg` returns the linear predictor, response and terms for a
  stratum the fit did not see, and NA quantiles.
- `ridge(df = ...)` beyond its columns and `cox_zph` with an overlapping
  `assign` raise ordinary errors instead of panicking.
- `tcut()` accepts calendar dates.
- `survdiff`'s strata table keeps a level emptied by missing-value removal.
- `survreg` records the matched distribution name (`"exponential"` for `"exp"`).
- `cch`'s Borgan strata follow the stratum factor's level order.
- R bridge multi-state curves fitted without confidence intervals no longer
  fail on `names()` and `$pstate`.
- Selecting stacked Kaplan-Meier curves with a zero count no longer panics.
- `aareg` centers covariates before forming risk-set moments and decides rank
  with R's column-relative QR rule (`qrtol`): covariates offset by large
  constants keep R's precision, and rescaled covariates such as `age * 1e-6`
  are no longer reported as rank deficient.
- `aareg` fits (start, stop] data whose early risk sets are singular, such as
  R's own `heart ~ transplant` example, instead of raising "risk covariance is
  rank deficient". An aliased covariate takes no step at such a time; the test
  statistics and summary table match R.

### Added

- `xtfrm_surv` and `sort_surv` (R's `xtfrm.Surv` and `sort`), and `Surv` /
  `Surv2` indexing with positions, slices and logical masks.
- `ratetable()`, R's last unported export; a `ratetable(...)` term in a
  `survexp` or `pyears` formula is read as `rmap`.
- `summary_coxph`, `summary_coxph_penal`, `summary_aareg`, `summary_cch` and
  `summary_survreg` are exported from `survival.r`, beside `summary_survfit`.
- Cox and Aalen fit objects print a short repr (formula, coefficients, sizes)
  instead of their engine handle, design and full arrays.
- Formula terms accept R's `factor(levels =, labels =)`, `relevel()`,
  `interaction()`, `ifelse()`, `pmin()`/`pmax()`, `round()`, `signif()`,
  `floor()`, `ceiling()`, `trunc()`, `abs()`, `sign()`, `log(x, base)`,
  `log1p()`, `expm1()`, `log2()`, `log10()`, `as.character()`, `as.integer()`,
  `as.logical()`, `is.na()`, `c()` and `%in%`, in models, curves, tests and
  predictions, with R's argument matching and result types.
- Formula terms accept the bases `ns()`, `bs()`, `poly()` and `nsk()` and
  `scale()`. Knots come from the full data column, as in `model.frame`, and new
  data reuse the fitted basis, as R's `makepredictcall` arranges.
  `survival.core.ns_basis` and `bs_basis` compute R's `ns` and `bs` directly.
- `survival.r.Factor`, R's `factor()`: a list of labels that carries its levels.
- `subset(strata=, states=)` and `dim` on ordinary and multi-state `survfit`
  curves (R's `fit[...]`).
- The package root exports R's remaining survival functions (`brier`,
  `royston`, `ridge`, `frailty*`, `cluster`, `coxph_control`, `survreg_control`,
  `yates_setup`, ...) and generics such as `summary_survfit`; R's low-level
  fitters stay in `survival.r`.
- `summary_survfit(..., data_frame=True)` and `as_data_frame` of a summary return
  R's `data.frame = TRUE` table.
- `Surv2` supports R's vector methods (`c`, `rep`, `rev`, `head`, `tail`,
  `duplicated`, `unique`, `t`, `[`) and `as_data_frame`.
- `xlevels` and `contrasts` on `coxph` and `survreg` fits.
- `Surv(origin=)` and `survSplit(zero=)` accept one value per observation.

### Performance

- Factor terms build their design columns with NumPy and use the array design:
  `coxph` with two factors on 100,000 rows takes 0.12 s (R 0.26 s), and
  `predict` on 20,000 new rows 2.7 ms (R 4.0 ms).
- The Aalen-Johansen influence updates run over contiguous rows: a multi-state
  `survfit(..., id=)` on 100,000 subjects takes 1.8 s, down from 4.1 s (R 3.2 s).
- `summary` and `print` of a `survfit` with 4,000 curves take 9 ms and 23 ms,
  down from 1.35 s and 1.06 s; curve subsetting looks labels up in a dict.
- The LU reciprocal condition uses Higham's 1-norm estimator, as LAPACK and R's
  `solve` do: `survdiff` with 2,000 groups on 100,000 rows takes 2.5 s, down
  from 9.0 s (R 2.5 s).
- Multi-state `residuals(fit, times=)` and `pseudo()` update the influence in a
  contiguous buffer: 0.97 s for five times on 100,000 rows, down from 2.60 s
  (R 1.40 s).
- Clustered Kaplan-Meier variance takes one pass per event time: 50,000
  clusters in 200,000 rows take 1.6 s, down from 2.8 s (R 2.2 s).
- Ridge, P-spline and frailty terms use the array design: `pspline(age, df=4)`
  on 100,000 rows takes 0.71 s, down from 0.86 s (R 1.04 s).
- Exact-ties Cox recursions run in linear space with per-level scaling, and
  right-censored fits keep one running recursion per stratum, as R does:
  `coxph(ties = "exact")` with 324 tied death times on 6,000 rows takes
  0.010 s, down from 0.58 s (R 0.064 s). Counting-process exact fits take
  0.21 s, down from 0.56 s.
- Sparse frailty fits touch a group only when its risk set changes:
  `coxph(~ x1 + frailty(id))` with 2,000 groups on 100,000 rows takes 0.33 s,
  down from 5.95 s (R 4.10 s), and the gaussian frailty 0.47 s (R 6.51 s).
- Data preparation reads plain Python columns without a call per value:
  `survcondense` on 160,000 intervals takes 0.084 s, down from 0.253 s
  (R 0.139 s); `survSplit` 0.072 s (R 0.074 s); `neardate` on 50,000 queries
  0.021 s, down from 0.051 s. Cox `dfbeta`/`score` residuals and curves for many
  new rows no longer copy their rows.

## 2.0.0

2.0 turns `survival.r` into a faithful port of R's survival 3.8: the formula
functions follow R's defaults, argument rules, result shapes and names, and
the Rust kernels are ports of the corresponding R and C routines. Many results
change to R's values as a consequence. Where R itself is wrong, the port
returns the intended result; those cases, and every other known difference,
are listed in [R compatibility](docs/r-compatibility.md).

### Added

- Multi-state Cox models: `coxph` on a factor-status response with `id=`,
  formula lists, `istate=` and `statedata=` returns a `CoxphmsModel` (with
  `CoxphmsShare`), with `coef`/`vcov(matrix=True)`, `predict`, `residuals`,
  `cox_zph`, `coxph_detail`, `survfit` (R's `survfit.coxphms`, with `p0`),
  `summary_survfit`, `survfit0` and `aggregate_survfit`.
- Penalized `survreg`: `ridge()` and `pspline()` terms are fitted through a
  port of R's `survpenal.fit` (`SurvpenalFit`, with `inner_failures`, `n_eff`
  and `frail_index`), with `print_survreg_penal`, `summary`, penalized `anova`
  refits and fractional `logLik` df. `SurvregControl` takes `outer_max`.
- Penalized Cox fits get R's `summary.coxph.penal`, fractional-df `anova`,
  frailty terms in `predict(type="terms")` and `survfit(id=)` curves;
  `cox_zph` accepts penalized fits.
- `survfit.coxph` follows R's `type=`, `start.time`, `individual=`, newdata and
  curve names; Turnbull and Cox curves support `survfit0`, `summary` and
  `quantile`; residuals and pseudo values work on `start.time` fits.
- `yates` supports R's default fits, aliased coefficients, estimability and
  `predict="survival"`; `summary_pyears` is reachable from `survival.r`.
- Timeline data: `fromtimeline` with R's formula interface, and `Surv2`
  responses in `coxph`, `survfit`, `survcheck` and `survSplit`.
- The formula language gains R's `cut()`, `tcut()` arguments, literal vectors,
  comparisons, `%in%` and rmap expressions.
- `survival.r` exports the result classes and the R helpers that were
  missing, including `cluster`, and is typed inline.
- The core result classes pickle, copy and deepcopy.
- The PyO3 bindings read NumPy arrays in one copy and release the GIL in the
  heavy kernels; survfit influence matrices are shared, read-only NumPy views.
- `rsurvreg(seed=s)` reproduces R's `set.seed(s)` stream.

### Breaking changes

#### Removed and renamed

- `survival.regression.aareg`, `AaregOptions`, `AaregResult`,
  `AaregConfidenceInterval`, `AaregFitDetails` and `AaregDiagnostics` are
  removed; use `survival.aareg(formula, data, ...)` or
  `survival.regression.aareg_fit(AaregData, AaregOptions)`.
- The positional `survival.regression.survreg` / `survival._survival.survreg`
  is removed; use `survival.regression.survreg_fit(SurvregData(...),
  SurvregDistribution(name), control=SurvregControl(...))` or
  `survival.survreg(formula, data)`.
- The legacy Cox-baseline builders are removed from `survival.surv_analysis`
  and `survival._survival`: `agsurv4`, `agsurv5`,
  `compute_baseline_survival_steps`, `compute_tied_baseline_summaries`,
  `cox_expected_baseline_by_stratum`, `cox_survfit_from_baseline`,
  `condition_cox_survfit_curves`, `step_matrix_values_at`, `basehaz` (use
  `survival.basehaz`), `survfit_from_hazard`, `survfit_from_cumhaz`,
  `survfit_from_matrix`, `survfit_multistate` and `SurvfitMatrixResult`.
- `survival.surv_analysis.norisk` (and the Rust `norisk_flags`) is removed.
- `survival.Surv2data`, `survival.r.Surv2data` and `survival.r.Surv2Data` are
  removed; use `fromtimeline` or `survival.data_prep.surv2counting`.
  `fromtimeline(time, status, *, id, states, repeated)` is replaced by R's
  `fromtimeline(formula, data, subset, id, repeated, lvcf, yname)`, which
  returns a column mapping.
- Bridge-only helpers are private: `survival.r` / `survival` no longer export
  `aggregate_survfit_result`, `survfitkm_influence`,
  `survfitkm_counting_influence` or `survexp_individual`; use
  `aggregate_survfit(x, by=)`, `survfit(..., influence=)` and
  `survexp(..., cohort=False)`.
- `python/survival/r_api.pyi` and `python/survival/r/__init__.pyi` are removed;
  type checkers read the inline annotations. `r.survfit`, `r.survfit0` and
  `r.survcheck` are typed as unions.
- `survival.r.SurvfitInfluence` is now `SurvfitInfluenceMatrix`;
  `_types.TurnbullSurvfitResult` is removed (use `SurvfitResult`).
- `survcheck()` takes a formula only (the `time1`/`time2`/`status` keywords
  are gone).
- The `cuda` Cargo feature and fourteen unused `survival::constants` items are
  removed.

#### Data and missing values

- `datasets.load_*()` no longer include `_nrow`/`_ncol`; use
  `len(data["time"])` and `list(data)`. Data columns whose names start with
  `_` are no longer dropped.
- `coxph`, `clogit`, `survreg`, `concordance`, `survConcordance`, `aareg`,
  `model_frame` and `rttright` default to `na_action="na.omit"` (was `"fail"`,
  or na.pass for `model_frame`/`rttright`). `"na.exclude"` pads residuals and
  predictions with NaN at the removed rows, and a collapse vector must then
  have the data's length. `ModelFrame.na_action` is a `NaAction` record.
- `predict` on coxph and survreg fits takes `na_action` (default `"na.pass"`)
  and returns NaN for incomplete newdata rows instead of raising;
  `survfit(<coxph>, newdata=)` and `basehaz(newdata=)` leave such rows out and
  raise "all rows of newdata have missing values" when none is left.
- Formula arithmetic follows R: `log`/`sqrt` of negative values and `0/0` are
  NaN (missing, with a "NaNs produced" warning), `x/0` and `log(0)` are ±Inf,
  and a numeric covariate with a missing value stays numeric under na.pass.
  coxph and survreg raise "data contains an infinite predictor".
- Counting-process rows with `start >= stop` are missing in model frames
  (dropped with R's warning under na.omit, an error under na.fail);
  `core.CountingProcessData` rejects `stop == start` with "Stop time must be >
  start time (row i: s >= t)".
- After `subset=` or an na.action, `ModelFrame.data` holds only the formula's
  variables, and a formula variable of the wrong length raises "variable
  lengths differ".
- A factor or Categorical column keeps its unused levels, as R's
  `model.frame` does: coxph, survreg and concordance get an aliased (NaN)
  coefficient for such a level, `yates` an NA row, `aareg` raises the nmin
  error and `cch(method="Prentice")` stops.
- A formula with missing strata values under na.pass raises ValueError
  ("missing values in the strata").

#### Formula interface

- `%in%` interaction coefficients are named in R's variable order; unquoted
  names containing `= < > ! & |` raise ValueError.
- An ordered comparison with a string or factor operand raises.
- `as.numeric(f)` of a factor inside a formula expression is the factor's
  codes; `tcut()` honours `scale=` and positional labels; `survSplit(Surv(time,
  status == 2) ~ .)` names its event column "event".
- rmap strings are evaluated as R code when they read data columns or are
  expressions; a bare word is a label, and a constant-only expression such as
  "60 * 365.25" is a label (pass the number).
- `pyears` `cut()` terms get R's labels and intervals, rows outside the breaks
  are dropped (new `PyearsResult.na_action`), factor levels keep their declared
  order with unused levels as zero cells, and `tcut()`/`cut()` breaks naming a
  column are read from the whole data.
- Python digit separators (`1_000`) are no longer numbers in formulas.
- `model_frame(formula_str, data, ...)` returns a column dict (not a
  `ModelFrame`), `model_frame(coxph fit)` rebuilds the frame, and mappings
  with a `.model` attribute are refused.

#### Cox models

- `coxph()` ignores the individual control keywords when `control=` is given
  (R's rule); the aliases `max_iter`, `tol_chol`, `toler`, `time.fix` and
  `time_fix` are gone, an unknown control entry raises TypeError, and
  `coxph_control()` accepts fractional `iter.max`/`outer.max`, raises
  ValueError for infinite ones and TypeError with R's message for non-numeric
  options. `CoxphModel` has no `no_events` field.
- (start, stop] Breslow/Efron fits follow `agfit4.c`: flag is the rank or 1000
  (never -2), iteration counts change for fits that used to stop mid-halving,
  non-converged right-censored fits report `iter = iter_max + 1`, aliased
  coefficients are NaN, `coxph_fit` raises "exp overflow due to covariates"
  where R stops, and messages say "beta may be infinite". Robust fits emit R's
  convergence warning. `CoxPHFit.info` is new.
- `predict(fit, newdata, type="lp"|"risk")` no longer centres the new offset
  unless `se.fit` is set, the fit is stratified with `reference="strata"`, or
  `reference="zero"` with non-zero means.
- `fitted(coxph_fit)` ignores `type`, `se_fit` and `reference` and is not
  NaN-padded; `model_matrix(fit)["assign"]` counts strata terms and has a
  "strata" entry.
- `residuals(type="schoenfeld"|"scaledsch")` returns a
  `CoxSchoenfeldResiduals` (the old list is its `.values`). Null-model
  residuals other than martingale and deviance raise ValueError.
- Summary dicts drop `n_event`, `score_test` and `robust`; read `nevent`,
  `sctest["test"]` and `used_robust`.
- `survfit`, `basehaz` and `survexp(ratetable=)` refuse a Cox model whose
  interaction lacks a lower-order term, as R does.
- `survfit(<coxph>, type=)` maps R's old-style types (an unknown type raises);
  `stype` and `individual` default to None and `individual` warns; `start.time`
  returns curves; curves of a newdata with `id=` or row names are named by
  them. `cox_survfit_baseline` returns an `AgsurvCurve`.
- `agexact.fit` rejects case weights other than 1.
- `cox.zph`: `CoxZphTest.df` and the table's df are floats; the transform
  defaults to None (the km transform) and may be a callable or values; the
  `penalized` keyword is gone (pass the `CoxpenalFit` as `fit`).
- `survival.validation.anova_coxph`: `AnovaRow.df` is `float | None`, df
  decreases are accepted (p NaN) and non-finite df raise.

#### Penalized models

- Penalized coefficients change to R's whenever `subset=` or the na.action
  drops rows (pspline knots, ridge scaling, the frailty df search and sparse
  default, a dense frailty's columns).
- Dense gaussian/t frailty coefficients are named `gauss:<level>` and
  `t:<level>`; `pspline(intercept=TRUE)` coefficients `ps(x)1..k`.
- `frailty(distribution=)` matching is case sensitive and ambiguous prefixes
  raise; invalid `pspline` `Boundary.knots` raise "Invalid values for
  Boundary.knots"; a penalty option of length one is a scalar.
- Penalized Cox `summary()`: `model_type` "coxph.penal", one row per term with
  keys `name, coef, se, se2, chisq, df, p`, a `print2` entry, `df` per term and
  `iter` as `[outer, inner]`; the coefficient_names, sctest, waldtest, rsq,
  robust and method keys are gone. `anova` uses `sum(fit$df)`. The df of an
  aliased single-column penalized term is NaN (was 0).
- `survreg()` with `ridge()`/`pspline()` returns a fit; `degrees_freedom`,
  `df_residual`, anova Df and summary `chi_df` are floats for penalized fits
  (ints for unpenalized ones); `SurvregFit.df` and `df_residual` are floats;
  `SurvregModelResult.df` is a per-term list and `iter` a pair for penalized
  fits. `survreg_control()` refuses `outer_max < 1`.
- Penalty terms inside interactions are refused.

#### Multi-state Cox models

- `coxph()` on a multi-state response returns a `CoxphmsModel` and needs `id`;
  `coef()` and `vcov()` take `matrix=`; `coxph_control()` rejects an unknown
  `survcheckallow` flag; `NamedMatrix.values` may hold ints;
  `CoxphModel.strata` is `list[str | None]`.
- Under `na_action="pass"` a missing categorical value gives NaN design
  entries instead of an NA level.
- `predict`, `residuals`, `cox_zph`, `coxph_detail`, `fitted`, `model_matrix`,
  `model_term_names` and `model_weights` work on multi-state fits; `anova`
  raises R's "anova not yet available for multistate" and
  `predict_terms_constant` raises ValueError. `survfit` returns curves;
  `survfit_coxph`'s `se_fit` defaults to None.

#### Parametric models (`survreg`)

- `vcov(fit, complete=False)` is R's matrix (scale rows kept, aliased rows
  dropped); `coef_names(complete=True)` names stratum scales
  "Log(scale[<stratum>])"; `model_summary(fit)["loglik"]` is
  `[intercept-only, full]`, and the dict gains `var` and `correlation`.
- `SurvregModelResult` no longer forwards attributes to `.fit`;
  `case_weights`, `x_matrix`, `y_response`, `model_frame` and `score_values`
  are `weights`, `x`, `y`, `model` and `score` (None unless `score=True`);
  several derived fields are removed; `strata_columns` is replaced by
  `strata_terms`.
- Distribution names follow R's `match.arg`: `SurvregDistribution(name)`,
  `AFTEstimator(distribution=)` and `cv_survreg_loglik` are case sensitive,
  accept unique prefixes of the exact names and drop the "extreme_value"
  aliases and whitespace trimming; `dsurvreg`/`psurvreg`/`qsurvreg`/
  `rsurvreg` find the exact name in any case and raise "Distribution not
  found" otherwise. `predict_type`/`residual_type` are matched the same way.
- `rsurvreg(seed=s)` returns R's `set.seed(s)` stream; seeds are R's 32-bit
  integers ([-2^31 + 1, 2^31 - 1]).
- `survreg(<Surv>, x=..., na_action="omit")` is accepted and leaves the design
  as given; survreg raises "data contains an infinite predictor" for a
  non-finite design value, and the typed `SurvregFit.predict` reports newdata
  of the wrong width as "newdata must be n x p, got a x b".

#### Survival curves

- Influence matrices (`SurvfitInfluence.values`, `SurvfitAJInfluence.values`
  and `.i0`) are read-only, column-major NumPy arrays and the classes are
  frozen; `SurvfitResult.influence_surv`/`influence_chaz` hold R's row names
  (cluster or id values, or 1..n) instead of 0-based codes.
- `SurvfitResult` has no `start_time`; `time0` is False for KM and Turnbull
  fits (only `survfit0` results set it).
- A split stratum is a whole unstratified result; `fit[, states]` keeps the
  selected states' influence and drops counts;
  `SurvfitMultiStateResult.transitions` may be None.
- Turnbull fits: `std.err` follows survfitKM's robust rule, `cluster` raises,
  `start.time` keeps interval rows by their right end with `t0 = min(0,
  time)`; `_survival.turnbull` takes `se_fit`/`robust` and
  `quantile_survfit` takes `start_time`.
- `summary_survfit(fit, censored=True)` no longer returns influence matrices;
  `survfitresid` and `pseudo` take a `call_stype` argument; invalid intervals
  are reported as "(row i: s >= t)".

#### Concordance

- `ConcordanceResult.ranks` is a dict of columns (time, rank, timewt,
  casewt); clustered dfbeta rows are in sorted cluster order; several fits
  with different strata are accepted and `influence` selects dfbeta or
  influence.
- `concordance(fit, ...)` raises TypeError for data, weights, subset, strata,
  scores, reverse and na_action; a non-Surv response ignores `timewt`; a
  character response or a factor with more than two levels raises.
- Raw strata vectors order their count rows by sorted level (numeric levels
  named "1", not "1.0"); missing strata values and values outside declared
  categories raise.
- `survConcordance` returns `SurvConcordanceResult` (R's statistics) and
  refuses several predictors; `survConcordance_fit` returns R's tied.time and
  std(c-d), per stratum.
- `survival.r._concordance.concordancefit`'s `strata_levels`/`formula`
  keywords are private.

#### Data preparation and other functions

- `survSplit` puts rows with a missing time in episode 2.
- `tmerge` raises for string arguments that are not columns of `data2`,
  recycles only `tstart`, keeps the values' Python type (bool events, int
  values), types a new tdc variable as R's assignment does, and raises for a
  missing `cumevent` increment at an event.
- `finegray` names counts with R's `make.names`; its non-finite errors name
  the value.
- `AeqSurvResult.changed` is removed.
- `survobrien` returns `I()` terms' variables untransformed and names columns
  with R's `make.names` (`log.z.`, `identity.z.`) and `make.unique`.
- `cch`: Borgan `sc` has one row per id in id order (`CchModelResult.sc_ids`);
  the Prentice fit reports R's point estimate; a missing stratum raises
  ValueError.
- `brier(newdata=)` refuses newdata with missing model values or without the
  strata columns.
- `yates`: `YatesContrast.df` is `int | None`, predict values R rejects raise
  ValueError, a `YatesModel` with other predictions returns linear-predictor
  means silently, and `YatesResult` gains `summary`.
- `population.summary_pyears(pyears, n, event=None, expected=None, dims=[],
  ...)` replaces the old signature; `cipoisson` returns NaN for a missing k;
  rate-table date values in non-date dimensions raise R's error;
  `survexp` with a Cox rate table and a conditional/hakulinen method returns
  NaN after a group empties.
- `as_data_frame(pyears table)` uses the `data.frame = TRUE` layout; the reprs
  of the survfit, cox.zph and survreg results omit bulky fields.
- Result classes (`AnovaRow`, `YatesContrast`, `SurvCheckFlags`,
  `TcutResult`, ...) report `__module__` `survival._survival`.
- An id that is not an int, float or str raises TypeError; status errors no
  longer contain "values must be 0 or 1"; an all-zero matrix is singular in
  column 0 and matrices with rcond ≥ eps factorise.
- Binding inputs accept integral floats for integer arrays; a ragged nested
  list fails with "row i length mismatch" and a 1-D matrix argument is one
  column; `pyears`' `categories_data` defaults to None.

#### Rust crate API

- `aareg_fit(&AaregData, &AaregOptions)`, `agexact_fit(CoxphData, options)`
  (`AgexactData` removed), `CoxpenalData::try_new(CoxphData, terms)`,
  `finegray` returning `SurvivalResult<FineGrayOutput>`, `cox_zph` taking
  `impl Into<ZphFit>`, `validation::yates_simulate`, `BrierInput` by value,
  `regression::CoxResidualType` / `surv_analysis::PseudoResidualType`,
  `SurvfitOptions.start_time`, `agsurv::step_at`'s fourth argument,
  `PystepResult` without `index2`/`weight`, and `SurvregFit.covariates` as
  `Array2<f64>`. `coxsurv_fit`, the public `survreg` and `cch_fit`/
  `cch_borgan_fit` (use `cch`/`cch_borgan`) are gone. serde and bincode are
  regular dependencies.

#### R bridge (`r/survivalr`)

- `Surv2data` is no longer exported; the fitters' `na.action` default is
  `getOption("na.action")`; `survConcordance` returns a survConcordance list;
  survreg `residuals()` defaults to `type = "response"` and Cox `fitted()`
  ignores `type` and `se.fit`; `rsurvreg` uses R's random number stream.

### Further fixes and improvements

- Migrated the optional neural survival models to Burn 0.22's runtime device,
  tensor and optimizer APIs. Rust 1.95 or newer is now required. Python model
  interfaces and stored weight layouts are unchanged. DeepHit training keeps
  the gradient graph connected across competing-risk output heads.
- Fixed SurvTrace categorical embeddings for batches containing a single row,
  including single-row validation batches.
- Avoid overflow when computing ridge penalty scales for large constant
  covariates on platforms where NumPy's `longdouble` has double precision.
- Keep ordinary numeric Cox fitting designs in owned arrays, borrow inputs
  directly into the optimizer's sorted data and reuse Breslow/Efron evaluation
  buffers. Separate Cox input types, fitting, prediction, curves and Python
  bindings behind the existing exports, preserving public list results and
  fitted-model serialization. See [repository layout](docs/repo-layout.md).
- Follow stock AFT distribution query recycling, missing-value arithmetic,
  Student-t parameter vectors and warning order across Rust, Python and R.
  Preserve callback exceptions and existing fitted-model serialization.
  See [AFT distributions](docs/low-level-api.md#aft-distributions-and-callbacks).
- Support ordinary Cox curve selection over strata and prediction rows,
  standalone Python ridge/frailty bases, and R-compatible random-draw count
  coercion. Retain factor labels, original ridge scaling and saved-model
  behavior; check the adapters against independent stock-R references.
- Accept scalar aggregation callbacks and `sum` through Rust, Python and the
  R bridge. Preserve stock callback validation and ordering, ignored extra
  arguments and group metadata; correct exceptional mean and sum arithmetic.
  See [curve aggregation](docs/curves.md#aggregating-curves).
- Avoid false near ties when sums of large finite time magnitudes overflow;
  retain genuinely near times and nonfinite endpoints. Check normalization and
  complete curves against stock R; see [curve times](docs/curves.md#times).
- Prepare time-dependent `tmerge` inputs once across shared frames and update
  vectors, preserving categorical metadata and leaving unrelated update columns
  unread. See [time-dependent data](docs/data-preparation.md#time-dependent-data).
- Build weighted log-rank KM left limits from the existing test order, removing
  the extra full curve fit and per-time searches. Preserve delayed-entry risk
  sets and complete stock-R test outputs; see
  [log-rank tests](docs/curves.md#log-rank-tests).
- Allocate multistate influence workspaces only when standard errors are needed
  and reuse probability-update buffers. Preserve complete point estimates and
  standard-error results; see [performance](docs/performance.md#survival-curves).
- Prepare iterator columns before fresh Cox frailty model-matrix processing,
  preserving group coding, omission labels and complete matrix metadata.
  See [model matrices](docs/formula-interface.md#model-matrices).
- Recognize masked scalar cells in numeric response rows, so row iterators and
  mixed masked inputs follow omission and failure rules without conversion
  warnings. Preserve valid single-element conversions and reject malformed
  retained cells. See [input containers](docs/formula-interface.md#input-containers).
- Check person-years summary dimensions before multiplication and margin
  allocation. Preserve valid empty tables and accumulate margins with direct
  column-major offsets, avoiding per-cell index-vector allocation. See
  [person-years](docs/population.md#person-years).
- Retain used formula and population iterator columns once across row selection,
  missingness, fitting and prediction. Preserve aliases, factor metadata, numeric
  expression types and matrix response rows; keep unrelated columns unread during
  fitting, copying and serialization. Follow stock model-frame row counts. See
  [formula inputs](docs/formula-interface.md#input-containers) and
  [population inputs](docs/population.md#population-formula-inputs).
- Avoid redundant formula-term parsing when response columns establish the row
  count, preserving formula validation before reading response iterators.
- Revalidate mutable Rust rate tables before population calculations, returning
  errors for malformed attributes, invalid rates and overflowing group dimensions.
  Make damaged-table formatting and rate lookup safe. See
  [rate tables](docs/population.md#rate-tables).
- Correct fitted ML model annotations and describe native unique times as a
  read-only property so the complete Python source tree passes type checking.
- Accept infinite KM endpoints, start times and summary queries; retain
  nonfinite endpoints and response rows when normalizing finite near ties.
  Preserve infinite-origin summary arithmetic and reject unsorted grids created
  by conditional origins before searching them. See
  [curve times](docs/curves.md#times).
- Prepare inferred grouping and cluster iterators once for curve aggregation
  and concordance, preserving categorical order and complete output rows.
  See [curve aggregation](docs/curves.md#aggregating-curves) and
  [concordance](docs/concordance.md#direct-calls).
- Check mutable fitted Cox row, covariate and covariance dimensions before
  predictions, including cached baselines; return input errors for missing
  stored strata or unknown training stratum codes.
- Follow R's conditional coercion for curve-quantile confidence arguments,
  including numeric truth values and invalid-condition errors; absent bands
  retain R's argument-evaluation bypass.
- Preserve valid terminal zero standard errors and confidence bounds from
  robust curves in data frames and R quantiles, while retaining undefined
  native estimates.
- Preserve event rows from one-shot inputs to `Surv` and `Surv2`, retaining
  factor levels and numeric array dtypes while avoiding discarded list
  conversions. See [survival responses](docs/formula-interface.md#survival-responses).
- Preserve conditional Cox origins and vector, matrix and stratum-by-curve
  layouts for R bridge quantiles and medians, including missing confidence
  bands and empty probability requests.
- Check mutable Rust Cox baselines before public expansion and trajectory
  calls, returning input errors before indexing rows. Fitted predictions reuse
  the shared numerical loops without repeated baseline scans.
- Preserve strata iterator rows and categorical metadata when reusing factors
  in responses, models and predictions; accept a literal `"NA"` event-state
  label separately from missing values. See [strata](docs/formula-interface.md#strata).
- Accept scalar and nullable confidence-band inputs through the Python facade;
  convert plain numeric arrays in bulk and release the interpreter lock during
  native transforms. Refuse invalid confidence types for empty inputs too.
  See [confidence bands](docs/curves.md#confidence-bands).
- Revalidate mutable Rust inputs before Cox score, Schoenfeld and counting
  martingale residual kernels, preventing indexing panics and a NaN-time sweep
  that could fail to advance.
- Follow R's curve-quantile probability type checks and infinite-tolerance
  behavior; preserve zero, negative and nonfinite scalar scales. Convert
  stacked curve arrays in bulk and release the interpreter
  lock during inversion. See [quantiles and medians](docs/curves.md#quantiles-and-medians).
- Stream compact survival-summary tables without observation-sized temporary
  vectors; retain the forward mean and backward variance addition order and
  release the Python interpreter lock. See
  [compact tables](docs/curves.md#compact-tables-and-restricted-means).
- Preserve missing and invalid numeric AFT quantile columns as R does, and
  skip probability coercion for nonquantile Python predictions. Preserve
  explicitly empty probability requests through the R bridge and accept
  nullable numeric queries in AFT distribution functions.
- Check observation alignment before selecting RMST comparison groups; gather
  each group's rows once and accept owned NumPy inputs while releasing the
  Python interpreter lock for comparisons and stacked summary tables.
- Revalidate mutable Rust inputs before Cox risk-set counting and martingale
  residual calculations, returning input errors before indexing rows.
- Follow R's repetition defaults, first-element warnings and argument
  precedence for survival responses. Repeat immutable columns without
  output-sized row indices; see [survival responses](docs/formula-interface.md#survival-responses).
- Support explicit cumulative or per-time count selection in ordinary and
  multistate survival summaries through R's `dosum` option, including Cox
  predictions. Sweep dense ordered summary times and stream count prefixes;
  native summary time inputs use checked NumPy bulk conversion. See
  [summaries at requested times](docs/curves.md#summaries-at-requested-times).
- Revalidate public Rust concordance response fields before indexing rows,
  returning input errors for modified lengths, times, statuses and intervals.
- Follow R 3.8-12's multistate entry reporting grid, omitting censored
  continuation boundaries while retaining actual entries, transitions and
  final exits. Verify fitted counts, uncertainty and influence tensors against
  64 current-stock cases through Rust and both Python interfaces.
- Preserve sortable character and calendar dates in `neardate`, retain exact
  timestamps and reject factor dates. Correct R's POSIXt conversion defect in
  the bridge and speed numeric input preparation; see
  [matching dates](docs/data-preparation.md#matching-dates).
- Preserve ordinary data-frame dispatch when subsetting R `tmerge` objects,
  including single-index selection and omitted row or column arguments.

- Validate mutable public Rust inputs at Kaplan-Meier, Aalen-Johansen, and
  log-rank fitting boundaries, returning input errors before accessing rows.
  Release the Python GIL during convenience and one-sample log-rank tests.
- Follow R's factor comparison methods in formulas, including declared ordered
  levels, incompatible-level errors, and unordered-factor warnings. Preserve
  ordered metadata in pandas inputs, row subsets, and the R bridge.
  Fit ordered covariates with polynomial contrasts, retain explicit bases and
  fitted prediction coding, and apply standard named contrasts to prepared
  model frames. Preserve contrast attributes through R data preparation and
  factor-valued time-transform callbacks.
- Reuse native subject/time ordering for carry-forward initialization, fixing
  missing-time ordering and retaining missing initial factor values. Remove the
  second Python sort; see
  [carrying values forward](docs/data-preparation.md#carrying-values-forward).
- Compute grouped curve medians by selecting the middle values, with a reusable
  contiguous group buffer. Check mutable grouping codes and preserve observed
  group ordering when the product of declared factor levels overflows.
  See [curve aggregation](docs/curves.md#aggregating-curves).
- Accept three-dimensional NumPy state probabilities directly for curve
  aggregation, including strided views, with an owned copy before releasing
  the GIL. Avoid intermediate nested lists in multistate curve aggregation.
  Align NumPy storage before constructing Rust views at typed input boundaries.
  Normalize NumPy boolean bytes without borrowing them as Rust `bool` values.
- Keep constant AFT covariate columns unscaled so the existing rank-aware
  solver can identify aliases and return finite fitted values. Validate
  identifiable results against stock R fits; see
  [rank-deficient AFT designs](docs/formula-interface.md#rank-deficient-aft-designs).
- Use R's rank-limited polynomial contrast construction when high powers
  lose numerical rank, with frozen base-R references through 24 levels and
  documented high-degree platform sensitivity.
- Match stock Cox terms prediction attributes across centering references,
  missing-row restoration, grouped predictions, and sparse frailty paths.

- Evaluate restricted formula expressions with R precedence and three-valued
  logical operators. Preserve nested logical and factor identities, logical
  offsets, fitted contrasts, and empty or missing prediction types. Check
  expressions and full Cox/AFT fits against independent stock-R references;
  preserve recovered nullable logical sources through the R bridge.
  Preserve integer arithmetic and overflow missingness, and decode supported
  R string escapes with canonical term labels.
- Compute exact Cox tie moments from the smaller of the death subset and its
  complement, reducing work and memory for nearly complete risk-set ties.
  Preserve tiny covariance contributions when log risks differ sharply, with
  exhaustive subset checks and an independent R fitting reference. Revalidate
  mutable Rust inputs at the counting-process exact fitter boundary.
  Sweep untied counting-process risk sets with growing accumulators or stable
  blocked moment trees, removing repeated full-stratum scans. Preserve moderate
  means across extreme covariate contrasts and dominant risk removal.
- Retain survival-curve missing-row metadata and restore excluded observation
  rows in residual and pseudo-value arrays. Preserve original observation labels
  after omission, with 96 stock-R differential cases across KM and multistate fits.
- Make benchmark execution and malformed coverage reports fail CI, compare
  measured Divan cases between PR and base revisions, and test CI helpers without
  building the extension. Run external Rust API integration tests in CI and
  remove a stale Cox-dispatch test skip. Test numerical results from installed
  wheels on macOS and Windows and regenerate current-stock references in CI.
  Reject logical-to-numeric reference changes and check the built R source
  archive with no package warnings or notes.

- Prepare grouped survival residuals and pseudo-values with one pass over input
  rows, and check curve endpoints with cumulative offsets. Preserve weighted,
  clustered and counting-process results while removing repeated scans per stratum.

- Compute independent competing-risk Aalen–Johansen uncertainty from small
  influence moment factors, avoiding subject scans at every reporting time.
  Reuse the earliest entry time across grouped initial-state estimates.
  Grouped multistate tables assemble state columns by position, preserving
  repeated state selections and avoiding repeated label scans.

- Select requested population-survival times with one forward scan, preserving
  duplicates, groups and follow-up breakpoints without quadratic searches.
  Expected cumulative hazards preserve undefined survival probabilities as NaN.

- Reuse stratum data, event-time weights and time ordering across concordance
  predictors, retaining independent rank trees and joint covariance. Prevent
  zero-weight events with an empty weighted risk set from producing a `NaN`
  Cox variance numerator.
- Classify plain numeric formula arrays from their dtype, avoiding repeated
  Python scalar scans while preserving logical and categorical contrasts.
- Size interval-splitting outputs with binary searches over sorted cutpoints,
  removing a scan of every cutpoint for every input interval.
- Add a runnable Rust Kaplan-Meier and Cox example alongside the Python examples.

- Preserve sparse and dense frailty penalties returned by Cox time transforms,
  including controller histories, summaries and saved models. Python callbacks
  accept `CoxPenaltyBasis` and direct `pspline()` results; stored model matrices
  retain sparse group columns without expanding the native fitting matrix.

- Add person-years, survival-data consistency and marginal-means reports.
  Retain built-in rate-table origins and matched-population summaries, and
  preserve categorical status metadata in `factor()`/`as.factor()` survival
  responses. Person-years totals traverse grouped cells without flattening them.

- Add case-cohort, conditional-logistic, proportional-hazards diagnostic,
  concordance and survival-difference reports with full-precision tables.
  Retain formula omission records and case-cohort stratum labels, and avoid
  repeated covariance copies in case-cohort summaries.

- Add AFT and Aalen model/summary reports, including scales, coefficient
  correlations, missing-row notices and full-precision tables. Preserve robust
  Aalen covariance when changing summary cutoffs or test weights, with bounded
  influence conversion memory. Add width and data-frame support to penalized
  AFT reports.

- Add Cox model and summary reports for ordinary, robust, null, penalized and
  multistate fits, with full-precision tables and statistics, R-style coefficient
  formatting, confidence intervals, term tests and transition grouping.

- Add detailed survival-summary and expected-survival reports with grouped
  tables, confidence columns, state probabilities and full-precision data-frame
  conversion. Preserve conditional cutoff units when formatting scaled summaries.
- Add compact survival reports for Kaplan–Meier, Turnbull, Cox and multistate
  curves, including counts, medians, restricted means and R-style text formatting.
  Reports use the Rust summary kernels without expanding event-time arrays and
  expose full-precision columns through `as_data_frame`.
- Add raw-response plots, expected-survival overlays, and model-specific
  `plot`, `lines`, and `points` dispatch in `survival.plotting`. Expected curves
  preserve group names and R's straight-line overlay default without inferring
  confidence bands or censor counts.
- Add Aalen cumulative-coefficient plots and overlays, with tied-event handling,
  ordinary or influence-based confidence bands, and bounded temporary memory
  when reducing stored influences. Numerical plot data works without Matplotlib.
- Add Cox proportional-hazards diagnostic plots with natural-spline curves,
  two-standard-error bands, scaled residuals, and hazard-ratio views. The Rust
  smoother shares factorizations across terms and releases the Python GIL.
- Add optional Matplotlib survival graphics for Kaplan–Meier, Turnbull, Cox,
  and multistate curves, including confidence bands, censor marks, transformations,
  and overlays. Numerical plot data is available without a renderer, and constant
  runs are compressed before drawing. See
  [survival graphics](docs/printing-and-graphics.md#graphics).
- Add R-style `survfit.matrix` through `survfit` on a square matrix of KM or
  Cox curves, with discrete and matrix-exponential updates, stratified curves,
  prediction columns, starting distributions and conditional start times.
  The Rust kernel scans the transition curves once and releases the Python
  GIL; its results support the existing multistate summaries and curve methods.
- Preserve tiny transition probabilities in the matrix exponential's closed
  forms using `expm1`, including the shared multistate Cox prediction path.
- Add `CoxPHFit::predict_survival_at` and its Python method to evaluate only
  requested times, returning a time-by-observation matrix. Cox estimator
  survival predictions and R-style Brier scores use this path to avoid full
  curve expansion and Python list conversions.
- Cache censoring-survival lookups in Brier scoring, removing binary searches
  from the subject-by-time loop. Its Python binding accepts NumPy arrays and
  matrices through the shared checked input types.

### Release packaging

- Build CPython 3.11–3.14 wheels for Linux x86_64 and aarch64, macOS Intel
  and Apple Silicon, and Windows x86_64.
- Dispatch package publication explicitly after GitHub release creation,
  pin releases and publish jobs to the same commit, and support retrying
  publication.
- Keep the Rust crate source archive within crates.io's size limit while
  preserving Rust test fixtures. Retain Python package modules and the local
  macro shim in the Python source distribution.
