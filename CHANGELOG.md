# Changelog

## 0.3.0

This release breaks the 0.2 API. No deprecation shims are provided.

### Migrating from 0.2

| 0.2 | 0.3 |
|-----|-----|
| `coefpath(lp; term = :x)` | `coef(lp; shock = :x)` |
| `stderror(lp; term = :x)`, `shockstd(lp; term = :x)`, `summarize(lp; term = :x)` | `shock = :x` in each |
| `irfplot(lp; levels = [0.9])`, `plot(lp; levels = [0.9])` | `irfplot(lp; coverage = [0.9])`, `plot(lp; coverage = [0.9])` |
| `as_irf_result(lp; term, coverage, normalization)` | `irf(lp; shock, coverage, normalization)` |
| `as_irf_result(lp; vcov_estimator = HC3())` | `irf(lp, HC3())` or `irf(lp + vcov(HC3()))` |
| `IRFSummary` field and column `term` | `shock` |
| `using LocalProjections, CovarianceMatrices` | `using LocalProjections` |

The plotting default changes from `levels = [0.95]` to `coverage = [0.68, 0.9, 0.95]`,
so `irfplot(lp)` draws three bands.

### Added

- **`coef(lp; shock)` and `confint(lp; shock, level = 0.95)`**: the coefficient path and an `(H + 1) × 2` matrix of confidence bounds across horizons, as methods on the StatsAPI generics. `confint` equals the `lower` and `upper` columns of `summarize` at the same `level`, and its row `h + 1` equals the row of the shock in `confint(horizonmodel(lp, h))`.
- **Estimator-first `stderror(estimator, lp)` and `confint(estimator, lp)`**, as in CovarianceMatrices and Regress; each equals the same call on `lp + vcov(estimator)`.
- **`irf(lp; shock, coverage = [0.68, 0.9, 0.95], normalization = UnitEffect())`** and **`irf(lp, estimator; ...)`**: methods of MacroEconometricTools' `irf` returning a `LocalProjectionIRFResult`, with first-stage metadata for IV projections. `irf` is exported.
- **One-standard-deviation shocks**: `summarize`, `irf`, `irfplot`, `irfplot!` and the Plots recipe take `normalization = UnitStd()` (default `UnitEffect()`) for OLS projections. The response is `σ̂ β_h`, with `σ̂ = shockstd(lp; shock)` the standard deviation of the residual of `shock` on the other regressors at horizon 0. Standard errors come from the delta method, which includes the sampling error of `σ̂` and its covariance with `β_h`, estimated with the stored covariance estimator (HC and CR estimators without their finite-sample corrections for those terms; HAC kernels, also inside Driscoll-Kraay, with the bandwidth selected for each horizon's model). `UnitStd()` is an `ArgumentError` for `lpiv` results. `IRFSummary` gains `normalization` and `shocksize` fields and columns. `shockstd`, `UnitStd` and `UnitEffect` are exported. Driscoll-Kraay with an automatic bandwidth needs the Regress.jl version whose Driscoll-Kraay `vcov` records the selected bandwidth.
- **Observation weights**: `lp` and `lpiv` take `weights = :w`, a column of `data`, as in Regress's formula fits. Each horizon is a weighted fit on its own rows; a row with a missing weight is unavailable. With weights, `shockstd` is `√(Σ w̃ ε̂² / (n₀ − k₀))` with `w̃ = w / mean(w)` over the horizon-0 rows, which does not change when the weights are rescaled. `LocalProjection` and `LocalProjectionIV` gain a `weights` field.
- **Estimation-sample subset**: `lp` and `lpiv` take `subset`, a `Bool` vector (with `missing` counting as false) with one entry per row of `data` in the caller's order. It limits the regression observations, while leads, lags, `cumul` and `anchor` are still built on all rows, unlike filtering `data` first.
- **Contrasts**: `lp` and `lpiv` take `contrasts = Dict(:month => DummyCoding())`, passed to StatsModels as schema hints. A key that is not a formula variable, or a coded column with `missing` or `NaN`, is an `ArgumentError`.
- **Fit options**: other keywords of `lp` and `lpiv` go to Regress's `ols`/`iv` at every horizon (for example `dof_add` or `drop_singletons`). Unknown keywords fail with Regress's error.
- **`rescale` is re-exported** from MacroEconometricTools: `rescale(irf(lp), 100)` changes the units of the responses and `rescale(irf(lp), :x => -1)` flips the sign of the shock, with the same numbers as `summarize(lp; scale)`. Requires the MacroEconometricTools version whose `rescale` accepts a `LocalProjectionIRFResult`.
- **Exports**: `coef`, `coefnames`, `confint` and `coeftable` are exported. CovarianceMatrices and StatsModels are re-exported, as in Regress, so the covariance estimators (`HC1`, `Bartlett{NeweyWest}`, `CR1`, `EWC`, `DriscollKraay`, ...) and the contrast codings (`DummyCoding`, ...) need no extra `using`. New dependency: Reexport.

### Changed

- **`coefpath` is removed**; use `coef(lp; shock)`.
- **The selector keyword `term` is renamed `shock`** in `coef`, `stderror`, `shockstd`, `summarize`, `irf`, `irfplot`, `irfplot!` and the Plots recipes, matching `lp(...; shock)` and MacroEconometricTools. Selectors accept a `Symbol` or a `String` (as returned by `coefnames`), and so does `lp(...; shock)`. An unknown name throws an `ArgumentError` listing the coefficients.
- **The band keyword `levels` is renamed `coverage`** in `irfplot`, `irfplot!` and the Plots recipes, with default `[0.68, 0.9, 0.95]` as in `irf`. `summarize(lp; level)` keeps its single `level`, as Regress's `confint(m; level)` does.
- **`as_irf_result` is removed**; use `irf`. The `vcov_estimator` keyword is gone: pass the estimator positionally (`irf(lp, HC3())`, `summarize(lp, HC3())`, `irfplot(lp, HC3())`) or use `lp + vcov(HC3())`.
- **Confidence bands use Regress's Student-t critical values**: the bands of `summarize`, `irf`, `confint` and the plots are `coef ± c * se` with `c` the Student-t quantile whose degrees of freedom are those Regress uses for the model of each horizon: `G - 1` with clustered standard errors (`G` the number of clusters among the rows of that horizon, the smallest over several cluster dimensions), `B` with `EWC(B)` standard errors (the fixed-b Student-t result of Lazarus, Lewis, Stock and Watson 2018, which holds for any `B`), and the residual degrees of freedom otherwise. `EWC()` chooses `B = floor(0.4 T^(2/3))` from the number of observations of each horizon. They used the standard normal quantile, so every band is wider, and clustered bands with few clusters are much wider. The per-horizon degrees of freedom are `LocalProjections.inference_dof(lp)`, a public method of Regress's `inference_dof`.
- **Horizon arguments take any `Integer`**: `first_stage(lpiv, h)`, `weakivtest(lpiv, h)`, `cumul(t, h)`, `leads(t, h)` and `anchor(y, z, h)`.
- **Fixed-effect singletons** are dropped at each horizon by default, as in Regress; `drop_singletons = false` keeps them. Regress always dropped them, but the `lp` docstring said they were kept.
- **Regress compat** is `0.4`.

### Fixed

- **Exact horizon-0 coefficients when the response is a regressor**: the horizon-0 regression fits exactly when the response at `t` is one of the regressors, so its coefficients are 1 on that regressor and 0 elsewhere, with standard error 0. This was applied only when the response was named like the shock. It now applies whenever the horizon-0 response equals a regressor column on the horizon-0 rows, which includes a response that is also a regressor entered at `t` (`leads(w) ~ x + w + ...`, whose response to `x` was reported as rounding noise around 0) and excludes `anchor(x, z) ~ x + ...`, whose horizon-0 response `x_t - z_t` is not a regressor and whose coefficient was wrongly reported as exactly 1. `weakivtest(lpiv, 0)` throws in every such case. The `tautological_h0::Bool` field of `LocalProjection` and `LocalProjectionIV` is replaced by `h0_identity`, the index of the matching regressor or `nothing`.
- **`anchor(y, lag(y))`**, the long difference `y_{t+h} - y_{t-1}`, threw a `MethodError` because `lag` pads with `missing`. Missing values in the response or the anchor now mark the row as unavailable, as elsewhere.
- **`UnitStd()` with fixed effects** threw a `DimensionMismatch` when Regress dropped singleton groups, because the rows recorded for a horizon included the dropped rows. They now follow the model's estimation sample.

### Documentation

- The API page lists `lpiv`, `irf`, `coef`, `confint`, `coefnames`, `first_stage`, `weakivtest`, `horizonmodel`, `nobs`, the plotting functions and the result types, so the manual builds without errors.
- The `irf`, `summarize` and `irfplot` docstrings explain why the default normalization is `UnitEffect()`, while MacroEconometricTools' VAR `irf` defaults to `UnitStd()`.
- The `weakivtest` docstring lists `tol` and says that `level` is the test's significance level.
- The pipe syntax `response | z` is documented under `anchor`.
- The plotting tutorial is listed in the manual's navigation, with a section on rescaling.
- `docs/build/` is no longer tracked in git.

## 0.2.0

This release breaks the 0.1 API. No deprecation shims are provided.

### Added

- **Panel local projections**: `lp` and `lpiv` accept `unit` and `time` column names. Rows are sorted by unit and time, and leads, cumulative sums, anchors and lags are built within each unit. Repeated (unit, time) pairs, a unit that skips a period present elsewhere in the data, missing or NaN identifiers, and `unit` without `time` are errors. Panel results default to `CR1(unit)` standard errors.
- **Clustered and Driscoll-Kraay inference by column name**: `lp + vcov(CR1(:id))` and `lp + vcov(DriscollKraay(K; tis = :t, iis = :id))` build the estimator for each horizon from the rows that horizon uses.
- **Absorbed fixed effects**: `fe(column)` terms in `lp` and `lpiv` formulas, e.g. `leads(y) ~ x + fe(id) + fe(t)`, are absorbed by Regress at each horizon on that horizon's rows. The model has no intercept, and the absorbed levels enter the degrees of freedom and the clustered small-sample factor (a fixed effect nested in the cluster counts once). `fe` is exported. Fixed effects interacted with other terms or placed inside `(endogenous ~ instruments)` are errors.
- **Tables.jl input**: `lp` and `lpiv` take any Tables.jl table. String and categorical columns enter through StatsModels contrasts. `missing` in a numeric column excludes the row only at the horizons that need it.
- **`sample = :fixed`**: estimates every horizon on the rows available at all horizons. The default, `:varying`, keeps per-horizon samples.
- **`horizonmodel(lp, h)`**: returns the Regress model at horizon `h` in `0:lp.horizon`. Out-of-range horizons throw an `ArgumentError`. The model carries the formula's coefficient names, so `coefnames(horizonmodel(lp, h)) == coefnames(lp)` and `coeftable` prints them; first-stage models from `first_stage(lpiv, h)` are named by the exogenous regressors and instruments.
- **`nobs(lp)`** and **`stderror(lp; term)`**: per-horizon observation counts and standard errors, as methods on the StatsAPI generics.
- **`AbstractLocalProjection`**: exported supertype of `LocalProjection` and `LocalProjectionIV`.
- **`IRFSummary` is a Tables.jl table**, with `response`, `term`, `level` and `scale` columns, so `DataFrame(summary)` works without DataFrames as a dependency.

### Changed

- **`lpiv` takes the IV estimator first**: `lpiv(TSLS(), formula, data; horizon)`, mirroring `Regress.iv`. `TSLS()`, `LIML()`, `Fuller(a)` and `KClass(kappa)` are accepted and re-exported; each horizon is fitted by Regress's matrix `iv` for that estimator and matches the Regress formula fit.
- **Inference uses the stored estimator**: `summarize`, `as_irf_result` and the plotting functions use the estimator set by `lp + vcov(estimator)` (HC1 by default). Passing an estimator is the same as applying it with `+ vcov(estimator)` first.
- **One computation of IRF bands**: `summarize`, `as_irf_result` and the plots all build their numbers from one `LocalProjectionIRFResult`.
- **Plots are drawn by MacroEconometricTools**: `irfplot`, `irfplot!` and the Plots recipe hand the IRF object to MacroEconometricTools' Makie methods and Plots recipe. `irfplot!` draws onto any `Axis`.
- **Default shock is chosen by name**: the first endogenous variable, otherwise the first coefficient other than the intercept. Formulas without an intercept (`0 + x`) work.
- **`weakivtest(lpiv, 0)` throws** when the response is the endogenous shock; `weakivtest(lpiv)` returns `nothing` at horizon 0.
- **Per-horizon R² is centered when the formula has an intercept**: each horizon model, and each first-stage regression behind `first_stage`, is fitted with Regress's `has_intercept` set from the formula, so `r2` and `adjr2` equal those of the Regress formula fit. Formulas without an intercept keep the uncentered R². Coefficients, standard errors and first-stage F statistics are unchanged.
- **Pipe syntax `y|z`** becomes an `AnchorTerm` only inside `lp` and `lpiv`; other packages' formulas keep the StatsModels meaning of `|`.
- **`first_stage` and `weakivtest` extend the Regress.jl functions**, and `irfplot!` is the MacroEconometricTools function.
- **`lags()` / `LagTerm` come from Regress.jl.**
- **Requires CovarianceMatrices 0.33.1, Regress 0.3, MacroEconometricTools 0.2, and Julia 1.13.** Julia 1.13 is the floor that Regress and MacroEconometricTools set.

### Removed

- `LocalProjectionCovariance`, `vcov(estimator, lp)` and `stderror(cov; term)`. `vcov` and `stderror` are the StatsAPI functions.
- `coefnames(lp, h)`; `coefnames(lp)` covers all horizons.
- The Makie extension, the `IRFPlot` recipe and `irfplot_axis`.
- `irf_scale` and `flipshock` plotting keywords. Use `rescale` from MacroEconometricTools.jl before plotting.
- Exports of `FirstStageIV`, `WeakIVTestResult` (public in Regress) and `LocalProjectionIRFResult` (public in MacroEconometricTools). `CumulTerm`, `LeadTerm` and `AnchorTerm` are `public` but no longer exported.
