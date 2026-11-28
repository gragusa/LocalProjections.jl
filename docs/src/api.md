# API Reference

## Estimation

```@docs
lp
lpiv
```

## Results

```@docs
coef(::AbstractLocalProjection)
stderror(::AbstractLocalProjection)
confint(::AbstractLocalProjection)
coefnames(::AbstractLocalProjection)
nobs(::AbstractLocalProjection)
horizonmodel
summarize
shockstd
LocalProjections.inference_dof(::AbstractLocalProjection)
irf(::AbstractLocalProjection)
```

## IV diagnostics

```@docs
first_stage(::LocalProjectionIV)
first_stage(::LocalProjectionIV, ::Integer)
weakivtest(::LocalProjectionIV)
weakivtest(::LocalProjectionIV, ::Integer)
```

`normalization` takes MacroEconometricTools' `UnitEffect()` (the default: a shock that
moves the shock variable by one unit) or `UnitStd()` (a one-standard-deviation shock,
[`shockstd`](@ref)); LocalProjections re-exports both, and MacroEconometricTools'
`rescale`, which changes the units or sign of the result of [`irf`](@ref).

LocalProjections also re-exports CovarianceMatrices.jl (covariance estimators such as
`HC1`, `Bartlett{NeweyWest}`, `CR1`, `EWC`, `DriscollKraay`) and StatsModels.jl
(`@formula`, `term`, and contrast codings such as `DummyCoding` for the `contrasts`
keyword), so `using LocalProjections` is enough for every example in this manual.

## Plotting

```@docs
irfplot(::AbstractLocalProjection)
irfplot!(::Any, ::AbstractLocalProjection)
```

## Types

```@docs
AbstractLocalProjection
LocalProjection
LocalProjectionIV
IRFSummary
```

## Transformation Terms

```@docs
leads
cumul
anchor
```

`lags(x, p)` (from Regress.jl) expands to the `p` columns ``x_{t-1}, \ldots, x_{t-p}``.

## Index

```@index
```
