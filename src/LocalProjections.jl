module LocalProjections

export AbstractLocalProjection, LocalProjection, LocalProjectionIV, IRFSummary
export lp, lpiv, TSLS, LIML, Fuller, KClass, fe, horizonmodel, summarize, first_stage, weakivtest
export coef, coefnames, confint, coeftable, nobs, stderror, vcov
export @formula, lag, lead, cumul, lags, leads, anchor
export irf, rescale, shockstd, UnitEffect, UnitStd
export irfplot, irfplot!
public CumulTerm, LeadTerm, AnchorTerm, inference_dof

using Reexport: @reexport
# Covariance estimators (`HC1`, `Bartlett`, `CR1`, `EWC`, ...) and the StatsModels
# formula and contrast types (`DummyCoding`, ...) are available after
# `using LocalProjections` alone, as after `using Regress`.
@reexport using StatsModels
@reexport using CovarianceMatrices

using PrettyTables: pretty_table, TextHighlighter, TextTableFormat,
    text_table_borders__unicode_rounded, @crayon_str
using Tables: Tables
using StatsModels: StatsModels, AbstractTerm, Term, FunctionTerm, ConstantTerm,
    FormulaTerm, coefnames, term, @formula
using Regress: Regress, OLSMatrixEstimator, IVMatrixEstimator, ols, iv, TSLS, LIML, Fuller,
    KClass, AbstractIVEstimator,
    VcovSpec, lags, fe, first_stage, weakivtest, inference_dof
using CovarianceMatrices: CovarianceMatrices, CR, CR0, CR1, CR2, CR3, Cluster, Clustering,
    DriscollKraay, EWC, HAC, HR, HR0, Fixed, Uncorrelated, Bartlett, Parzen,
    QuadraticSpectral, Truncated, TukeyHanning, aVar, bandwidth, bread, clusters,
    information, momentmatrix, timekernel, timeindex, unitindex
using Statistics: mean, quantile
using Distributions: TDist
using RecipesBase: RecipesBase, @recipe
using ShiftedArrays: lag, lead
using StatsBase: StatsBase, StatisticalModel, coef, coeftable, confint, dof_residual,
    modelmatrix, nobs, response, stderror, vcov
using AxisArrays: AxisArrays, AxisArray, Axis
using MacroEconometricTools: MacroEconometricTools, LocalProjectionIRFResult, irf, irfplot, irfplot!,
    rescale,
    point_estimate, lowerbounds, upperbounds, coverages, AbstractNormalization, UnitEffect,
    UnitStd

# ============================================================================
# Helper Functions for Common Patterns
# ============================================================================

"""
    _parse_unary_binary_args(t::FunctionTerm, func_name::String, default_value)

Parse arguments from a FunctionTerm that accepts 1 or 2 arguments.
Returns (term, param_value) where param_value is either the provided value or default_value.
"""
function _parse_unary_binary_args(t::FunctionTerm, func_name::String, default_value)
    if length(t.args) == 1
        return (first(t.args), default_value)
    elseif length(t.args) == 2
        term, param_arg = t.args
        (param_arg isa ConstantTerm) ||
            throw(ArgumentError("$func_name parameter must be a number (got $param_arg)"))
        return (term, param_arg.n)
    else
        throw(ArgumentError("$func_name() requires 1 or 2 arguments"))
    end
end

"""
    _extract_single_column(cols, term_name::String="term")

Extract a single column from a matrix or vector, throwing an error if multiple columns.
Returns a Vector (using vec() for matrices).
"""
function _extract_single_column(cols, term_name::String = "term")
    if cols isa AbstractMatrix
        size(cols, 2) == 1 ||
            throw(ArgumentError("$term_name must be a single variable, got $(size(cols, 2)) columns"))
        return vec(cols)
    end
    return cols
end

"""
    _check_horizon_provided(horizon::Union{Int,Nothing}, func_name::String)

Check that horizon is not nothing (for standalone formula usage).
Throws error if horizon is nothing.
"""
function _check_horizon_provided(horizon::Union{Int, Nothing}, func_name::String)
    horizon === nothing &&
        throw(ArgumentError("$func_name() without explicit horizon can only be used in lp() context"))
    return horizon
end

"""
    _termvars_unary(t::FunctionTerm)

Extract termvars from a unary function term (extracts from first argument).
"""
function _termvars_unary(t::FunctionTerm)
    length(t.args) >= 1 && return StatsModels.termvars(t.args[1])
    return Symbol[]
end

"""
    _unwrap_lhs(lhs_term)

Unwrap LHS term to determine if it's anchored, cumulative, or leads.
Returns (is_anchor, is_cumul, is_leads, anchor_term, cumul_term, leads_term).
"""
function _unwrap_lhs(lhs_term)
    if lhs_term isa AnchorTerm
        inner = lhs_term.response
        is_cumul = inner isa CumulTerm
        is_leads = inner isa LeadTerm || !is_cumul  # Default to leads
        return (
            true, is_cumul, is_leads, lhs_term,
            is_cumul ? inner : nothing,
            is_leads && inner isa LeadTerm ? inner : nothing,
        )
    else
        return (
            false, lhs_term isa CumulTerm, lhs_term isa LeadTerm,
            nothing, lhs_term isa CumulTerm ? lhs_term : nothing,
            lhs_term isa LeadTerm ? lhs_term : nothing,
        )
    end
end

"""
    _extract_single_response(term, context::String)

Extract a single response variable from a term, throwing an error if multiple variables.
Returns the Symbol of the single base variable.
"""
function _extract_single_response(term, context::String)::Symbol
    vars = _extract_base_variables(term)
    length(vars) == 1 ||
        throw(ArgumentError("$context must reference a single base variable"))
    return vars[1]
end

"""
    _build_lhs_for_horizon(h::Int, is_anchor, is_cumul, is_leads, anchor_term, cumul_term, leads_term)

Build the LHS term for a specific horizon h, handling anchor/cumul/leads combinations.
"""
function _build_lhs_for_horizon(
        h::Int, is_anchor, is_cumul, is_leads,
        anchor_term, cumul_term, leads_term
    )
    if is_anchor
        inner = if is_cumul && cumul_term !== nothing
            CumulTerm{typeof(cumul_term.term)}(cumul_term.term, h)
        elseif is_leads && leads_term !== nothing
            LeadTerm{typeof(leads_term.term)}(leads_term.term, h)
        else
            LeadTerm{typeof(anchor_term.response)}(anchor_term.response, h)
        end
        return AnchorTerm{typeof(inner), typeof(anchor_term.anchor)}(
            inner, anchor_term.anchor, 0
        )
    elseif is_cumul
        return CumulTerm{typeof(cumul_term.term)}(cumul_term.term, h)
    elseif is_leads
        return LeadTerm{typeof(leads_term.term)}(leads_term.term, h)
    else
        throw(ArgumentError("Invalid LHS term type"))
    end
end

# ============================================================================
# Cumulative Sum Term (cumul)
# This implements cumul(y) for cumulative impulse responses
# Supports nested transforms like cumul(log(y))
# ============================================================================

"""
    cumul(term)
    cumul(term, horizon)

Create cumulative sum term. Used in formulas like:
- `@formula(cumul(y) ~ x)` - horizon determined by lp() context
- `@formula(cumul(y, 5) ~ x)` - explicit horizon for standalone use
- `@formula(cumul(log(y)) ~ x)` - supports nested transformations
"""
cumul(t::T) where {T <: AbstractTerm} = CumulTerm{T}(t, nothing)
cumul(t::T, h::Integer) where {T <: AbstractTerm} = CumulTerm{T}(t, h)

# termvars: Extract variables from cumul() for schema creation
StatsModels.termvars(t::FunctionTerm{typeof(cumul)}) = _termvars_unary(t)

# Struct for cumulative sum term
struct CumulTerm{T <: AbstractTerm} <: AbstractTerm
    term::T                      # The term to cumulate (can be nested like log(y))
    horizon::Union{Int, Nothing}  # nothing in lp() context, Int for standalone
end

StatsModels.terms(t::CumulTerm) = (t.term,)

function StatsModels.apply_schema(
        t::FunctionTerm{typeof(cumul)}, sch::StatsModels.Schema, ctx::Type
    )
    term, horizon = _parse_unary_binary_args(t, "cumul", nothing)
    term = StatsModels.apply_schema(term, sch, ctx)
    return CumulTerm{typeof(term)}(term, horizon)
end

function StatsModels.apply_schema(t::CumulTerm, sch::StatsModels.Schema, ctx::Type)
    term = StatsModels.apply_schema(t.term, sch, ctx)
    return CumulTerm{typeof(term)}(term, t.horizon)
end

# modelcols: Apply cumulative sum transformation
# Note: In lp() context, horizon is nothing and will be handled specially
function StatsModels.modelcols(ct::CumulTerm, d::Tables.ColumnTable)
    _check_horizon_provided(ct.horizon, "cumul")
    original_cols = StatsModels.modelcols(ct.term, d)
    original_cols = _extract_single_column(original_cols, "cumul() response")
    return _create_cumulative(original_cols, ct.horizon)
end

# width: Return number of columns (always 1 for cumul)
StatsModels.width(ct::CumulTerm) = 1

# show: Display the term
function Base.show(io::IO, ct::CumulTerm)
    return if ct.horizon === nothing
        print(io, "cumul($(ct.term))")
    else
        print(io, "cumul($(ct.term), $(ct.horizon))")
    end
end

# coefnames: Return coefficient name
function StatsModels.coefnames(ct::CumulTerm)
    base_names = StatsModels.coefnames(ct.term)
    if ct.horizon === nothing
        return ["cumul(" * base_names[1] * ")"]
    else
        return ["cumul(" * base_names[1] * ", $(ct.horizon))"]
    end
end

# ============================================================================
# Lead Term (leads)
# This implements leads(y) for forward-looking regressions with NaN handling
# Named 'leads' to avoid conflict with ShiftedArrays.lead
# Uses our _lead_to_float64() for type stability (NaN instead of missing)
# ============================================================================

"""
    leads(term)
    leads(term, horizon)

Create lead term with NaN handling. Used in formulas like:
- `@formula(leads(y) ~ x)` - horizon determined by lp() context
- `@formula(leads(y, 3) ~ x)` - explicit horizon for standalone use
- `@formula(leads(log(y)) ~ x)` - supports nested transformations

`leads(y, h)` is one column, `y` at `t + h`. It is not the mirror image of
`lags(x, p)`, which expands to the `p` columns `x` at `t - 1, ..., t - p`.
ShiftedArrays' `lead(y, h)` and `lag(x, p)` (also exported) are single shifts padded
with `missing`; `leads` pads with `NaN` and returns `Float64`.
"""
leads(t::T) where {T <: AbstractTerm} = LeadTerm{T}(t, nothing)
leads(t::T, h::Integer) where {T <: AbstractTerm} = LeadTerm{T}(t, h)

# termvars: Extract variables from leads() for schema creation
StatsModels.termvars(t::FunctionTerm{typeof(leads)}) = _termvars_unary(t)

# Struct for lead term
struct LeadTerm{T <: AbstractTerm} <: AbstractTerm
    term::T                      # The term to lead (can be nested like log(y))
    horizon::Union{Int, Nothing}  # nothing in lp() context, Int for standalone
end

StatsModels.terms(t::LeadTerm) = (t.term,)

function StatsModels.apply_schema(
        t::FunctionTerm{typeof(leads)}, sch::StatsModels.Schema, ctx::Type
    )
    term, horizon = _parse_unary_binary_args(t, "leads", nothing)
    term = StatsModels.apply_schema(term, sch, ctx)
    return LeadTerm{typeof(term)}(term, horizon)
end

function StatsModels.apply_schema(t::LeadTerm, sch::StatsModels.Schema, ctx::Type)
    term = StatsModels.apply_schema(t.term, sch, ctx)
    return LeadTerm{typeof(term)}(term, t.horizon)
end

# modelcols: Apply lead transformation with NaN handling
function StatsModels.modelcols(lt::LeadTerm, d::Tables.ColumnTable)
    _check_horizon_provided(lt.horizon, "leads")
    original_cols = StatsModels.modelcols(lt.term, d)
    original_cols = _extract_single_column(original_cols, "leads() response")
    return lead(original_cols, lt.horizon, default = NaN)
end

# width: Return number of columns (always 1 for leads)
StatsModels.width(lt::LeadTerm) = 1

# show: Display the term
function Base.show(io::IO, lt::LeadTerm)
    return if lt.horizon === nothing
        print(io, "leads($(lt.term))")
    else
        print(io, "leads($(lt.term), $(lt.horizon))")
    end
end

# coefnames: Return coefficient name
function StatsModels.coefnames(lt::LeadTerm)
    base_names = StatsModels.coefnames(lt.term)
    if lt.horizon === nothing
        return ["leads(" * base_names[1] * ")"]
    else
        return ["leads(" * base_names[1] * ", $(lt.horizon))"]
    end
end

# ============================================================================
# Anchor Term (anchor)
# This implements anchor(y, z) for anchored responses: y_{t+h} - z_t
# The anchor variable z stays fixed at time t while y shifts forward to t+h
# ============================================================================

"""
    anchor(response_term, anchor_term)
    anchor(response_term, anchor_term, horizon)

Create anchored response term for local projections. Used in formulas like:
- `@formula(anchor(y, z) ~ x)` - horizon determined by lp() context
- `@formula(anchor(y, z, 5) ~ x)` - explicit horizon for standalone use
- `@formula(anchor(log(y), z) ~ x)` - supports nested transformations on response

Computes y_{t+h} - z_t where:
- y is the response variable (can be transformed)
- z is the anchor variable (stays at time t)
- h is the horizon (0, 1, 2, ...)

At h=0: returns y_t - z_t
At h=1: returns y_{t+1} - z_t
At h=2: returns y_{t+2} - z_t, etc.

In formulas passed to [`lp`](@ref) and [`lpiv`](@ref), the pipe `response | z` is the
same as `anchor(response, z)`, and the response may be transformed:
`@formula(leads(y) | z ~ x)` and `@formula(cumul(y) | z ~ x)`. Outside these formulas
`|` keeps its StatsModels meaning.
"""
function anchor(response::T, anchor_var::S) where {T <: AbstractTerm, S <: AbstractTerm}
    return AnchorTerm{T, S}(response, anchor_var, nothing)
end
function anchor(response::T, anchor_var::S, h::Integer) where {
        T <: AbstractTerm, S <: AbstractTerm,
    }
    return AnchorTerm{T, S}(response, anchor_var, h)
end

# termvars: Extract variables from anchor() for schema creation
function StatsModels.termvars(t::FunctionTerm{typeof(anchor)})
    length(t.args) >= 2 || return Symbol[]
    return unique(vcat(StatsModels.termvars(t.args[1]), StatsModels.termvars(t.args[2])))
end

# Struct for anchored response term
struct AnchorTerm{T <: AbstractTerm, S <: AbstractTerm} <: AbstractTerm
    response::T                  # The response term (can be nested like log(y))
    anchor::S                    # The anchor term (stays at time t)
    horizon::Union{Int, Nothing}  # nothing in lp() context, Int for standalone
end

StatsModels.terms(t::AnchorTerm) = (t.response, t.anchor)

function StatsModels.apply_schema(
        t::FunctionTerm{typeof(anchor)}, sch::StatsModels.Schema, ctx::Type
    )
    if length(t.args) == 2  # anchor(response, anchor_var) - horizon from context
        response, anchor_var = t.args
        horizon = nothing
    elseif length(t.args) == 3  # anchor(response, anchor_var, horizon)
        response, anchor_var, h_arg = t.args
        (h_arg isa ConstantTerm) ||
            throw(ArgumentError("anchor horizon must be a number (got $h_arg)"))
        horizon = h_arg.n
    else
        throw(ArgumentError("anchor() requires 2 or 3 arguments"))
    end

    response = StatsModels.apply_schema(response, sch, ctx)
    anchor_var = StatsModels.apply_schema(anchor_var, sch, ctx)
    return AnchorTerm{typeof(response), typeof(anchor_var)}(response, anchor_var, horizon)
end

function StatsModels.apply_schema(t::AnchorTerm, sch::StatsModels.Schema, ctx::Type)
    response = StatsModels.apply_schema(t.response, sch, ctx)
    anchor_var = StatsModels.apply_schema(t.anchor, sch, ctx)
    return AnchorTerm{typeof(response), typeof(anchor_var)}(response, anchor_var, t.horizon)
end

# modelcols: Apply anchored transformation (y_{t+h} - z_t)
function StatsModels.modelcols(at::AnchorTerm, d::Tables.ColumnTable)
    _check_horizon_provided(at.horizon, "anchor")
    response_cols = StatsModels.modelcols(at.response, d)
    anchor_cols = StatsModels.modelcols(at.anchor, d)
    response_cols = _extract_single_column(response_cols, "anchor() response")
    anchor_cols = _extract_single_column(anchor_cols, "anchor() anchor variable")
    return _create_anchored(response_cols, anchor_cols, at.horizon)
end

# width: Return number of columns (always 1 for anchor)
StatsModels.width(at::AnchorTerm) = 1

# show: Display the term
function Base.show(io::IO, at::AnchorTerm)
    return if at.horizon === nothing
        print(io, "anchor($(at.response), $(at.anchor))")
    else
        print(io, "anchor($(at.response), $(at.anchor), $(at.horizon))")
    end
end

# coefnames: Return coefficient name
function StatsModels.coefnames(at::AnchorTerm)
    response_names = StatsModels.coefnames(at.response)
    anchor_names = StatsModels.coefnames(at.anchor)
    if at.horizon === nothing
        return ["anchor(" * response_names[1] * ", " * anchor_names[1] * ")"]
    else
        return ["anchor(" * response_names[1] * ", " * anchor_names[1] * ", $(at.horizon))"]
    end
end

# termvars: Return variables used in anchor term
function StatsModels.termvars(at::AnchorTerm)
    return unique(vcat(StatsModels.termvars(at.response), StatsModels.termvars(at.anchor)))
end

# ============================================================================
# Pipe Operator (|) for Anchored Response Syntax
# Intercept | during schema application to create AnchorTerm
# ============================================================================

"""
    LPSchemaContext

Model context passed to `apply_schema` by [`lp`](@ref) and [`lpiv`](@ref).
The pipe syntax `y|z` is rewritten to an [`AnchorTerm`](@ref) only in this
context, so `|` keeps its StatsModels meaning in formulas used by other
packages. Subtyping `StatisticalModel` keeps every schema rule that dispatches
on `StatisticalModel` in effect.
"""
abstract type LPSchemaContext <: StatisticalModel end

# In `lp` and `lpiv` formulas, `response | z` becomes `AnchorTerm(response, z)`: the
# response (possibly transformed, e.g. `leads(y)` or `cumul(y)`) is shifted to t+h while
# the anchor `z` stays at t.
function StatsModels.apply_schema(
        t::FunctionTerm{typeof(|)}, sch::StatsModels.Schema, ctx::Type{<:LPSchemaContext}
    )
    # The pipe operator in formulas: lhs | rhs
    # Convert to AnchorTerm(lhs, rhs, nothing)
    if length(t.args) != 2
        throw(ArgumentError("Pipe operator | requires exactly 2 arguments (got $(length(t.args)))"))
    end

    lhs, rhs = t.args

    # Apply schema to both sides
    lhs_term = StatsModels.apply_schema(lhs, sch, ctx)
    rhs_term = StatsModels.apply_schema(rhs, sch, ctx)

    # Return AnchorTerm
    return AnchorTerm{typeof(lhs_term), typeof(rhs_term)}(lhs_term, rhs_term, nothing)
end

"""
    AbstractLocalProjection

Supertype of local projection results: [`LocalProjection`](@ref) (OLS, from
[`lp`](@ref)) and [`LocalProjectionIV`](@ref) (IV, from [`lpiv`](@ref)). Each holds
one fitted Regress.jl model per horizon `0:horizon`.

Per-horizon models are reached with [`horizonmodel`](@ref).

The StatsAPI accessors on a local projection return one entry per horizon, with element
(or row) `h + 1` for horizon `h`: [`coef`](@ref), [`stderror`](@ref) and
[`confint`](@ref) for one coefficient (the `shock` keyword), and [`nobs`](@ref) for the
sample size, which is why `nobs` returns a `Vector{Int}` rather than a number.
[`coefnames`](@ref) is shared by all horizons.
"""
abstract type AbstractLocalProjection end

"""
    horizonmodel(lp::AbstractLocalProjection, h::Integer)

Return the fitted Regress.jl model for horizon `h`, where `0 ≤ h ≤ lp.horizon`.

The model supports the StatsAPI accessors (`coef`, `coefnames`, `coeftable`, `vcov`,
`stderror`, `nobs`, ...), and `coefnames(horizonmodel(lp, h)) == coefnames(lp)`. When the
horizon-0 response is itself a regressor (the shock, or a regressor entered at `t`), the
model at `h = 0` regresses that variable on itself; [`coef`](@ref) and
[`stderror`](@ref) report the exact values at that horizon instead.

Throws an `ArgumentError` when `h` is outside `0:lp.horizon`.

# Example
```julia
r = lp(@formula(leads(y) ~ x), df; horizon = 8)
m = horizonmodel(r, 4)
coeftable(m)
coef(m)[findfirst(==("x"), coefnames(m))]
```
"""
function horizonmodel(lp::AbstractLocalProjection, h::Integer)
    0 <= h <= lp.horizon ||
        throw(ArgumentError("horizon $h is outside the estimated horizons 0:$(lp.horizon)"))
    return lp.models[h + 1]
end

"""
    coefnames(lp::AbstractLocalProjection) -> Vector{String}

Coefficient names of the per-horizon models. Every horizon has the same right-hand
side, so one vector serves all horizons.
"""
StatsModels.coefnames(lp::AbstractLocalProjection) = lp.coef_names

"""
    nobs(lp::AbstractLocalProjection) -> Vector{Int}

Number of observations used at each horizon; element `h + 1` belongs to horizon `h`.
With `sample = :varying` the count typically falls as `h` grows; with `sample = :fixed`
all entries are equal.
"""
StatsBase.nobs(lp::AbstractLocalProjection) = [nobs(m) for m in lp.models]

"""
    LocalProjection

Stack of horizon-specific OLS models produced by [`lp`](@ref).
"""
struct LocalProjection{M <: OLSMatrixEstimator} <: AbstractLocalProjection
    models::Vector{M}
    horizon::Int
    response::Symbol
    shock::Symbol
    base_formula::FormulaTerm
    coef_names::Vector{String}  # Coefficient names (constant across all horizons)
    h0_identity::Union{Int, Nothing}  # index of the regressor equal to the h=0 response, if any
    sample::Symbol              # :varying (per-horizon rows) or :fixed (rows complete at all horizons)
    unit::Union{Symbol, Nothing}  # panel unit identifier column, if any
    time::Union{Symbol, Nothing}  # time column, if any
    weights::Union{Symbol, Nothing}  # observation weight column, if any
    data::NamedTuple            # input table in time order; cluster columns are read from it
    rows::Vector{BitVector}     # rows of `data` used at each horizon, element h + 1 for horizon h
    vcov_estimator::Any         # covariance estimator as given, with clusters named by column
end

function Base.show(io::IO, lp::LocalProjection)
    return print(io, "LocalProjection(horizon=0:$(lp.horizon), response=$(lp.response), shock=$(lp.shock))")
end

function Base.show(io::IO, ::MIME"text/plain", lp::LocalProjection)
    println(io, "LocalProjection")
    println(io, "  Response:   $(lp.response)")
    println(io, "  Shock:      $(lp.shock)")
    println(io, "  Horizon:    0:$(lp.horizon)")
    println(io, "  Formula:    $(lp.base_formula)")
    println(io, "  Coef names: $(lp.coef_names)")
    println(io, "  Sample:     $(lp.sample)")
    lp.unit === nothing || println(io, "  Unit:       $(lp.unit)")
    lp.time === nothing || println(io, "  Time:       $(lp.time)")
    lp.weights === nothing || println(io, "  Weights:    $(lp.weights)")
    println(io, "  Vcov:       $(repr(_vcov_estimator(lp)))")
    return println(io, "  Obs (h=0:$(lp.horizon)): $(join(nobs(lp), ", "))")
end

"""
    lp + vcov(estimator)

Apply a covariance estimator to all models in a LocalProjection using the `+` operator.
Returns a new LocalProjection with updated variance-covariance specification for each model.

This is consistent with Regress.jl's `model + vcov(estimator)` pattern and allows chainable
operations like `(lp + vcov(A)) + vcov(B)`.

Cluster estimators name their clusters by column of the data passed to [`lp`](@ref),
e.g. `lp + vcov(CR1(:id))`; each horizon is clustered on the rows it uses, and the result
displays the estimator as given.

# Arguments
- `lp::LocalProjection`: The local projection result
- `v::VcovSpec{V}`: A variance-covariance specification from `vcov(estimator)`

# Returns
A new `LocalProjection` with the vcov estimator applied to each underlying model.

# Example
```julia
lp_result = lp(@formula(leads(y) ~ x), df; horizon=12)

# Apply robust standard errors
lp_robust = lp_result + vcov(Bartlett{NeweyWest}())

# Coefficients unchanged, but models now have HAC vcov
@assert coef(lp_result) == coef(lp_robust)
```
"""
function Base.:+(lp::LocalProjection, v::VcovSpec)
    models = _apply_vcov(lp, v.source)
    return LocalProjection{eltype(models)}(
        models, lp.horizon, lp.response, lp.shock, lp.base_formula, lp.coef_names,
        lp.h0_identity, lp.sample, lp.unit, lp.time, lp.weights, lp.data, lp.rows,
        v.source
    )
end

"""
    _apply_vcov(lp, estimator) -> Vector

The horizon models of `lp` with `estimator` applied, each through
[`_horizon_vcov`](@ref).
"""
function _apply_vcov(lp::AbstractLocalProjection, estimator)
    return [
        m + vcov(_horizon_vcov(estimator, lp, h))
            for (h, m) in zip(0:lp.horizon, lp.models)
    ]
end

"""
    _horizon_vcov(estimator, lp, h)

The covariance estimator for the model at horizon `h`: [`_rows_vcov`](@ref) on the
rows used at horizon `h`.
"""
function _horizon_vcov(estimator, lp::AbstractLocalProjection, h::Integer)
    return _rows_vcov(estimator, lp, lp.rows[h + 1], "at horizon $h")
end

"""
    _rows_vcov(estimator, lp, rows, at)

The covariance estimator for observations `rows` (a mask over the rows of `lp.data`).
Estimators that name columns, `CR1(:id)`, `CR1((:id, :t))` or
`DriscollKraay(K; tis = :t, iis = :id)`, become the same estimator built from those
columns of `lp.data`, restricted to `rows`. Other estimators are returned unchanged.
`at` describes the rows in error messages.

Estimators that hold one value per observation (cluster vectors, Driscoll-Kraay index
vectors) are an error: each horizon uses its own rows, and with `time` the rows are
reordered, so no single vector lines up with every horizon.
"""
_rows_vcov(estimator, lp::AbstractLocalProjection, rows::BitVector, at) = estimator

function _rows_vcov(estimator::CR, lp::AbstractLocalProjection, rows::BitVector, at)
    names = clusters(estimator)
    names isa Tuple{Vararg{Symbol}} || throw(
        ArgumentError(
            "$(sprint(show, estimator)) holds one cluster value per observation, but each " *
                "horizon of a local projection uses its own rows; name the cluster columns " *
                "instead, e.g. `$(nameof(typeof(estimator)))(:id)`"
        )
    )
    groups = map(name -> _rows_column(lp, name, "cluster", rows, at), names)
    return _rebuild_cluster(estimator, groups)
end

# Values of column `name` of `lp.data` on `rows`.
function _rows_column(lp::AbstractLocalProjection, name::Symbol, role, rows::BitVector, at)
    haskey(lp.data, name) || throw(ArgumentError("$role column `$name` is not in the data"))
    g = lp.data[name][rows]
    any(_isunavailable, g) && throw(
        ArgumentError("$role column `$name` contains missing or NaN values in the rows used $at")
    )
    return g
end

_rebuild_cluster(::CR0, groups::Tuple) = CR0(groups)
_rebuild_cluster(::CR1, groups::Tuple) = CR1(groups)
_rebuild_cluster(::CR2, groups::Tuple) = CR2(groups)
_rebuild_cluster(::CR3, groups::Tuple) = CR3(groups)
_rebuild_cluster(::Cluster, groups::Tuple) = Cluster(groups)

# Period codes come from the time grid of the whole table, shifted so that the first
# period among `rows` has code 1: a period with no rows keeps its place as a zero
# period sum, and the kernel weights depend on the distance between codes.
function _rows_vcov(estimator::DriscollKraay, lp::AbstractLocalProjection, rows::BitVector, at)
    tis, iis = timeindex(estimator), unitindex(estimator)
    tis isa Symbol && iis isa Symbol || throw(
        ArgumentError(
            "this DriscollKraay estimator holds one time and unit index per observation, " *
                "but each horizon of a local projection uses its own rows; name the " *
                "columns instead, e.g. `DriscollKraay(K; tis = :t, iis = :id)`"
        )
    )
    t = _rows_column(lp, tis, "time index", rows, at)
    u = _rows_column(lp, iis, "unit index", rows, at)
    grid = sort!(unique(filter(!_isunavailable, lp.data[tis])))
    codes = [searchsortedfirst(grid, v) for v in t]
    codes .-= minimum(codes) - 1
    return DriscollKraay(
        timekernel(estimator), Clustering(codes, maximum(codes)), u;
        correction = CovarianceMatrices.correction(estimator)
    )
end

# `x` as a `Vector{Float64}` with `NaN` in place of `missing`.
_nan_floats(x::AbstractVector)::Vector{Float64} = map(v -> ismissing(v) ? NaN : Float64(v), x)

"""
    _create_cumulative(y::AbstractVector, h::Int) -> Vector{Float64}

Helper function to compute cumulative sum from t to t+h for each observation.
Returns sum_{j=0}^{h} y_{t+j}.

At h=0, returns y itself (converted to Float64).
At h=1, returns y_t + y_{t+1}.
At h=2, returns y_t + y_{t+1} + y_{t+2}, etc.

NaN values are returned when:
- The sum cannot be computed (at the end of the series)
- Any component y_{t+j} is missing or NaN

# Returns
- `Vector{Float64}`: Type-stable Float64 vector with NaN at boundaries
"""
function _create_cumulative(y::AbstractVector, h::Int)::Vector{Float64}
    n = length(y)
    y_float = _nan_floats(y)

    # Fast path for h=0
    h == 0 && return y_float

    result = Vector{Float64}(undef, n)
    @inbounds for t in 1:n
        if t + h > n
            result[t] = NaN
        else
            # Sum from t to t+h (inclusive, so h+1 values total)
            cumsum_val = 0.0
            all_valid = true
            for j in 0:h
                val = y_float[t + j]
                if isnan(val)
                    all_valid = false
                    break
                end
                cumsum_val += val
            end
            result[t] = all_valid ? cumsum_val : NaN
        end
    end

    return result
end

"""
    _create_anchored(y::AbstractVector, z::AbstractVector, h::Int) -> Vector{Float64}

Helper function to compute anchored response: y_{t+h} - z_t for each observation.

At h=0, returns y_t - z_t (both at time t).
At h=1, returns y_{t+1} - z_t (y shifted forward, z stays at t).
At h=2, returns y_{t+2} - z_t, etc.

The key difference from standard lead:
- Standard lead: y_{t+h} evolves freely
- Anchored: y_{t+h} - z_t measures deviation from anchor z_t

NaN values are returned when:
- Cannot compute lead (at the end of the series)
- Either y_{t+h} or z_t is missing or NaN, as in `anchor(y, lag(y))`, whose anchor
  `lag(y)` is `missing` in the first row

# Returns
- `Vector{Float64}`: Type-stable Float64 vector with NaN at boundaries
"""
function _create_anchored(y::AbstractVector, z::AbstractVector, h::Int)::Vector{Float64}
    n = length(y)
    length(z) == n || throw(ArgumentError("y and z must have same length"))
    return lead(_nan_floats(y), h, default = NaN) .- _nan_floats(z)
end

"""

(term::AbstractTerm)

Recursively extract base variable names from a term, stripping away
function transformations like lag(), lead(), cumul().

Returns a vector of Symbol representing the raw variables referenced.

# Examples
```julia
_extract_base_variables(Term(:x))                    # [:x]
_extract_base_variables(FunctionTerm(lag, [:x, 4])) # [:x]  (strips lag)
```
"""
# Specialized methods for specific term types
function _extract_base_variables(
        t::Union{
            Term, StatsModels.ContinuousTerm, StatsModels.CategoricalTerm,
        }
    )
    return [t.sym]
end
_extract_base_variables(::ConstantTerm) = Symbol[]
_extract_base_variables(t::CumulTerm) = _extract_base_variables(t.term)
_extract_base_variables(t::LeadTerm) = _extract_base_variables(t.term)
function _extract_base_variables(t::AnchorTerm)
    return unique(vcat(_extract_base_variables(t.response), _extract_base_variables(t.anchor)))
end

function _extract_base_variables(ft::FunctionTerm)
    # For lag/lead/cumul/leads, extract the base variable (first argument)
    if ft.f in (lag, lead, cumul, leads)
        return _extract_base_variables(ft.args[1])
    elseif ft.f === anchor
        # For anchor, extract both response and anchor variables
        length(ft.args) >= 2 || return StatsModels.termvars(ft)
        return unique(
            vcat(
                _extract_base_variables(ft.args[1]),
                _extract_base_variables(ft.args[2])
            )
        )
    else
        # For other functions, use termvars
        return StatsModels.termvars(ft)
    end
end

function _extract_base_variables(terms::Tuple)
    # For RHS tuple of terms
    all_vars = Symbol[]
    for t in terms
        append!(all_vars, _extract_base_variables(t))
    end
    return unique(all_vars)
end

function _extract_base_variables(ft::FormulaTerm)
    return unique(
        vcat(
            _extract_base_variables(ft.lhs),
            _extract_base_variables(ft.rhs)
        )
    )
end

# InteractionTerm and other composite terms
function _extract_base_variables(t::StatsModels.InteractionTerm)
    all_vars = Symbol[]
    for component in t.terms
        append!(all_vars, _extract_base_variables(component))
    end
    return unique(all_vars)
end

"""
    _split_rhs(rhs) -> (exo, ivs)

Split an unapplied formula RHS into exogenous terms and `(endogenous ~ instruments)` terms.
"""
function _split_rhs(rhs)
    terms = rhs isa Tuple ? rhs : (rhs,)
    exo = Any[t for t in terms if !(t isa FormulaTerm)]
    ivs = FormulaTerm[t for t in terms if t isa FormulaTerm]
    return exo, ivs
end

_is_fe(t) = t isa FunctionTerm{typeof(fe)}
_has_fe(t) = _is_fe(t)
_has_fe(t::StatsModels.InteractionTerm) = any(_has_fe, t.terms)
_has_fe(t::FormulaTerm) = any(_has_fe, _split_rhs(t.lhs)[1]) || any(_has_fe, _split_rhs(t.rhs)[1])

"""
    _fe_columns(exo, ivs) -> Vector{Symbol}

Columns named by the `fe(column)` terms among the exogenous terms `exo`. Fixed effects
interacted with other terms, or inside `(endogenous ~ instruments)` terms, are errors.
"""
function _fe_columns(exo, ivs)
    for t in Iterators.flatten((exo, ivs))
        !_is_fe(t) && _has_fe(t) && throw(
            ArgumentError(
                "fixed effects must appear as separate `fe(column)` terms among the " *
                    "exogenous regressors (got `$t`)"
            )
        )
    end
    return Symbol[Symbol(only(t.args)) for t in exo if _is_fe(t)]
end

"""
    _extract_all_vars_from_formula(formula::FormulaTerm) -> Vector{Symbol}

Extract all variable symbols from formula, including those nested in IV specs.
"""
function _extract_all_vars_from_formula(formula::FormulaTerm)
    all_vars = Symbol[]
    append!(all_vars, StatsModels.termvars(formula.lhs))
    exo, ivs = _split_rhs(formula.rhs)
    for term in exo
        append!(all_vars, StatsModels.termvars(term))
    end
    for term in ivs
        append!(all_vars, StatsModels.termvars(term.lhs))
        append!(all_vars, StatsModels.termvars(term.rhs))
    end
    return unique(all_vars)
end

"""
    _response_variable(lhs) -> Symbol

Name of the response variable, given the tuple returned by [`_unwrap_lhs`](@ref).
"""
function _response_variable(lhs)
    is_anchor, is_cumulative, is_leads, anchor_term, cumul_term, leads_term = lhs
    is_anchor && return _extract_single_response(anchor_term.response, "anchor() response term")
    is_cumulative && return _extract_single_response(cumul_term, "cumul() term")
    is_leads && return _extract_single_response(leads_term, "leads() term")
    throw(
        ArgumentError(
            "the response must use leads(), cumul(), anchor(), or the y|z syntax, " *
                "e.g. `leads(y) ~ x`"
        )
    )
end

"""
    _float_columns(cols) -> Matrix{Float64}

Convert model columns to a `Float64` matrix, mapping `missing` (from `lag`) to `NaN`.
"""
function _float_columns(cols)
    M = map(v -> ismissing(v) ? NaN : Float64(v), cols)
    return M isa AbstractMatrix ? Matrix{Float64}(M) : reshape(Vector{Float64}(M), :, 1)
end

"""
    _model_columns(t, data, groups) -> Matrix{Float64}

Model columns of the schema-applied term `t`, computed separately on each block of rows
in `groups` (the units of a panel) and stacked, so leads, lags and cumulative sums never
cross from one unit into the next.
"""
function _model_columns(t, data, groups)
    length(groups) == 1 && return _float_columns(StatsModels.modelcols(t, data))
    blocks = [
        _float_columns(StatsModels.modelcols(t, map(c -> view(c, g), data)))
            for g in groups
    ]
    return reduce(vcat, blocks)::Matrix{Float64}
end

"""
    _term_columns(terms, data, groups, nrows) -> (Matrix{Float64}, Vector{String})

Columns and coefficient names of schema-applied `terms`, without an intercept.
"""
_coefname_vector(t) = (n = StatsModels.coefnames(t); n isa AbstractVector ? n : [n])

function _term_columns(terms, data, groups, nrows::Integer)
    names = String[]
    cols = Matrix{Float64}[]
    for t in terms
        push!(cols, _model_columns(t, data, groups))
        append!(names, _coefname_vector(t))
    end
    isempty(cols) && return Matrix{Float64}(undef, nrows, 0), names
    return reduce(hcat, cols)::Matrix{Float64}, names
end

"""
    _missing_to_nan(tbl, vars, categorical = ()) -> Tables.ColumnTable

Copy of `tbl` in which every numeric column among `vars` that admits `missing` is a
`Float64` column with `NaN` in place of `missing`. StatsModels cannot build model
columns that contain `missing`, while `NaN` rows are excluded per horizon by
[`_lp_estimate_horizons`](@ref).

Categorical columns, the non-numeric ones and those named in `categorical` (the keys of
`contrasts`), must not contain `missing`, and those named in `categorical` must not
contain `NaN`: their model columns have no `NaN` to mark the row as unavailable, and a
`NaN` would become a category of its own.
"""
function _missing_to_nan(tbl, vars, categorical = ())
    cols = map(keys(tbl), values(tbl)) do name, col
        name in vars || return col
        if name in categorical
            any(_isunavailable, col) && throw(
                ArgumentError(
                    "variable `$name`, coded as categorical by `contrasts`, contains " *
                        "missing or NaN values; remove or recode them before estimation"
                )
            )
            return col
        end
        if nonmissingtype(eltype(col)) <: Number
            return Missing <: eltype(col) ? map(v -> ismissing(v) ? NaN : Float64(v), col) : col
        end
        any(ismissing, col) && throw(
            ArgumentError(
                "categorical variable `$name` contains missing values; " *
                    "remove or recode them before estimation"
            )
        )
        return col
    end
    return NamedTuple{keys(tbl)}(cols)
end

_isunavailable(v) = ismissing(v) || (v isa AbstractFloat && isnan(v))

# A coefficient is selected by its name, as a `Symbol` or as the `String` that
# `coefnames` returns.
const _CoefName = Union{Symbol, AbstractString}

# Keys of `contrasts` must be variables of the formula, so a misspelled name is an error.
function _check_contrasts(contrasts, all_vars)
    for k in keys(contrasts)
        k in all_vars || throw(
            ArgumentError(
                "contrasts given for `$k`, which is not a variable of the formula; " *
                    "variables: $(join(all_vars, ", "))"
            )
        )
    end
    return contrasts
end

"""
    _panel_order(tbl, unit, time) -> (Tables.ColumnTable, Vector{UnitRange{Int}}, perm)

Sort the rows of `tbl` by `unit` and `time` and return the sorted table, the row range
of each unit, and the permutation `perm` such that row `i` of the sorted table is row
`perm[i]` of `tbl`. Without `time`, rows keep their order and form a single block.

Within a unit, consecutive rows must be consecutive periods of the time grid formed by
all values of `time` in the data. A repeated `(unit, time)` pair, or a unit that skips a
period present elsewhere in the data, is an error: leads and lags would otherwise shift
across the missing period.
"""
function _panel_order(tbl, unit, time)
    Base.require_one_based_indexing(values(tbl)...)
    nrows = isempty(tbl) ? 0 : length(first(tbl))
    if time === nothing
        unit === nothing || throw(
            ArgumentError(
                "`unit` requires `time`: rows are ordered by time within each unit"
            )
        )
        return tbl, [1:nrows], Base.OneTo(nrows)
    end
    for (kw, name) in ((:unit, unit), (:time, time))
        name === nothing && continue
        haskey(tbl, name) ||
            throw(ArgumentError("$kw column `$name` is not in the data"))
        any(_isunavailable, tbl[name]) && throw(
            ArgumentError("$kw column `$name` contains missing or NaN values")
        )
    end
    times = tbl[time]
    units = unit === nothing ? fill(nothing, nrows) : tbl[unit]
    perm = unit === nothing ? sortperm(times) : sortperm(collect(zip(units, times)))
    if perm != 1:nrows
        tbl = map(c -> c[perm], tbl)
        times, units = times[perm], units[perm]
    end

    grid = sort!(unique(times))
    period = Dict(t => i for (i, t) in pairs(grid))
    groups = UnitRange{Int}[]
    start = 1
    for i in 2:(nrows + 1)
        if i > nrows || !isequal(units[i], units[start])
            push!(groups, start:(i - 1))
            start = i
            continue
        end
        in_unit = unit === nothing ? "" : " in unit $(repr(units[i]))"
        step = period[times[i]] - period[times[i - 1]]
        step == 0 && throw(
            ArgumentError("time $(repr(times[i])) appears in more than one row$in_unit")
        )
        step == 1 || throw(
            ArgumentError(
                "no row at time $(repr(grid[period[times[i - 1]] + 1]))$in_unit, " *
                    "between $(repr(times[i - 1])) and $(repr(times[i])); add a row " *
                    "with missing values for that period so leads and lags do not skip it"
            )
        )
    end
    return tbl, groups, perm
end

"""
    _weight_column(tbl, name) -> Union{Vector{Float64}, Nothing}

The observation weights in column `name` of `tbl`, as `Float64` with `NaN` in place of
`missing`, or `nothing` when `name` is `nothing`. A `missing` or `NaN` weight makes its
row unavailable at every horizon. Weights must be numeric, and the available ones
finite and nonnegative; a zero weight drops the row from the fit, as in Regress.
"""
_weight_column(tbl, ::Nothing) = nothing
function _weight_column(tbl, name::Symbol)
    haskey(tbl, name) || throw(ArgumentError("weights column `$name` is not in the data"))
    col = tbl[name]
    nonmissingtype(eltype(col)) <: Real || throw(
        ArgumentError("weights column `$name` must be numeric (got eltype $(eltype(col)))")
    )
    w = _nan_floats(col)
    any(v -> !isnan(v) && (v < 0 || isinf(v)), w) && throw(
        ArgumentError("weights column `$name` contains negative or infinite values")
    )
    return w
end

"""
    _subset_mask(subset, nrows, perm) -> Union{BitVector, Nothing}

The estimation-sample mask `subset`, given in the caller's row order, permuted into the
panel order of [`_panel_order`](@ref), or `nothing` when `subset` is `nothing`. As in
Regress, `missing` counts as `false`. `subset` must have one `Bool` or `missing` entry
per row of the data.
"""
_subset_mask(::Nothing, nrows, perm) = nothing
function _subset_mask(subset::AbstractVector, nrows, perm)
    Base.require_one_based_indexing(subset)
    length(subset) == nrows || throw(
        ArgumentError(
            "data has $nrows rows but `subset` has $(length(subset)) elements"
        )
    )
    all(x -> x isa Bool || ismissing(x), subset) || throw(
        ArgumentError(
            "`subset` must contain only `true`, `false` or `missing` " *
                "(got eltype $(eltype(subset)))"
        )
    )
    return BitVector(coalesce(subset[i], false) for i in perm)
end

"""
    _select_shock(shock, coef_names, endo_names) -> Symbol

Validate a user-supplied `shock`, or pick the default: the first endogenous regressor
if there is one, otherwise the first coefficient other than the intercept.
"""
function _select_shock(shock, coef_names, endo_names)
    if shock === nothing
        candidates = isempty(endo_names) ? filter(!=("(Intercept)"), coef_names) : endo_names
        isempty(candidates) && throw(
            ArgumentError(
                "cannot select a default shock: the model has no regressor besides the " *
                    "intercept; add a regressor or pass `shock`"
            )
        )
        return Symbol(first(candidates))
    end
    Symbol(shock) in Symbol.(coef_names) || throw(
        ArgumentError(
            "shock `$shock` is not a coefficient of the model; " *
                "available coefficients: $(join(coef_names, ", "))"
        )
    )
    return Symbol(shock)
end

"""
    _lp_design(formula, data, horizon, shock, instrumented::Bool, unit, time;
        weights, subset, contrasts)

Parse `formula` and build the matrices shared by every horizon of [`lp`](@ref) and
[`lpiv`](@ref). `instrumented` states whether `(endogenous ~ instruments)` terms are
required (`lpiv`) or forbidden (`lp`). `unit` and `time` name the panel columns, or are
`nothing`; see [`_panel_order`](@ref). `weights` names the observation weight column, or
is `nothing`; see [`_weight_column`](@ref). `subset` is the estimation-sample mask in
the caller's row order, or `nothing`; see [`_subset_mask`](@ref). `contrasts` maps
variables of the formula to StatsModels contrasts or term types, as schema hints; see
[`_missing_to_nan`](@ref) for the columns it codes as categorical.

Returns a `NamedTuple` with the regressor matrix `X = [exogenous endogenous]`, the
instrument matrix `Z = [exogenous instruments]` (equal to `X` without instruments),
coefficient, endogenous and instrument names, the response name, the unwrapped LHS,
whether the coefficients include `(Intercept)`, the columns named by `fe(column)` terms
(time-ordered, one vector per fixed effect), the data as a `Tables.ColumnTable` in time
order, the row range of each unit, the weights and the subset mask in time order
(`nothing` without `weights` or `subset`), and the validated shock. With fixed effects the
intercept is dropped: the fixed effects absorb it.

Rows are never dropped here: leads must be computed on the full table. `missing` in
numeric columns becomes `NaN` and is excluded per horizon by
[`_lp_estimate_horizons`](@ref).
"""
function _lp_design(
        formula::FormulaTerm, data, horizon::Integer, shock, instrumented::Bool, unit, time;
        weights, subset, contrasts
    )
    horizon < 0 && throw(ArgumentError("horizon must be non-negative (got $horizon)"))
    Tables.istable(data) || throw(
        ArgumentError(
            "data must be a Tables.jl table, e.g. a DataFrame or a NamedTuple of vectors " *
                "(got $(typeof(data)))"
        )
    )
    all_vars = _extract_all_vars_from_formula(formula)
    _check_contrasts(contrasts, all_vars)
    coltbl = Tables.columntable(data)
    nrows_data = isempty(coltbl) ? 0 : length(first(coltbl))
    tbl, groups, perm = _panel_order(coltbl, unit, time)
    w = _weight_column(tbl, weights)
    mask = _subset_mask(subset, nrows_data, perm)
    tbl = _missing_to_nan(tbl, all_vars, keys(contrasts))

    exo_raw, iv_raw = _split_rhs(formula.rhs)
    fe_names = _fe_columns(exo_raw, iv_raw)
    for name in fe_names
        haskey(tbl, name) ||
            throw(ArgumentError("fixed effect column `$name` is not in the data"))
        any(_isunavailable, tbl[name]) && throw(
            ArgumentError("fixed effect column `$name` contains missing or NaN values")
        )
    end
    if !isempty(fe_names)
        # The fixed effects absorb the intercept
        filter!(t -> !_is_fe(t) && !(t isa ConstantTerm), exo_raw)
        pushfirst!(exo_raw, ConstantTerm(0))
    end
    if instrumented
        isempty(iv_raw) && throw(
            ArgumentError(
                "lpiv requires an `(endogenous ~ instruments)` term, e.g. `leads(y) ~ (x ~ z)`"
            )
        )
    else
        isempty(iv_raw) || throw(
            ArgumentError(
                "lp does not accept `(endogenous ~ instruments)` terms; " *
                    "use `lpiv(TSLS(), formula, data; horizon)` for IV local projections"
            )
        )
    end

    sch = StatsModels.schema(formula, tbl, Dict{Symbol, Any}(contrasts))

    lhs = _unwrap_lhs(StatsModels.apply_schema(formula.lhs, sch, LPSchemaContext))
    response = _response_variable(lhs)
    nrows = length(tbl[response])

    isempty(StatsModels.termvars(formula.rhs)) &&
        throw(ArgumentError("formula must contain at least one regressor"))

    # Exogenous regressors, including the intercept unless the formula removes it
    exo_rhs = isempty(exo_raw) ? ConstantTerm(1) : Tuple(exo_raw)
    exo_f = StatsModels.apply_schema(FormulaTerm(Term(response), exo_rhs), sch, StatisticalModel)
    X_exo = _model_columns(exo_f.rhs, tbl, groups)
    exo_names = Vector{String}(_coefname_vector(exo_f.rhs))

    endo_terms = AbstractTerm[]
    instr_terms = AbstractTerm[]
    for t in iv_raw
        for e in (t.lhs isa Tuple ? t.lhs : (t.lhs,))
            push!(endo_terms, StatsModels.apply_schema(e, sch, LPSchemaContext))
        end
        for z in (t.rhs isa Tuple ? t.rhs : (t.rhs,))
            push!(instr_terms, StatsModels.apply_schema(z, sch, LPSchemaContext))
        end
    end
    X_endo, endo_names = _term_columns(endo_terms, tbl, groups, nrows)
    Z_instr, instr_names = _term_columns(instr_terms, tbl, groups, nrows)
    length(instr_names) >= length(endo_names) || throw(
        ArgumentError(
            "Not enough instruments: $(length(instr_names)) < $(length(endo_names)) " *
                "(order condition violated)"
        )
    )

    coef_names = vcat(exo_names, endo_names)
    isempty(coef_names) && throw(
        ArgumentError("formula must contain at least one regressor besides fixed effects")
    )
    return (;
        X = hcat(X_exo, X_endo)::Matrix{Float64},
        Z = hcat(X_exo, Z_instr)::Matrix{Float64},
        coef_names, endo_names, instr_names, response, lhs,
        has_intercept = "(Intercept)" in coef_names,
        fe = [tbl[name] for name in fe_names],
        data = tbl, groups, weights = w, subset = mask,
        shock = _select_shock(shock, coef_names, endo_names),
    )
end

# Regress uses `has_intercept` for the TSS behind R², the model F-test DOF and the
# first-stage regressions of `first_stage`/`weakivtest`. `coefnames` names the columns of
# `X`, so `coefnames(horizonmodel(lp, h)) == coefnames(lp)`. `fe` is `nothing` or a tuple
# of group vectors aligned with the rows of `X`, and `weights` is `nothing` or a vector
# aligned with them.
# `options` are fit options given to `lp`/`lpiv`, passed to Regress unchanged so that an
# unknown or unsupported one fails with Regress's own error.
function _fit_horizon(
        ::Nothing, X, Z, y, n_endogenous, has_intercept, coefnames, fe, weights; options...
    )
    return ols(X, y; has_intercept, coefnames, fe, weights, options...)
end
function _fit_horizon(
        estimator, X, Z, y, n_endogenous, has_intercept, coefnames, fe, weights; options...
    )
    return iv(
        estimator, collect(Z), collect(X), collect(y);
        has_intercept, n_endogenous, coefnames, fe, weights, options...
    )
end

# Keywords of Regress's matrix fits that `lp`/`lpiv` set from the formula and data.
const _RESERVED_FIT_OPTIONS = (:fe, :has_intercept, :coefnames, :n_endogenous)

function _check_fit_options(options)
    for k in keys(options)
        k in _RESERVED_FIT_OPTIONS && throw(
            ArgumentError("`$k` is set from the formula and cannot be passed as a fit option")
        )
    end
    return NamedTuple(options)
end

"""
    _lp_estimate_horizons(estimator, X, Z, n_endogenous, has_intercept, coef_names, fe,
        lhs, data, groups, horizon, sample; weights, subset, options)

Fit one model per horizon `0:horizon` and return the models, the rows each model was
fitted on, and the index of the column of `X` that equals the horizon-0 response on the
horizon-0 rows (`nothing` when no column does; see [`_h0_identity`](@ref)): OLS when `estimator === nothing`, otherwise
`Regress.iv(estimator, ...)`. With `sample = :varying`, each horizon uses the rows where
`X`, `Z` and the transformed response at that horizon are all non-`NaN`; with
`sample = :fixed`, every horizon uses the rows where they are non-`NaN` at all horizons.
A `NaN` in `weights` (a vector aligned with the rows of `X`, or `nothing`) makes its row
unavailable at every horizon, and so does a `false` in `subset` (a `BitVector` aligned
with the rows of `X`, or `nothing`); the response is still computed on every row, so
leads read past the rows `subset` excludes. Regress then drops the rows with zero weight, and the
rows of fixed-effect singletons unless `options` contains `drop_singletons = false`.
The response is computed within each block of rows in `groups`. `has_intercept` tells
Regress whether `X` contains an intercept column; `coef_names` names the columns of `X`.
`fe` holds one group vector per absorbed fixed effect, aligned with the rows of `X`; each
horizon absorbs them on its own rows. `options` are passed to every horizon's fit.

`X` and `Z` are typed `Matrix{Float64}` so the loop infers concretely despite the
abstract return types of StatsModels.
"""
function _lp_estimate_horizons(
        estimator, X::Matrix{Float64}, Z::Matrix{Float64}, n_endogenous::Int,
        has_intercept::Bool, coef_names::Vector{String}, fe::AbstractVector, lhs, data,
        groups, horizon::Integer, sample::Symbol;
        weights::Union{Vector{Float64}, Nothing} = nothing,
        subset::Union{BitVector, Nothing} = nothing, options::NamedTuple = (;)
    )
    sample in (:varying, :fixed) || throw(
        ArgumentError("sample must be :varying or :fixed (got $(repr(sample)))")
    )
    complete_xz = vec(all(!isnan, X, dims = 2)) .& vec(all(!isnan, Z, dims = 2))
    weights === nothing || (complete_xz .&= .!isnan.(weights))
    subset === nothing || (complete_xz .&= subset)
    # Vector{Float64}: modelcols may return a ShiftedArray or contain `missing`
    ys = [
        _model_columns(_build_lhs_for_horizon(h, lhs...), data, groups)[:, 1]
            for h in 0:horizon
    ]
    rows = [complete_xz .& .!isnan.(y) for y in ys]
    if sample === :fixed
        common = reduce(.&, rows)
        any(common) || throw(
            ArgumentError("No observations are complete at every horizon 0:$horizon")
        )
        fill!(rows, common)
    end

    function _estimate_horizon(h)
        r, y_h = rows[h + 1], ys[h + 1]
        any(r) ||
            throw(ArgumentError("No complete observations available for horizon $h"))
        fe_h = isempty(fe) ? nothing : Tuple(g[r] for g in fe)
        w_h = weights === nothing ? nothing : weights[r]
        m = _fit_horizon(
            estimator, view(X, r, :), view(Z, r, :), view(y_h, r), n_endogenous,
            has_intercept, coef_names, fe_h, w_h; options...
        )
        # Regress drops the rows with zero weight, and those of fixed-effect singletons
        # unless `drop_singletons = false`; `rows` must hold the rows the model was fitted on, because cluster
        # columns and the moments of one-standard-deviation responses are read from them.
        # A new vector is assigned: with `sample = :fixed` every element is `common`.
        used = falses(length(r))
        used[Regress.esample(m, findall(r))] .= true
        rows[h + 1] = used
        return m
    end

    first_model = _estimate_horizon(0)
    models = Vector{typeof(first_model)}(undef, horizon + 1)
    models[1] = first_model
    for h in 1:horizon
        models[h + 1] = _estimate_horizon(h)
    end
    return models, rows, _h0_identity(X, coef_names, ys[1], rows[1])
end

"""
    _h0_identity(X, coef_names, y0, rows0) -> Union{Int, Nothing}

The index of the column of `X` equal to the horizon-0 response `y0` on the rows `rows0`,
or `nothing` when no column is. The intercept is never matched. Such a column is the
shock or a regressor entered at `t` that is also the response (`leads(y)` or `cumul(y)`
with `y` among the regressors): the horizon-0 regression then fits exactly, with
coefficient 1 on that column, 0 on every other, and no sampling error. The columns are
compared before any fixed effect is absorbed, so equal columns stay equal after it.
"""
function _h0_identity(X::Matrix{Float64}, coef_names::Vector{String}, y0, rows0)
    y = view(y0, rows0)
    return findfirst(
        j -> coef_names[j] != "(Intercept)" && view(X, rows0, j) == y, axes(X, 2)
    )
end

"""
    lp(formula, data; horizon, shock=nothing, sample=:varying, unit=nothing, time=nothing,
       weights=nothing, subset=nothing, contrasts=Dict(), options...) -> LocalProjection

Estimate OLS local projections from horizon 0 to `horizon`, one regression per horizon.

`data` is any Tables.jl table. Numeric columns enter as continuous variables; other
columns (strings, `CategoricalArray`s) enter as categorical variables through
StatsModels contrasts. `contrasts` sets the coding of a variable, as in
`Regress.ols(df, formula; contrasts)`: `contrasts = Dict(:month => DummyCoding())` codes
the integer column `month` as categorical, and `DummyCoding(base = 12)` changes its base
level (LocalProjections re-exports the StatsModels coding types). Each key must be a
variable of the formula. A variable coded as categorical must not contain `missing` or
`NaN`.

Without `time`, row order is time order. With `time = :t`, rows are sorted by the
column `t` first, and a time value that appears twice is an error. For a panel, `unit`
names the column identifying the cross-sectional unit (it requires `time`): rows are
sorted by unit and time, and leads, lags, cumulative sums and anchors are computed
within each unit, so no value is shifted from one unit into another. The time values
found anywhere in the data form the time grid; a unit that skips a period of that grid
between its first and last observation is an error (add a row with missing values for
the period instead). Units may start and end at different times. A single series has no
other units to reveal a skipped period, so its rows are taken as consecutive.

Fixed effects are absorbed with `fe(column)` terms, e.g. `leads(y) ~ x + fe(id)` or
`leads(y) ~ x + fe(id) + fe(t)`: each horizon demeans the response and the regressors on
the groups among its own rows, the model has no intercept, and the absorbed levels enter
the degrees of freedom and the small-sample factor of clustered standard errors (a fixed
effect nested in the cluster counts once). As in Regress, each horizon drops the rows of
groups with a single observation among its rows; `drop_singletons = false` keeps them.
A singleton is fitted exactly, so dropping it leaves the coefficients unchanged and
changes the observation count, the degrees of freedom and the standard errors. A
fixed-effect column must not contain `missing` or `NaN`. Alternatively, a categorical control
(`leads(y) ~ x + id` with `id` a string or `CategoricalArray` column) estimates one
dummy per unit; the shock coefficient is the same.

The response must be written with `leads(y)`, `cumul(y)`, `anchor(y, z)` or the pipe
syntax `y|z`. `shock` names the coefficient whose path is reported by
[`coef`](@ref) and [`summarize`](@ref); by default it is the first regressor other
than the intercept. A `shock` that is not a coefficient of the model is an error.

Rows are kept in place, and `missing` or `NaN` values exclude a row only from the
horizons that need them. With `sample = :varying` (the default), horizon `h` uses the
rows where the regressors and the response at `t + h` are available, so the sample
shrinks as `h` grows. With `sample = :fixed`, every horizon uses the rows that are
available at all horizons `0:horizon`. The per-horizon sample sizes are shown when the
result is displayed.

`weights = :w` fits every horizon by weighted least squares with the column `w` of
`data` as observation weights, as `Regress.ols(df, formula; weights = :w)` does. The
weights must be finite and nonnegative. A `missing` or `NaN` weight makes its row
unavailable at every horizon, and a zero weight drops the row from the fit. Standard
errors treat the weights as sampling weights, and rescaling them leaves the estimates
and standard errors unchanged. With `normalization = UnitStd()`, the shock standard deviation is the
weighted one (see [`shockstd`](@ref)).

`subset` restricts the estimation sample: a vector with one entry per row of `data`, in
the order of `data`, where `true` keeps the row as an observation `t` and `false` or
`missing` excludes it at every horizon, as in `Regress.ols(df, formula; subset)`. Leads,
lags, `cumul` and `anchor` are still computed on all rows, so the response of an
included period `t` at horizon `h` is read from `t + h` even when that period is
excluded. Filtering `data` first is different: the removed rows are gone, and in a
single series the leads of the remaining rows would then skip over them. With
`sample = :fixed`, the common sample is taken within `subset`.

Standard errors use `HC1()` by default and, with `unit`, are clustered by unit
(`CR1(unit)`). `result + vcov(estimator)` replaces the estimator. Cluster estimators
name their clusters by column, e.g. `CR1(:id)` or `CR1((:id, :t))`; any column of `data`
can be named, and each horizon is clustered on the rows it uses. Driscoll-Kraay
standard errors name the time and unit columns the same way, e.g.
`result + vcov(DriscollKraay(Bartlett(4); tis = :t, iis = :id))`; a period with no rows at
some horizon still counts in the distance between periods. Estimators that hold one value
per observation, such as `CR1(groups)` with a vector, are an error.

Other keywords are fit options passed to `Regress.ols(X, y; ...)` at every horizon:
`fe_tol`, `fe_maxiter`, `drop_singletons`, `dof_add`, `collinearity`, `collinearity_tol`
and `factorization`, with Regress's meanings and defaults. A keyword Regress does not
accept is an error, and so are `fe`, `has_intercept` and `coefnames`, which `lp` sets
itself.

For instrumental variables, use [`lpiv`](@ref).

# Example
```julia
result = lp(@formula(leads(y) ~ x + lags(w, 4)), df; horizon = 12)
coef(result)            # path of `x`
```
"""
function lp(
        formula::FormulaTerm, data;
        horizon::Integer, shock::Union{_CoefName, Nothing} = nothing, sample::Symbol = :varying,
        unit::Union{Symbol, Nothing} = nothing, time::Union{Symbol, Nothing} = nothing,
        weights::Union{Symbol, Nothing} = nothing,
        subset::Union{AbstractVector, Nothing} = nothing,
        contrasts::AbstractDict{Symbol} = Dict{Symbol, Any}(), options...
    )
    options = _check_fit_options(options)
    d = _lp_design(formula, data, horizon, shock, false, unit, time; weights, subset, contrasts)
    models, rows, h0_identity = _lp_estimate_horizons(
        nothing, d.X, d.Z, 0, d.has_intercept, d.coef_names, d.fe, d.lhs, d.data,
        d.groups, horizon, sample; d.weights, d.subset, options
    )
    result = LocalProjection(
        models, horizon, d.response, d.shock, formula, d.coef_names,
        h0_identity, sample, unit, time, weights, d.data, rows,
        CovarianceMatrices.estimator(vcov(first(models)))
    )
    return unit === nothing ? result : result + vcov(CR1(unit))
end

"""
    IRFSummary

Impulse response of `response` to a shock to `shock` at horizons `0:H`: coefficients,
standard errors and `level` confidence bounds, all multiplied by `scale`. The shock has
size `shocksize` in the units of `shock`: 1 with `normalization = UnitEffect()`, and the
standard deviation of the shock ([`shockstd`](@ref)) with `normalization = UnitStd()`.
Built by [`summarize`](@ref).

An `IRFSummary` is a Tables.jl table with one row per horizon and columns `response`,
`shock`, `horizon`, `coef`, `se`, `lower`, `upper`, `level`, `scale`, `normalization`,
`shocksize`, so `DataFrame(summarize(lp))` works. Its text display marks in bold the
horizons whose confidence interval excludes zero, when the output supports color.
"""
struct IRFSummary
    response::Symbol
    shock::Symbol
    level::Float64
    scale::Float64
    normalization::AbstractNormalization
    shocksize::Float64
    horizon::Vector{Int}
    coef::Vector{Float64}
    se::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
end

Tables.istable(::Type{IRFSummary}) = true
Tables.columnaccess(::Type{IRFSummary}) = true

function Tables.columns(s::IRFSummary)
    n = length(s.horizon)
    return (
        response = fill(s.response, n), shock = fill(s.shock, n), horizon = s.horizon,
        coef = s.coef, se = s.se, lower = s.lower, upper = s.upper,
        level = fill(s.level, n), scale = fill(s.scale, n),
        normalization = fill(s.normalization, n), shocksize = fill(s.shocksize, n),
    )
end

function Base.show(io::IO, s::IRFSummary)
    return print(
        io,
        "IRFSummary(response=$(s.response), shock=$(s.shock), level=$(s.level), " *
            "scale=$(s.scale), normalization=$(nameof(typeof(s.normalization)))())"
    )
end

function Base.show(io::IO, ::MIME"text/plain", s::IRFSummary)
    significant = (s.lower .> 0) .| (s.upper .< 0)
    data = Any[s.horizon s.coef s.se s.lower s.upper]
    level_pct = round(s.level * 100; digits = 2)
    level_str = isinteger(level_pct) ? string(Int(level_pct)) : string(level_pct)
    labels = ["Horizon", "Coef", "Std.Err.", "Lower $level_str%", "Upper $level_str%"]

    # Bold coef, lower and upper where the interval excludes zero
    hl = TextHighlighter(
        (d, i, j) -> j in (2, 4, 5) && significant[i],
        crayon"bold"
    )

    title = if s.normalization isa UnitStd
        "Impulse response of $(s.response) to a one-standard-deviation shock to " *
            "$(s.shock) ($(round(s.shocksize; sigdigits = 4)))"
    else
        "Impulse response of $(s.response) to $(s.shock)"
    end
    if s.scale != 1.0
        title *= " (scale=$(s.scale))"
    end

    return pretty_table(
        io, data;
        column_labels = labels,
        title = title,
        highlighters = [hl],
        formatters = [(v, i, j) -> v isa AbstractFloat ? round(v; digits = 4) : v],
        alignment = [:r, :r, :r, :r, :r],
        table_format = TextTableFormat(borders = text_table_borders__unicode_rounded)
    )
end

# ============================================================================
# Instrumental Variables Local Projections
# ============================================================================

"""
    LocalProjectionIV

Stack of horizon-specific IV models produced by [`lpiv`](@ref).
"""
struct LocalProjectionIV{M <: IVMatrixEstimator} <: AbstractLocalProjection
    models::Vector{M}
    horizon::Int
    response::Symbol
    shock::Symbol
    base_formula::FormulaTerm
    coef_names::Vector{String}  # Coefficient names (constant across all horizons)
    endogenous_names::Vector{String}
    instrument_names::Vector{String}
    h0_identity::Union{Int, Nothing}  # index of the regressor equal to the h=0 response, if any
    sample::Symbol              # :varying (per-horizon rows) or :fixed (rows complete at all horizons)
    unit::Union{Symbol, Nothing}  # panel unit identifier column, if any
    time::Union{Symbol, Nothing}  # time column, if any
    weights::Union{Symbol, Nothing}  # observation weight column, if any
    data::NamedTuple            # input table in time order; cluster columns are read from it
    rows::Vector{BitVector}     # rows of `data` used at each horizon, element h + 1 for horizon h
    vcov_estimator::Any         # covariance estimator as given, with clusters named by column
end

function Base.show(io::IO, lpiv::LocalProjectionIV)
    return print(
        io,
        "LocalProjectionIV(horizon=0:$(lpiv.horizon), response=$(lpiv.response), shock=$(lpiv.shock))"
    )
end

function Base.show(io::IO, ::MIME"text/plain", lpiv::LocalProjectionIV)
    println(io, "LocalProjectionIV")
    println(io, "  Response:     $(lpiv.response)")
    println(io, "  Shock:        $(lpiv.shock)")
    println(io, "  Horizon:      0:$(lpiv.horizon)")
    println(io, "  Formula:      $(lpiv.base_formula)")
    println(io, "  Endogenous:   $(lpiv.endogenous_names)")
    println(io, "  Instruments:  $(lpiv.instrument_names)")
    println(io, "  Coef names:   $(lpiv.coef_names)")
    println(io, "  Sample:       $(lpiv.sample)")
    lpiv.unit === nothing || println(io, "  Unit:         $(lpiv.unit)")
    lpiv.time === nothing || println(io, "  Time:         $(lpiv.time)")
    lpiv.weights === nothing || println(io, "  Weights:      $(lpiv.weights)")
    println(io, "  Vcov:         $(repr(_vcov_estimator(lpiv)))")
    return println(io, "  Obs (h=0:$(lpiv.horizon)): $(join(nobs(lpiv), ", "))")
end

"""
    lpiv + vcov(estimator)

Apply a covariance estimator to all models in a LocalProjectionIV using the `+` operator.
Returns a new LocalProjectionIV with updated variance-covariance specification for each model.

# Example
```julia
result = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z)), df; horizon=10)
result_hac = result + vcov(Bartlett{NeweyWest}())
result_cl = result + vcov(CR1(:id))    # clusters named by column, as for `lp`
```
"""
function Base.:+(lpiv::LocalProjectionIV, v::VcovSpec)
    models = _apply_vcov(lpiv, v.source)
    return LocalProjectionIV{eltype(models)}(
        models, lpiv.horizon, lpiv.response, lpiv.shock, lpiv.base_formula,
        lpiv.coef_names, lpiv.endogenous_names, lpiv.instrument_names,
        lpiv.h0_identity, lpiv.sample, lpiv.unit, lpiv.time, lpiv.weights,
        lpiv.data, lpiv.rows, v.source
    )
end

"""
    lpiv(estimator, formula, data; horizon, shock=nothing, sample=:varying,
         unit=nothing, time=nothing, weights=nothing, subset=nothing, contrasts=Dict(),
         options...) -> LocalProjectionIV

Estimate instrumental-variables local projections from horizon 0 to `horizon` with a
Regress.jl IV `estimator`: `TSLS()`, `LIML()`, `Fuller(a)` or `KClass(kappa)`.

# Formula Syntax
```julia
lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1) + lags(r, 5) + w), df; horizon=10)
```

Where:
- `leads(y)` - response with horizon transformation (also supports `cumul(y)`, `anchor(y, baseline)`)
- `(x ~ z1)` - x is endogenous, instrumented by z1
- `lags(r, 5)` and `w` - exogenous controls

`fe(column)` terms among the exogenous regressors absorb fixed effects, as in [`lp`](@ref),
e.g. `leads(y) ~ (x ~ z) + fe(id)`.

# Arguments
- `estimator`: `TSLS()`, `LIML()`, `Fuller(a)` or `KClass(kappa)`; each horizon is fitted
  with `Regress.iv(estimator, Z, X, y)`. `first_stage` and `weakivtest` do not depend on
  the estimator.
- `formula::FormulaTerm`: A formula with IV specification using `(endo ~ instruments)` syntax
- `data`: a Tables.jl table, handled as in [`lp`](@ref)
- `horizon::Integer`: Maximum forecast horizon (must be non-negative)
- `shock::Union{Symbol, AbstractString, Nothing}`: coefficient to track; defaults to the first endogenous
  variable. A `shock` that is not a coefficient of the model is an error.
- `sample::Symbol`: `:varying` (per-horizon samples) or `:fixed` (rows available at
  every horizon), as in [`lp`](@ref)
- `unit`, `time`: panel unit and time columns, as in [`lp`](@ref); with `unit`, standard
  errors are clustered by unit
- `weights::Union{Symbol, Nothing}`: column of observation weights, as in [`lp`](@ref);
  `first_stage` and `weakivtest` use the same weights
- `subset::Union{AbstractVector, Nothing}`: estimation-sample mask, one entry per row of
  `data`, as in [`lp`](@ref); `first_stage` and `weakivtest` use the same rows
- `contrasts::AbstractDict{Symbol}`: coding of categorical variables, as in [`lp`](@ref);
  it applies to instruments and regressors alike
- `options...`: fit options passed to `Regress.iv(estimator, Z, X, y; ...)` at every
  horizon: `fe_tol`, `fe_maxiter`, `drop_singletons` and `dof_add`. A keyword Regress
  does not accept is an error, and so are `fe`, `has_intercept`, `coefnames` and
  `n_endogenous`.

# Returns
`LocalProjectionIV` struct containing IV models for each horizon.

# Example
```julia
using LocalProjections, DataFrames

# Generate data with endogeneity
n = 200
z = randn(n)
u = randn(n)
x = 0.5*z + 0.5*u      # Endogenous (correlated with u)
y = 1.0 .+ 2.0*x .+ u  # True effect = 2.0

df = DataFrame(y=y, x=x, z=z)

# Fit IV local projection
result = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z)), df; horizon=5)

# Extract IRF (should be ~2.0, OLS would be biased)
path = coef(result; shock = :x)

# Apply HAC standard errors
result_hac = result + vcov(Bartlett{NeweyWest}())

# First-stage OLS regression (one per endogenous variable)
fs = first_stage(result, 0)
println("First-stage R²: ", r2(fs[1]))
println("First-stage coefs: ", coef(fs[1]))
```
"""
function lpiv(
        estimator::AbstractIVEstimator, formula::FormulaTerm, data;
        horizon::Integer, shock::Union{_CoefName, Nothing} = nothing, sample::Symbol = :varying,
        unit::Union{Symbol, Nothing} = nothing, time::Union{Symbol, Nothing} = nothing,
        weights::Union{Symbol, Nothing} = nothing,
        subset::Union{AbstractVector, Nothing} = nothing,
        contrasts::AbstractDict{Symbol} = Dict{Symbol, Any}(), options...
    )
    options = _check_fit_options(options)
    d = _lp_design(formula, data, horizon, shock, true, unit, time; weights, subset, contrasts)
    models, rows, h0_identity = _lp_estimate_horizons(
        estimator, d.X, d.Z, length(d.endo_names), d.has_intercept, d.coef_names, d.fe,
        d.lhs, d.data, d.groups, horizon, sample; d.weights, d.subset, options
    )
    result = LocalProjectionIV(
        models, horizon, d.response, d.shock, formula, d.coef_names,
        d.endo_names, d.instr_names, h0_identity, sample, unit, time, weights,
        d.data, rows, CovarianceMatrices.estimator(vcov(first(models)))
    )
    return unit === nothing ? result : result + vcov(CR1(unit))
end

"""
    first_stage(lpiv::LocalProjectionIV)

Return first-stage regressions and diagnostics for all horizons.

Returns a vector of `Regress.FirstStageIV`, one per horizon (0 to `lpiv.horizon`).
Each contains full OLS models plus non-robust and robust first-stage F-statistics.
"""
function Regress.first_stage(lpiv::LocalProjectionIV)
    return [first_stage(lpiv, h) for h in 0:lpiv.horizon]
end

"""
    first_stage(lpiv::LocalProjectionIV, h::Integer) -> Regress.FirstStageIV

Return first-stage regressions and diagnostics for horizon `h` (0-indexed). The
first-stage models are named by the exogenous regressors and the instruments of the
formula.

# Example
```julia
result = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z1 + z2)), df; horizon=10)
fs = first_stage(result, 0)
coeftable(fs.models[1])  # first-stage coefficients, named
fs.F_nonrobust        # non-robust F
fs.F_robust           # robust F using the model's current vcov
```
"""
function Regress.first_stage(lpiv::LocalProjectionIV, h::Integer)
    return Regress.first_stage(
        horizonmodel(lpiv, h); instrument_names = lpiv.instrument_names
    )
end

# ============================================================================
# Weak IV Test for LocalProjectionIV
# ============================================================================

"""
    weakivtest(lpiv::LocalProjectionIV, h::Integer; kwargs...) -> Regress.WeakIVTestResult

Montiel-Olea-Pflueger robust weak instrument test for horizon `h` (0-indexed).

When the horizon-0 response is itself a regressor (the endogenous shock, or an
exogenous regressor entered at `t`), the horizon-0 coefficients are exact (see
[`coef`](@ref)) and there is no IV estimate to test; `weakivtest(lpiv, 0)` then
throws an `ArgumentError`. `first_stage(lpiv, 0)` remains available.

# Keyword Arguments
- `level::Real=0.05`: significance level (alpha) of the test. This is not a coverage
  probability as in `summarize(lp; level)` or `confint(m; level)`.
- `tol::Real=0.001`: convergence tolerance for the bias optimization
- `benchmark::Symbol=:nagar`: bias benchmark (`:nagar` or `:ols`)

The keywords are passed to `Regress.weakivtest` on `horizonmodel(lpiv, h)`.

# Returns
A `Regress.WeakIVTestResult` containing effective F, robust F, critical values, etc.

See also: [`lpiv`](@ref), [`first_stage`](@ref)
"""
function Regress.weakivtest(lpiv::LocalProjectionIV, h::Integer; kwargs...)
    m = horizonmodel(lpiv, h)
    if h == 0 && lpiv.h0_identity !== nothing
        regressor = lpiv.coef_names[lpiv.h0_identity]
        throw(
            ArgumentError(
                "weakivtest is undefined at horizon 0 when the response equals the " *
                    "regressor $regressor: the horizon-0 coefficients are exact by " *
                    "construction. Use first_stage(lpiv, 0) for first-stage diagnostics."
            )
        )
    end
    return Regress.weakivtest(m; kwargs...)
end

"""
    weakivtest(lpiv::LocalProjectionIV; kwargs...) -> Vector

Montiel-Olea-Pflueger robust weak instrument test for all horizons.

Returns a vector with one `Regress.WeakIVTestResult` per horizon `0:lpiv.horizon`. When the
horizon-0 response is itself a regressor, the entry for horizon 0 is `nothing` (see
`weakivtest(lpiv, h)`), so the vector stays aligned with the horizons.
"""
function Regress.weakivtest(lpiv::LocalProjectionIV; kwargs...)
    return [
        h == 0 && lpiv.h0_identity !== nothing ? nothing : weakivtest(lpiv, h; kwargs...)
            for h in 0:lpiv.horizon
    ]
end

# ============================================================================
# Shared methods for LocalProjection and LocalProjectionIV
# ============================================================================

function _term_index(lp::AbstractLocalProjection, shock::_CoefName)
    idx = findfirst(==(String(shock)), lp.coef_names)
    idx === nothing && throw(
        ArgumentError(
            "`$shock` is not a coefficient of the model; " *
                "available coefficients: $(join(lp.coef_names, ", "))"
        )
    )
    return idx
end

"""
    coef(lp::AbstractLocalProjection; shock = lp.shock) -> Vector{Float64}

Coefficient of `shock` across horizons; element `h + 1` belongs to horizon `h`. `shock`
names a coefficient, as a `Symbol` or a `String` (as returned by `coefnames`). The
coefficients of every regressor at horizon `h` are `coef(horizonmodel(lp, h))`.

When the horizon-0 response is itself a regressor, that regression fits exactly: the
value at `h = 0` is exactly 1 for that regressor and 0 for every other term. This is the
case when the response is the shock (`leads(x) ~ x + ...`), and when it is a regressor
entered at `t`, e.g. `leads(w) ~ w + x + ...`, whose response to `x` is 0 on impact.
"""
function StatsBase.coef(lp::AbstractLocalProjection; shock::_CoefName = lp.shock)
    idx = _term_index(lp, shock)
    coefficients = [coef(horizonmodel(lp, h))[idx] for h in 0:lp.horizon]
    if lp.h0_identity !== nothing
        coefficients[1] = idx == lp.h0_identity ? 1.0 : 0.0
    end
    return coefficients
end

"""
    stderror(lp::AbstractLocalProjection; shock = lp.shock) -> Vector{Float64}

Standard errors of the coefficient `shock` across horizons; element `h + 1` belongs to horizon `h`.

Each horizon uses the covariance estimator stored in its model: HC1 after [`lp`](@ref)
or [`lpiv`](@ref), or the one applied with `lp + vcov(estimator)`. When the horizon-0
response is itself a regressor, the standard error at `h = 0` is exactly 0 (see
[`coef`](@ref)).

Passing a CovarianceMatrices.jl `estimator` first, as in CovarianceMatrices and
Regress, is the same as `stderror(lp + vcov(estimator); shock)`.

# Example
```julia
r = lp(@formula(leads(y) ~ x), df; horizon = 8)
stderror(r)                                  # HC1
stderror(Bartlett{NeweyWest}(), r)           # HAC
```
"""
function StatsBase.stderror(lp::AbstractLocalProjection; shock::_CoefName = lp.shock)
    idx = _term_index(lp, shock)
    se = [stderror(horizonmodel(lp, h))[idx] for h in 0:lp.horizon]
    if lp.h0_identity !== nothing
        se[1] = 0.0
    end
    return se
end

function StatsBase.stderror(
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator,
        lp::AbstractLocalProjection; kwargs...
    )
    return stderror(lp + vcov(estimator); kwargs...)
end

"""
    confint(lp::AbstractLocalProjection; shock = lp.shock, level = 0.95) -> Matrix{Float64}
    confint(estimator, lp::AbstractLocalProjection; kwargs...) -> Matrix{Float64}

`level` confidence intervals for the coefficient `shock` across horizons, as an
`(lp.horizon + 1) × 2` matrix: row `h + 1` holds the lower and upper bound at horizon
`h`. `level` must lie strictly between 0 and 1.

At horizon `h` the bounds are `coef ± c * stderror`, where `c` is the `1 - (1 - level) / 2`
quantile of the Student-t distribution with `inference_dof(lp)[h + 1]` degrees of freedom
(see [`inference_dof`](@ref)), the critical value of Regress's `confint`. So row `h + 1`
equals the row of `shock` in `confint(horizonmodel(lp, h); level)`, except at `h = 0`
when the horizon-0 response is itself a regressor (see [`coef`](@ref)), and the bounds
equal the `lower` and `upper` columns of [`summarize`](@ref) with the same `level`.

Passing a CovarianceMatrices.jl `estimator` first is the same as
`confint(lp + vcov(estimator); kwargs...)`.
"""
function StatsBase.confint(
        lp::AbstractLocalProjection; shock::_CoefName = lp.shock, level::Real = 0.95
    )
    _check_coverage((level,))
    c = _critical_values(lp, level)
    beta = coef(lp; shock)
    se = stderror(lp; shock)
    return hcat(beta .- c .* se, beta .+ c .* se)
end

function StatsBase.confint(
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator,
        lp::AbstractLocalProjection; kwargs...
    )
    return confint(lp + vcov(estimator); kwargs...)
end

"""
    inference_dof(lp::AbstractLocalProjection) -> Vector{Int}

Degrees of freedom of the Student-t distribution behind the confidence intervals at each
horizon; element `h + 1` is Regress's `inference_dof(horizonmodel(lp, h))`.

- With cluster-robust standard errors (`CR0`–`CR3`, `Cluster`) it is `G - 1`, where `G`
  is the number of clusters among the rows of that horizon, or the smallest number over
  several cluster dimensions.
- With `EWC(B)` standard errors it is `B` at every horizon: for fixed `B` the t-statistic
  has a Student-t distribution with `B` degrees of freedom (Lazarus, Lewis, Stock and
  Watson 2018). `EWC()` chooses `B = floor(0.4 T^(2/3))` from the number of observations
  `T` of each horizon, so `B` can fall as the horizon grows.
- Otherwise it is the residual degrees of freedom of the horizon's model,
  `dof_residual(horizonmodel(lp, h))`.

[`confint`](@ref), [`summarize`](@ref), [`irf`](@ref) and the plots all use these
degrees of freedom.
"""
Regress.inference_dof(lp::AbstractLocalProjection) = [inference_dof(m) for m in lp.models]

# The critical value of a two-sided `level` interval at each horizon: the
# `1 - (1 - level) / 2` quantile of the Student-t distribution with `inference_dof(lp)`
# degrees of freedom, written as in Regress's `confint` so that the bounds agree with it.
function _critical_values(lp::AbstractLocalProjection, level::Real)
    return [quantile(TDist(d), 1 - (1 - level) / 2) for d in inference_dof(lp)]
end

# The estimator as given, before clusters named by column are resolved per horizon.
_vcov_estimator(lp::AbstractLocalProjection) = lp.vcov_estimator

# ============================================================================
# One-standard-deviation shocks
# ============================================================================

"""
    shockstd(lp::LocalProjection; shock = lp.shock) -> Float64

Standard deviation `σ̂` of the shock to `shock`: the residual `ε̂` of `shock` regressed on
the other regressors of the projection, over the rows used at horizon 0, with

```math
\\hat\\sigma^2 = \\frac{1}{n_0 - k_0} \\sum_t \\hat\\varepsilon_t^2,
```

where `n₀` is the number of those rows and `k₀` counts the other coefficients and the
absorbed fixed-effect levels.

With `weights` (see [`lp`](@ref)), `ε̂` is the weighted least-squares residual and

```math
\\hat\\sigma^2 = \\frac{1}{n_0 - k_0} \\sum_t \\tilde w_t \\hat\\varepsilon_t^2,
\\qquad \\tilde w_t = \\frac{w_t}{\\bar w},
```

with `w̄` the mean weight over the horizon-0 rows. `σ̂` is then the standard deviation of
the shock in the population the weights describe. It does not change when the weights
are rescaled and equals the unweighted formula when every weight is one.

When the controls are lags of every variable and the
variables ordered before `shock`, `ε̂` estimates the recursively identified shock to
`shock` (Plagborg-Møller and Wolf 2021, "Local Projections and VARs Estimate the Same
Impulse Responses", Econometrica), and `σ̂` is the size of a one-standard-deviation
shock in the units of `shock`. Responses to that shock are reported with
`normalization = UnitStd()` (see [`summarize`](@ref)).

Instrumental-variables projections ([`lpiv`](@ref)) identify the response to a unit
change in the instrumented variable but not the size of the structural shock, so
`shockstd` of a `LocalProjectionIV` is an `ArgumentError`.
"""
function shockstd(lp::AbstractLocalProjection; shock::_CoefName = lp.shock)
    return _shock_residual(lp, _term_index(lp, shock)).sigma
end

function _shock_residual(lp::LocalProjectionIV, idx::Int)
    throw(
        ArgumentError(
            "the standard deviation of the shock is not identified by an IV local " *
                "projection, whose responses are to a unit change in the instrumented " *
                "variable; use `normalization = UnitEffect()`"
        )
    )
end

# The residual of regressor `idx` on the other regressors at horizon 0, one entry per row
# used at horizon 0, its standard deviation, and the mean weight `meanweight` over those
# rows (1 without weights). With fixed effects the model matrix is demeaned within them,
# so the residual absorbs them too; the residual degrees of freedom are those of the
# horizon-0 regression plus one, for the regressor that is now the dependent variable.
# With weights the model matrix is √w ⊙ X, so `residual` is √w_t ε̂_t, the scaled
# weighted-least-squares residual, and Σ w̃_t ε̂_t² = Σ residual_t² / meanweight.
function _shock_residual(lp::LocalProjection, idx::Int)
    m = horizonmodel(lp, 0)
    X = modelmatrix(m)
    m.basis_coef[idx] || throw(
        ArgumentError(
            "`$(lp.coef_names[idx])` is collinear with the other regressors at horizon 0, " *
                "so its shock has no variation"
        )
    )
    others = [j for j in axes(X, 2) if j != idx && m.basis_coef[j]]
    x = X[:, idx]
    residual = isempty(others) ? x : x .- X[:, others] * (X[:, others] \ x)
    meanweight = lp.weights === nothing ? 1.0 :
        mean(_rows_column(lp, lp.weights, "weights", lp.rows[1], "at horizon 0"))
    sigma = sqrt(sum(abs2, residual) / (meanweight * (dof_residual(m) + 1)))
    sigma > 0 || throw(
        ArgumentError(
            "`$(lp.coef_names[idx])` is an exact linear function of the other regressors " *
                "at horizon 0, so its shock has standard deviation 0"
        )
    )
    return (; residual, sigma, meanweight)
end

# The response path of `shock` under `normalization`, its standard errors, and the size of
# the shock in the units of `shock`.
function _response_path(lp::AbstractLocalProjection, shock::Symbol, ::UnitEffect)
    return (coef = coef(lp; shock), se = stderror(lp; shock), shocksize = 1.0)
end

# Responses to a one-standard-deviation shock, θ_h = σ β_h, estimated by σ̂ β̂_h. The
# delta-method variance includes the sampling error of σ̂:
#
#     Var(θ̂_h) = σ̂² Var(β̂_h) + β̂_h² Var(σ̂) + 2 σ̂ β̂_h Cov(β̂_h, σ̂).
#
# Var(β̂_h) is the horizon model's own, with every finite-sample correction of its
# estimator. Var(σ̂) and Cov(β̂_h, σ̂) come from the contributions of each observation to
# β̂_h − β_h (the row of (X'WX)⁻¹X'Wû for `shock`, on the rows of horizon h, with W = I
# without weights) and to σ̂ − σ ((w̃_t ε̂_t² − mean w̃ε̂²) / (2 σ̂ n₀), on the rows of
# horizon 0; see `_shock_residual` for the weighted terms). The two columns are stacked on
# the union of the two row sets, in time order with zeros where a row is not used, and
# passed to the covariance estimator of `lp` (`_moment_estimator`), so a HAC, EWC,
# clustered or Driscoll-Kraay estimator accounts for the dependence between the two.
function _response_path(lp::AbstractLocalProjection, shock::Symbol, ::UnitStd)
    idx = _term_index(lp, shock)
    (; residual, sigma, meanweight) = _shock_residual(lp, idx)
    beta = coef(lp; shock)
    se = stderror(lp; shock)
    rows0 = lp.rows[1]
    shock_part = (abs2.(residual) .- mean(abs2, residual)) ./
        (2 * sigma * length(residual) * meanweight)
    se_theta = similar(se)
    for h in 0:lp.horizon
        m = horizonmodel(lp, h)
        rows_h = lp.rows[h + 1]
        rows = rows0 .| rows_h
        position = cumsum(rows)
        contributions = zeros(count(rows), 2)
        # When the horizon-0 response is a regressor, β̂_0 is exact (1 or 0) and has no
        # sampling error.
        if !(h == 0 && lp.h0_identity !== nothing)
            basis = m.basis_coef
            j = count(view(basis, 1:idx))
            contributions[position[rows_h], 1] = momentmatrix(m)[:, basis] * bread(m)[:, j]
        end
        contributions[position[rows0], 2] = shock_part
        estimator = _moment_estimator(
            _rows_vcov(_vcov_estimator(lp), lp, rows, "at horizons 0 and $h"), vcov(m)
        )
        A = aVar(estimator, contributions; demean = false, scale = false)
        v = sigma^2 * se[h + 1]^2 + beta[h + 1]^2 * A[2, 2] + 2 * sigma * beta[h + 1] * A[1, 2]
        v >= 0 || throw(
            ArgumentError(
                "the delta-method variance of the one-standard-deviation response at " *
                    "horizon $h is negative ($v) with $(repr(_vcov_estimator(lp)))"
            )
        )
        se_theta[h + 1] = sqrt(v)
    end
    return (coef = sigma .* beta, se = se_theta, shocksize = sigma)
end

# The estimator `_response_path` applies to a matrix of observation contributions, given
# the estimator `k` resolved on its rows and the covariance matrix `V` of a horizon
# model. Finite-sample corrections need a fitted model, so heteroskedasticity-robust and
# clustered estimators use their uncorrected versions (HR0, CR0). A HAC kernel that
# selects its bandwidth from the data, alone or inside Driscoll-Kraay, uses the
# bandwidth selected for the horizon model, so every term of the variance shares one
# kernel and one bandwidth. `EWC()` likewise uses the number of basis functions chosen
# for the horizon model, which has fewer rows than the stacked contributions, so the
# variance and the critical value share one `B`.
_moment_estimator(k, V) = k
_moment_estimator(::Union{HR, Uncorrelated}, V) = HR0()
_moment_estimator(k::CR, V) = CR0(clusters(k))
_moment_estimator(k::HAC, V) = _fixed_bandwidth(k, V)
_moment_estimator(::EWC, V) = EWC(information(V).B)
function _moment_estimator(k::DriscollKraay, V)
    return DriscollKraay(_fixed_bandwidth(timekernel(k), V), timeindex(k), unitindex(k))
end

_fixed_bandwidth(k::HAC{Fixed}, V) = k
function _fixed_bandwidth(k::HAC, V)
    bw = bandwidth(V)
    bw === nothing && throw(
        ArgumentError(
            "the covariance matrix of the horizon model does not record the bandwidth " *
                "its $(repr(k)) kernel selected"
        )
    )
    return _kernel_with_bandwidth(k, bw)
end

_kernel_with_bandwidth(::Bartlett, bw) = Bartlett(bw)
_kernel_with_bandwidth(::Parzen, bw) = Parzen(bw)
_kernel_with_bandwidth(::QuadraticSpectral, bw) = QuadraticSpectral(bw)
_kernel_with_bandwidth(::Truncated, bw) = Truncated(bw)
_kernel_with_bandwidth(::TukeyHanning, bw) = TukeyHanning(bw)

"""
    summarize(lp; shock=lp.shock, level=0.95, scale=1.0, normalization=UnitEffect())
        -> IRFSummary
    summarize(lp, estimator; kwargs...) -> IRFSummary

Table of the impulse response to the coefficient `shock` (a `Symbol` or `String`), with
standard errors and `level` confidence intervals, all multiplied by `scale`; `level`
must lie strictly between 0 and 1. The
intervals use Student-t critical values with the degrees of freedom of each horizon's
model ([`inference_dof`](@ref)), as Regress's `confint` does, so they equal
[`confint`](@ref) with the same `level`.
The numbers are those of [`irf`](@ref) with `coverage = [level]`. A negative
`scale` flips the sign of the response, and the bounds swap so that `lower <= upper`.

`normalization` sets the size of the shock:

- `UnitEffect()`: a shock that moves `shock` by one unit on impact. The response is the
  coefficient `β_h`.
- `UnitStd()` (OLS projections only): a one-standard-deviation shock, of size
  `σ̂ = shockstd(lp; shock)`. The response is `σ̂ β_h`, and its standard error comes from
  the delta method, which includes the sampling error of `σ̂` and its covariance with
  `β_h`; both are estimated with the covariance estimator of `lp` (heteroskedasticity-
  robust and clustered estimators without their finite-sample corrections, HAC kernels
  with the bandwidth selected for the horizon's model). The intervals use the same
  critical values as for `UnitEffect()`.

The default is `UnitEffect()`, unlike MacroEconometricTools' `irf` for VARs, which
defaults to `UnitStd()` (see [`irf`](@ref)).

Standard errors come from the covariance estimator stored in `lp` (see
[`stderror`](@ref)). Passing a CovarianceMatrices.jl `estimator` is the same as
`summarize(lp + vcov(estimator); ...)`.
"""
function summarize(
        lp::AbstractLocalProjection;
        shock::_CoefName = lp.shock, level::Real = 0.95, scale::Real = 1.0,
        normalization::AbstractNormalization = UnitEffect()
    )
    result = _irf_result(lp, shock, (level,); diagnostics = false, normalization)
    scale_f = Float64(scale)
    lower = scale_f .* _horizon_vector(only(lowerbounds(result)))
    upper = scale_f .* _horizon_vector(only(upperbounds(result)))
    # A negative scale reverses the order of the bounds
    if scale_f < 0
        lower, upper = upper, lower
    end
    return IRFSummary(
        lp.response, Symbol(shock), only(coverages(result)), scale_f, normalization,
        result.metadata.shocksize, collect(0:lp.horizon),
        scale_f .* _horizon_vector(point_estimate(result)),
        abs(scale_f) .* _horizon_vector(result.stderr),
        lower, upper
    )
end

function summarize(
        lp::AbstractLocalProjection,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator;
        kwargs...
    )
    return summarize(lp + vcov(estimator); kwargs...)
end

# ============================================================================
# Plotting
# ============================================================================

# Every plotting path draws the IRF object built by `_irf_result`, using
# MacroEconometricTools' Makie methods and Plots recipe for that object.

"""
    irfplot(lp; shock = lp.shock, coverage = [0.68, 0.9, 0.95], normalization = UnitEffect(),
        kwargs...) -> Makie.Figure
    irfplot(lp, estimator; kwargs...)

Plot the impulse response of `lp.response` to the coefficient `shock`, with a confidence
band for each level in `coverage`. Requires a Makie backend (e.g. `CairoMakie`).

Bands use the estimator stored in `lp`; passing `estimator` plots
`lp + vcov(estimator)`. They are the bands of [`irf`](@ref) with
the same `coverage` and `normalization` (see [`summarize`](@ref)); the default
normalization is `UnitEffect()`, as in [`irf`](@ref). The figure is drawn by MacroEconometricTools' `irfplot` for that
object, which receives the remaining keywords (`bandcolor`, `bandalpha`, `linecolor`,
`linewidth`, `drawzero`, `xtickstep`, `title`, `size`, ...).

With Plots.jl, `plot(lp; shock, coverage, normalization)` and
`plot(lp, estimator; shock, coverage, normalization)` draw the same object with
MacroEconometricTools' Plots recipe.
"""
function MacroEconometricTools.irfplot(
        lp::AbstractLocalProjection; shock::_CoefName = lp.shock,
        coverage = [0.68, 0.9, 0.95], normalization::AbstractNormalization = UnitEffect(),
        kwargs...
    )
    result = _irf_result(lp, shock, coverage; diagnostics = false, normalization)
    return irfplot(result; kwargs...)
end

function MacroEconometricTools.irfplot(
        lp::AbstractLocalProjection,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator;
        kwargs...
    )
    return irfplot(lp + vcov(estimator); kwargs...)
end

"""
    irfplot!(ax, lp; shock = lp.shock, coverage = [0.68, 0.9, 0.95],
        normalization = UnitEffect(), kwargs...) -> ax
    irfplot!(ax, lp, estimator; kwargs...)

Draw the impulse response of `lp.response` to the coefficient `shock` onto the Makie `Axis` `ax`.
Bands and keywords are as in [`irfplot`](@ref); MacroEconometricTools' `irfplot!`
draws the panel.
"""
function MacroEconometricTools.irfplot!(
        ax, lp::AbstractLocalProjection; shock::_CoefName = lp.shock,
        coverage = [0.68, 0.9, 0.95], normalization::AbstractNormalization = UnitEffect(),
        kwargs...
    )
    result = _irf_result(lp, shock, coverage; diagnostics = false, normalization)
    return irfplot!(ax, result; var = lp.response, shock = Symbol(shock), kwargs...)
end

function MacroEconometricTools.irfplot!(
        ax, lp::AbstractLocalProjection,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator;
        kwargs...
    )
    return irfplot!(ax, lp + vcov(estimator); kwargs...)
end

@recipe function f(
        lp::AbstractLocalProjection; shock = lp.shock, coverage = [0.68, 0.9, 0.95],
        normalization = UnitEffect()
    )
    return _irf_result(lp, shock, coverage; diagnostics = false, normalization)
end

@recipe function f(
        lp::AbstractLocalProjection,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator;
        shock = lp.shock, coverage = [0.68, 0.9, 0.95], normalization = UnitEffect()
    )
    return _irf_result(lp + vcov(estimator), shock, coverage; diagnostics = false, normalization)
end

# ============================================================================
# MacroEconometricTools Integration - LocalProjectionIRFResult Conversion
# ============================================================================

"""
    irf(lp::AbstractLocalProjection; shock = lp.shock, coverage = [0.68, 0.9, 0.95],
        normalization = UnitEffect()) -> LocalProjectionIRFResult
    irf(lp::AbstractLocalProjection, estimator; kwargs...) -> LocalProjectionIRFResult

The impulse response of `lp.response` to the coefficient `shock` (a `Symbol` or
`String`) as a MacroEconometricTools `LocalProjectionIRFResult`, with a confidence band
for each level in `coverage` (each strictly between 0 and 1).

Bands are `coef ± c * se`, with `se` from the covariance estimator stored in `lp` (see
[`stderror`](@ref)) and `c` the Student-t critical value for each level with the degrees
of freedom of each horizon's model ([`inference_dof`](@ref)), as in Regress's `confint`.
Passing a CovarianceMatrices.jl `estimator` is the same as
`irf(lp + vcov(estimator); kwargs...)`.
[`summarize`](@ref) reports the same numbers for one level, and [`irfplot`](@ref) draws
this object.

`normalization` sets the size of the shock: `UnitEffect()` or, for OLS projections,
`UnitStd()` with delta-method bands (see [`summarize`](@ref)). The default is
`UnitEffect()`, unlike MacroEconometricTools' `irf` for VARs, which defaults to
`UnitStd()`: a local-projection coefficient is the response to a unit change in the
shock variable, while the size of a one-standard-deviation shock is a separate estimate
([`shockstd`](@ref)). The metadata record the normalization, the shock size
(`shocksize`, 1 or `shockstd(lp; shock)`), and for IV projections the first-stage
regressions of every horizon (`first_stage`).

# Example
```julia
using LocalProjections

r = lp(@formula(leads(y) ~ x), df; horizon = 12)
ir = irf(r, HR1(); coverage = [0.9])
ir.data[response = :y, shock = :x, horizon = 0:6]
```
"""
function MacroEconometricTools.irf(
        lp::AbstractLocalProjection;
        shock::_CoefName = lp.shock,
        coverage = [0.68, 0.9, 0.95],
        normalization::AbstractNormalization = UnitEffect()
    )
    return _irf_result(lp, shock, coverage; diagnostics = true, normalization)
end

function MacroEconometricTools.irf(
        lp::AbstractLocalProjection,
        estimator::CovarianceMatrices.AbstractAsymptoticVarianceEstimator;
        kwargs...
    )
    return irf(lp + vcov(estimator); kwargs...)
end

function _check_coverage(coverage)
    isempty(coverage) && throw(ArgumentError("at least one confidence level is required"))
    for c in coverage
        0 < c < 1 || throw(
            ArgumentError("confidence levels must lie strictly between 0 and 1; got $c")
        )
    end
    return nothing
end

# The response × shock × horizon cube of a single (response, shock) pair, as a vector
# over horizons 0:H.
_horizon_vector(a::AxisArray) = vec(Array(a))

# Response path, standard errors and confidence bands for the coefficient `shock` (a
# `Symbol` or `String`) under `normalization` at each level in `coverage`, using the
# covariance estimator stored in `lp` and the Student-t critical values of
# `_critical_values`. Every confidence bound the package reports (`summarize`, `irf`,
# the plots) is computed here. With `diagnostics = true`,
# IV results also carry the first-stage regressions per horizon.
function _irf_result(
        lp::AbstractLocalProjection, shock::_CoefName, coverage; diagnostics::Bool,
        normalization::AbstractNormalization = UnitEffect()
    )
    shock = Symbol(shock)
    levels = collect(Float64, coverage)
    _check_coverage(levels)
    beta, se, shocksize = _response_path(lp, shock, normalization)
    cube(v) = AxisArray(
        reshape(v, 1, 1, length(v)),
        Axis{:response}([lp.response]),
        Axis{:shock}([shock]),
        Axis{:horizon}(0:lp.horizon)
    )
    c = [_critical_values(lp, level) for level in levels]
    lower = [cube(beta .- ck .* se) for ck in c]
    upper = [cube(beta .+ ck .* se) for ck in c]

    meta = (;
        horizon = lp.horizon, formula = lp.base_formula, shock, normalization, shocksize,
    )
    if diagnostics && lp isa LocalProjectionIV
        meta = (meta..., is_iv = true, first_stage = [first_stage(lp, h) for h in 0:lp.horizon])
    end
    return LocalProjectionIRFResult(cube(beta), cube(se), lower, upper, levels, meta)
end

end # module LocalProjections
