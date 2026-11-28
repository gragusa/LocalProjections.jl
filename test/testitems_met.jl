# ============================================================================
# Tests for MacroEconometricTools Integration
# ============================================================================

using TestItems

@testitem "irf basic construction" tags = [:met, :smoke] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using AxisArrays

    # Generate simple data
    n = 100
    df = DataFrame(
        y = randn(n) .+ cumsum(randn(n) * 0.1),
        x = randn(n)
    )

    # Fit local projection
    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 5)

    # Convert to MET type
    irf_result = irf(lp_result)

    @test irf_result isa MacroEconometricTools.LocalProjectionIRFResult
    @test irf_result isa MacroEconometricTools.AbstractIRFResult{Float64}
    @test irf_result.data isa AxisArray
end

@testitem "irf data dimensions" tags = [:met, :smoke] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using AxisArrays

    n = 100
    df = DataFrame(
        y = randn(n),
        x = randn(n)
    )

    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 10)

    irf_result = irf(lp_result)

    # Check dimensions: (response × shock × horizon)
    @test size(irf_result.data) == (1, 1, 11)  # 1 response, 1 shock, 11 horizons (0:10)

    # Check axis names
    @test axisnames(irf_result.data) == (:response, :shock, :horizon)

    # Check axis values
    response_axis = AxisArrays.axes(irf_result.data, Axis{:response})
    @test AxisArrays.axisvalues(response_axis)[1] == [lp_result.response]

    horizon_axis = AxisArrays.axes(irf_result.data, Axis{:horizon})
    @test AxisArrays.axisvalues(horizon_axis)[1] == collect(0:10)
end

@testitem "irf with an estimator" tags = [:met] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices
    using AxisArrays

    n = 100
    df = DataFrame(
        y = randn(n),
        x = randn(n)
    )

    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 5)

    # Convert with vcov estimator for confidence bands
    irf_result = irf(lp_result, HC1())

    # Should have stderr
    @test irf_result.stderr isa AxisArray
    @test size(irf_result.stderr) == (1, 1, 6)
    @test all(irf_result.stderr .>= 0)  # Standard errors are non-negative

    # Should have confidence bands
    @test length(irf_result.coverage) == 3  # Default [0.68, 0.90, 0.95]
    @test length(irf_result.lower) == 3
    @test length(irf_result.upper) == 3

    # Lower should be <= data <= upper for all coverage levels
    data_arr = Array(irf_result.data)
    for i in 1:3
        lower_arr = Array(irf_result.lower[i])
        upper_arr = Array(irf_result.upper[i])
        @test all(lower_arr .<= data_arr)
        @test all(upper_arr .>= data_arr)
    end
end

@testitem "irf custom coverage" tags = [:met] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices

    n = 100
    df = DataFrame(
        y = randn(n),
        x = randn(n)
    )

    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 3)

    # Custom coverage levels
    irf_result = irf(lp_result, HC1(); coverage = [0.5, 0.99])

    @test irf_result.coverage == [0.5, 0.99]
    @test length(irf_result.lower) == 2
    @test length(irf_result.upper) == 2
end

@testitem "irf accessor functions" tags = [:met, :smoke] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices
    using AxisArrays

    n = 100
    df = DataFrame(
        y = randn(n),
        x = randn(n)
    )

    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 5)
    irf_result = irf(lp_result, HC1())

    # Test accessor functions
    @test MacroEconometricTools.has_draws(irf_result) == false
    @test MacroEconometricTools.n_draws(irf_result) == 0

    # Test point_estimate (returns data directly for LP)
    pe = MacroEconometricTools.point_estimate(irf_result)
    @test pe === irf_result.data

    # Test bounds accessors
    @test length(MacroEconometricTools.lowerbounds(irf_result)) == 3
    @test length(MacroEconometricTools.upperbounds(irf_result)) == 3
    @test MacroEconometricTools.coverages(irf_result) == [0.68, 0.9, 0.95]
end

@testitem "irf uses the stored vcov estimator" tags = [:met] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices: HC1, Bartlett, NeweyWest

    n = 100
    df = DataFrame(
        y = randn(n),
        x = randn(n)
    )

    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 3)
    lp_hac = lp_result + vcov(Bartlett{NeweyWest}())

    # Without an estimator, standard errors come from the result itself
    irf_default = irf(lp_result)
    @test vec(Array(irf_default.stderr)) == stderror(lp_result)
    @test all(>(0), Array(irf_default.stderr))
    irf_hac = irf(lp_hac)
    @test vec(Array(irf_hac.stderr)) == stderror(lp_hac)

    # An explicit estimator overrides the stored one
    irf_override = irf(lp_hac, HC1())
    @test vec(Array(irf_override.stderr)) ≈ stderror(lp_result)
end

@testitem "irf custom shock" tags = [:met] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices
    using AxisArrays

    n = 100
    df = DataFrame(
        y = randn(n),
        x1 = randn(n),
        x2 = randn(n)
    )

    # LP with multiple regressors
    lp_result = lp(@formula(leads(y) ~ x1 + x2), df; horizon = 3, shock = :x1)

    # Get IRF for x2 instead of default (x1)
    irf_x2 = irf(lp_result, HC1(); shock = :x2)

    # Check that shock axis reflects the term
    shock_axis = AxisArrays.axes(irf_x2.data, Axis{:shock})
    @test AxisArrays.axisvalues(shock_axis)[1] == [:x2]

    # Verify data matches coef for x2
    coef_x2 = coef(lp_result; shock = :x2)
    @test vec(Array(irf_x2.data)) ≈ coef_x2
end

@testitem "irf metadata preservation" tags = [:met] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels

    n = 100
    df = DataFrame(
        y = randn(n),
        x = randn(n)
    )

    lp_result = lp(@formula(leads(y) ~ x), df; horizon = 8)
    irf_result = irf(lp_result; shock = :x)

    # Metadata should be preserved
    @test haskey(irf_result.metadata, :horizon)
    @test irf_result.metadata.horizon == 8
    @test haskey(irf_result.metadata, :shock)
    @test irf_result.metadata.shock == :x
end

@testitem "irf with IV local projection" tags = [:met, :iv] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices
    using AxisArrays

    # Generate data with endogeneity
    n = 200
    z = randn(n)
    u = randn(n)
    x = 0.5 * z + 0.5 * u  # Endogenous
    y = 1.0 .+ 2.0 * x .+ u

    df = DataFrame(y = y, x = x, z = z)

    # IV local projection
    result = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z)), df; horizon = 5)

    # Convert to MET type
    irf_result = irf(result, HC1())

    @test irf_result isa MacroEconometricTools.LocalProjectionIRFResult
    @test irf_result.data isa AxisArray
    @test size(irf_result.data) == (1, 1, 6)  # (response, shock, horizons)

    # Accessor functions should work
    @test MacroEconometricTools.has_draws(irf_result) == false
    pe = MacroEconometricTools.point_estimate(irf_result)
    @test pe === irf_result.data
end

@testitem "irf IV with custom coverage" tags = [:met, :iv] begin
    using LocalProjections
    using MacroEconometricTools
    using DataFrames
    using StatsModels
    using CovarianceMatrices

    n = 200
    z = randn(n)
    u = randn(n)
    x = 0.5 * z + 0.5 * u
    y = 1.0 .+ 2.0 * x .+ u

    df = DataFrame(y = y, x = x, z = z)

    result = lpiv(TSLS(), @formula(leads(y) ~ (x ~ z)), df; horizon = 3)

    irf_result = irf(result, HC1(); coverage = [0.8])

    @test irf_result.coverage == [0.8]
    @test length(irf_result.lower) == 1
    @test length(irf_result.upper) == 1
end

@testitem "irf is MacroEconometricTools' irf for local projections" tags = [:met, :plots] begin
    using LocalProjections
    using MacroEconometricTools
    using MacroEconometricTools: point_estimate, lowerbounds, upperbounds, coverages
    using DataFrames, CovarianceMatrices, StableRNGs
    import CairoMakie
    rng = StableRNG(11)
    n = 120
    df = DataFrame(x = randn(rng, n), w = randn(rng, n), y = randn(rng, n))
    r = lp(@formula(leads(y) ~ x + w), df; horizon = 4)

    @test irf === MacroEconometricTools.irf
    @test !isdefined(LocalProjections, :as_irf_result)
    ir = irf(r; shock = :w, coverage = [0.68, 0.9])
    @test ir isa LocalProjectionIRFResult
    @test coverages(ir) == [0.68, 0.9]
    @test vec(Array(point_estimate(ir))) == coef(r; shock = :w)
    for (k, level) in pairs([0.68, 0.9])
        s = summarize(r; shock = :w, level)
        @test vec(Array(lowerbounds(ir)[k])) ≈ s.lower
        @test vec(Array(upperbounds(ir)[k])) ≈ s.upper
    end
    @test coverages(irf(r)) == [0.68, 0.9, 0.95]
    @test irf(r).metadata.normalization isa UnitEffect

    # An estimator argument is the same as adding it to the result
    a, b = irf(r, HC3(); coverage = [0.9]), irf(r + vcov(HC3()); coverage = [0.9])
    @test Array(a.stderr) == Array(b.stderr)
    @test Array(only(lowerbounds(a))) == Array(only(lowerbounds(b)))
    @test_throws MethodError irf(r; vcov_estimator = HC3())

    # irfplot(lp) draws the bands of irf(lp)
    bands(fig) = [
        [p[2] for p in b[1][]] for
            b in filter(p -> p isa CairoMakie.Band, only(filter(c -> c isa CairoMakie.Axis, fig.content)).scene.plots)
    ]
    @test bands(irfplot(r)) ≈ bands(irfplot(irf(r)))
    @test length(bands(irfplot(r))) == 3
end

@testitem "rescale of an irf result matches summarize with scale" tags = [:met] begin
    using LocalProjections
    using MacroEconometricTools: MacroEconometricTools, LocalProjectionIRFResult,
        point_estimate, lowerbounds, upperbounds
    using DataFrames, StableRNGs
    rng = StableRNG(21)
    n = 150
    df = DataFrame(x = randn(rng, n), w = randn(rng, n))
    df.y = cumsum(0.4 .* df.x .+ randn(rng, n))
    r = lp(@formula(leads(y) ~ x + w + lag(y, 1)), df; horizon = 5)

    @test rescale === MacroEconometricTools.rescale
    for c in (100, -2.5)
        ir = rescale(irf(r; coverage = [0.68, 0.9]), c)
        @test ir isa LocalProjectionIRFResult
        @test ir.metadata.scale == [Float64(c)]
        for (k, level) in pairs([0.68, 0.9])
            s = summarize(r; level, scale = c)
            @test vec(Array(point_estimate(ir))) ≈ s.coef
            @test vec(Array(ir.stderr)) ≈ s.se
            @test vec(Array(lowerbounds(ir)[k])) ≈ s.lower
            @test vec(Array(upperbounds(ir)[k])) ≈ s.upper
        end
    end
    # Per-shock form, by the name of the shock
    @test Array(rescale(irf(r), :x => 3).data) ≈ 3 .* Array(irf(r).data)
    @test_throws "Shock :w not found" rescale(irf(r), :w => 3)
end
