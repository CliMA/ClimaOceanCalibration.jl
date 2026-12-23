# One member of the calibration: ClimaOcean's `OneDegree()` configuration with scaled CATKE and
# Gent-McWilliams coefficients and sea ice without dynamics, started from ECCO, which writes monthly means of
# temperature, salinity and mixed-layer depth.

using ClimaOcean
using ClimaOcean: OMIPConfiguration
using ClimaSeaIce: ConductiveFlux, UniformThicknessDistribution
using ConstructionBase: setproperties
using Dates
using GibbsSeaWater: gsw_ct_from_pt, gsw_sa_from_sp
using NumericalEarth
using NumericalEarth.Diagnostics: MixedLayerDepthField
using NumericalEarth.SeaIces: default_snow_thermodynamics
using Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.OutputReaders: InMemoryFTS, MAX_FTS_TUPLE_SIZE, time_indices
using Oceananigans.Grids: λnode, φnode, znode
using Oceananigans.TimeSteppers: time_discretization
using Oceananigans.TurbulenceClosures: IsopycnalSkewSymmetricDiffusivity
using Oceananigans.Units

import Oceananigans.BoundaryConditions: fill_halo_regions!

# CATKE coefficients that one scaling multiplies together, which keeps their ratios
const coefficient_groups = Dict("Cᵘⁿ" => (:Cᵘⁿu, :Cᵘⁿc, :Cᵘⁿe, :CᵘⁿD),
                                "Cˡᵒʰⁱ" => (:Cˡᵒu, :Cˡᵒc, :Cˡᵒe, :CˡᵒD, :Cʰⁱu, :Cʰⁱc, :Cʰⁱe, :CʰⁱD),
                                "Cᶜ" => (:Cᶜu, :Cᶜc, :Cᶜe, :CᶜD))

"""
    scale_coefficients(coefficients, scalings)

`coefficients` with each property `name` multiplied by the `"<name>_scaling"` entry of `scalings` and by the
`"<group>_scaling"` entry of every group of `coefficient_groups` that holds `name`.
"""
function scale_coefficients(coefficients, scalings)
    scaling(name) = get(scalings, "$(name)_scaling", 1) *
                    prod(get(scalings, "$(group)_scaling", 1) for (group, names) in coefficient_groups if name in names; init = 1)
    scaled = (; (name => scaling(name) * getproperty(coefficients, name) for name in propertynames(coefficients))...)
    return setproperties(coefficients, scaled)
end

"""
    calibrated_catke(catke_scalings)

The CATKE closure of `OneDegree()` with its mixing-length and turbulent kinetic energy equation coefficients
multiplied by `catke_scalings`, a dict from `"<coefficient>_scaling"` to a scaling factor.
"""
function calibrated_catke(catke_scalings)
    catke = OneDegree().ocean.vertical_mixing
    return CATKEVerticalDiffusivity(time_discretization(catke);
                                    mixing_length = scale_coefficients(catke.mixing_length, catke_scalings),
                                    turbulent_kinetic_energy_equation = scale_coefficients(catke.turbulent_kinetic_energy_equation, catke_scalings),
                                    catke.maximum_tracer_diffusivity,
                                    catke.maximum_tke_diffusivity,
                                    catke.maximum_viscosity,
                                    catke.minimum_tke,
                                    catke.minimum_convective_buoyancy_flux,
                                    catke.negative_tke_damping_time_scale,
                                    catke.tke_time_step)
end

"""
    calibrated_gm(gm_scalings)

The Gent-McWilliams and Redi closure of `OneDegree()` with `κ_skew`, `κ_symmetric` and the `max_slope` of its flux
tapering multiplied by the `"κ_skew_scaling"`, `"κ_symmetric_scaling"` and `"max_slope_scaling"` entries of `gm_scalings`.
"""
function calibrated_gm(gm_scalings)
    gm = OneDegree().ocean.eddy_closure
    return IsopycnalSkewSymmetricDiffusivity(κ_skew = get(gm_scalings, "κ_skew_scaling", 1) * gm.κ_skew,
                                             κ_symmetric = get(gm_scalings, "κ_symmetric_scaling", 1) * gm.κ_symmetric,
                                             slope_limiter = scale_coefficients(gm.slope_limiter, gm_scalings))
end

# Fills the halos of the forcing records in memory one group after another. On a GPU, the concurrent tasks of
# Oceananigans 0.117 fill them before the records are written (CliMA/Oceananigans.jl#6505).
function fill_halo_regions!(series::InMemoryFTS)
    for indices in Iterators.partition(time_indices(series), MAX_FTS_TUPLE_SIZE)
        fill_halo_regions!(Tuple(series[n] for n in indices))
    end

    return nothing
end

"""
    ThermodynamicSeaIce(settings)

The sea ice `settings` of an `OMIPConfiguration`, for sea ice that has no dynamics and is not advected.
"""
struct ThermodynamicSeaIce{S}
    settings :: S
end

function ClimaOcean.omip_sea_ice(grid, ocean, configuration::OMIPConfiguration{<:Any, <:Any, <:ThermodynamicSeaIce})
    sea_ice = configuration.sea_ice.settings
    itd_shape = UniformThicknessDistribution(categories = sea_ice.thickness_categories)

    simulation = sea_ice_simulation(grid, ocean; dynamics = nothing,
                                    internal_heat_flux = ConductiveFlux(; conductivity = sea_ice.conductivity, itd_shape),
                                    snow_thermodynamics = default_snow_thermodynamics(grid; itd_shape))

    set!(simulation.model, sea_ice.initial_condition)

    return simulation
end

"""
    convert_ecco_to_teos10!(T, S)

Convert the potential temperature `T` [ᵒC] and Practical Salinity `S` of ECCO to Conservative Temperature [ᵒC] and
Absolute Salinity [g kg⁻¹] in place.
"""
function convert_ecco_to_teos10!(T, S)
    grid = on_architecture(CPU(), T.grid)
    θ = Array(interior(T))
    Sᴾ = Array(interior(S))
    Θ = similar(θ)
    Sᴬ = similar(Sᴾ)

    for index in CartesianIndices(θ)
        i, j, k = Tuple(index)
        λ = λnode(i, j, k, grid, Center(), Center(), Center())
        φ = φnode(i, j, k, grid, Center(), Center(), Center())
        p = max(0, -znode(i, j, k, grid, Center(), Center(), Center()))
        Sᴬ[index] = gsw_sa_from_sp(Sᴾ[index], p, λ, φ)
        Θ[index] = gsw_ct_from_pt(Sᴬ[index], θ[index])
    end

    set!(T, Θ)
    set!(S, Sᴬ)

    return nothing
end

"""
    run_member(scalings; directory,
               start_date = DateTime(1995, 1, 1),
               spinup_years = 10,
               calibration_years = 10,
               forcing_directory = joinpath(homedir(), "JRA55_data"),
               ecco_directory = joinpath(homedir(), "ECCO_data"),
               stop_time = (spinup_years + calibration_years) * 365days,
               arch = GPU())

Run `OneDegree()` with the closures of `calibrated_catke(scalings)` and `calibrated_gm(scalings)` and sea ice without
dynamics from the ECCO state of `start_date` to `stop_time`, `spinup_years` and `calibration_years` of 365 days later
by default. Monthly means of temperature and salinity above 2000 m (`monthly_tracers.jld2`) and of the mixed-layer depth
(`monthly_mixed_layer_depth.jld2`) go to `directory`, with a checkpoint every year from which a second call
continues. Throws if the run stops before its end.
"""
function run_member(scalings; directory,
                    start_date = DateTime(1995, 1, 1),
                    spinup_years = 10,
                    calibration_years = 10,
                    forcing_directory = joinpath(homedir(), "JRA55_data"),
                    ecco_directory = joinpath(homedir(), "ECCO_data"),
                    stop_time = (spinup_years + calibration_years) * 365days,
                    arch = GPU())

    ecco = (; dataset = ECCO4Monthly(), date = start_date, dir = ecco_directory)

    configuration = OneDegree(; vertical_mixing = calibrated_catke(scalings),
                                eddy_closure = calibrated_gm(scalings),
                                sea_ice_initial_condition = MetadataSet((:sea_ice_thickness, :sea_ice_concentration); ecco...))

    configuration = setproperties(configuration, (; sea_ice = ThermodynamicSeaIce(configuration.sea_ice)))

    end_date = start_date + Year(spinup_years + calibration_years)

    simulation = omip_simulation(configuration; arch, forcing_directory, stop_time, dates = (start_date, end_date),
                                 prefetch = true, diagnostics = false)

    ocean = simulation.model.ocean.model
    grid = ocean.grid

    T = CenterField(grid)
    S = CenterField(grid)
    set!(T, Metadatum(:temperature; ecco...))
    set!(S, Metadatum(:salinity; ecco...))
    convert_ecco_to_teos10!(T, S)
    set!(ocean; T, S)

    month = 365days / 12
    Nz = size(grid, 3)
    k = searchsortedlast(Array(znodes(grid, Face())), -2000)

    # The writers serialize against `simulation.model`, a coupled model that carries none of the ocean properties
    writer_kw = (; dir = directory, including = Symbol[], with_halos = false)

    simulation.output_writers[:tracers] = JLD2Writer(ocean, (; T = ocean.tracers.T, S = ocean.tracers.S); writer_kw...,
                                                     schedule = AveragedTimeInterval(month),
                                                     indices = (:, :, k:Nz),
                                                     filename = "monthly_tracers")

    mixed_layer_depth = MixedLayerDepthField(ocean.buoyancy, grid, ocean.tracers)

    simulation.output_writers[:mixed_layer_depth] = JLD2Writer(ocean, (; h = mixed_layer_depth); writer_kw...,
                                                               schedule = AveragedTimeInterval(month),
                                                               filename = "monthly_mixed_layer_depth")

    simulation.output_writers[:checkpointer] = Checkpointer(simulation.model;
                                                            schedule = TimeInterval(365days),
                                                            dir = directory,
                                                            prefix = "checkpoint",
                                                            cleanup = true)

    run!(simulation; pickup = true)

    time(simulation) < stop_time && error("The member in $directory stopped at $(prettytime(simulation)).")

    return simulation
end
