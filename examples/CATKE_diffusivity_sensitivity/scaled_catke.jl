using ConstructionBase: setproperties
using Oceananigans.TurbulenceClosures: CATKEVerticalDiffusivity

"""
    scale_diffusivities(catke, scale)

`catke` with its viscosity and its tracer and turbulent kinetic energy diffusivities multiplied by `scale`: every
mixing length is linear in the stability-function, convective and entrainment coefficients, and the maxima scale
with them. The dissipation length scale is unchanged.
"""
function scale_diffusivities(catke, scale)
    mixing_length = catke.mixing_length
    unscaled = (:Cˢ, :Cᵇ, :Cˢᵖ, :CRiᵟ, :CRi⁰)
    coefficients = filter(∉(unscaled), propertynames(mixing_length))
    scaled = (; (c => scale * getproperty(mixing_length, c) for c in coefficients)...)

    return CATKEVerticalDiffusivity(Oceananigans.TimeSteppers.time_discretization(catke);
                                    mixing_length = setproperties(mixing_length, scaled),
                                    catke.turbulent_kinetic_energy_equation,
                                    maximum_tracer_diffusivity = scale * catke.maximum_tracer_diffusivity,
                                    maximum_tke_diffusivity = scale * catke.maximum_tke_diffusivity,
                                    maximum_viscosity = scale * catke.maximum_viscosity,
                                    catke.minimum_tke,
                                    catke.minimum_convective_buoyancy_flux,
                                    catke.negative_tke_damping_time_scale,
                                    catke.tke_time_step)
end
