module ClimaOceanCalibration

include("DiffusiveOceanCalibration.jl")
include("DataWrangling/DataWrangling.jl")
include("OMIPSimulations/OMIPSimulations.jl")
include("Visualization/Visualization.jl")
include("Backend/Backend.jl")

using .DiffusiveOceanCalibration
using .DataWrangling
using .OMIPSimulations
using .Visualization
using .Backend

end # module ClimaOceanCalibration

