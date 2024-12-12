module ConservativeDiscretizationSchemes

# interface
include("DiscretizationScheme.jl")
using .DiscretizationSchemes

export DiscretizationScheme
# export interpolate_to_edge, interpolate_to_edge!
# export reconstruct_interface
# export interface_derivative, cell_center_derivative

# implementations

include("MEG/MonotoneExplicitGradients.jl")
using .MontoneExplicitGradientSchemes
export MontoneExplicitGradientScheme6thOrder
export cell_center_derivatives!, interpolate_to_edge!

# include("WCNS/WCNSSchemes.jl")
# export WCNSScheme

# include("WENO/WENOSchemes.jl")
# export WENOScheme

# conservative metrics (which use discretization schemes to compute derivatives and interpolate to edges)
include("conservative_metrics.jl")
export forward_metrics!
export conservative_metric!, conservative_metrics!
export symmetric_conservative_metric!, symmetric_conservative_metrics!

end
