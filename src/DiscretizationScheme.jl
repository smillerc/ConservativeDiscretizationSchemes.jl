module DiscretizationSchemes

abstract type DiscretizationScheme end

export DiscretizationScheme
# export interpolate_to_edge, interpolate_to_edge!
# export reconstruct_interface
# export interface_derivative
export cell_center_derivative

# """
# Interpolate a cell-centered quantity to the edge using the particular scheme
# """
# interpolate_to_edge()

# """
# """
# interpolate_to_edge!()

# """
# Reconstruct a quantity at the interface and provide the left/right states
# """
# reconstruct_interface()

# """
# Compute the interface derivative using the particular scheme
# """
# interface_derivative()

# """
# Compute the cell-centered derivative using the particular scheme
# """
function cell_center_derivative end

end