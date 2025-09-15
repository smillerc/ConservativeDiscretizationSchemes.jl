
using MappedArrays
using UnPack

"""
    forward_metrics!(scheme::DiscretizationScheme, metrics, x::AbstractArray{T,1}) where {T}

Compute the forward metrics ∂x/∂ξ, or `x_ξ` based on the centroid coordinates `x`.
"""
function forward_metrics!(
  scheme::DiscretizationScheme, metrics, x::AbstractArray{T,1}
) where {T}
  # axes
  ξ = 1
  domain = CartesianIndices(x)

  @views begin
    @unpack x_ξ = metrics
  end

  cell_center_derivatives!(scheme, x_ξ, x, ξ, domain)

  return nothing
end

"""
    forward_metrics!(scheme::DiscretizationScheme, metrics, x::AbstractArray{T,2}, y::AbstractArray{T,2}) where {T}

Compute the forward metrics ∂xᵢ/∂ξᵢ, i.e., `x_ξ, x_η, y_ξ, y_η`, based on the centroid coordinates `x` and `y`.
"""
function forward_metrics!(
  scheme::DiscretizationScheme, metrics, x::AbstractArray{T,2}, y::AbstractArray{T,2}
) where {T}

  # axes
  ξ, η = (1, 2)

  if size(x) != size(y)
    error("Size mismatch for the given x, y coordinate arrays, they must all be the same")
  end

  domain = CartesianIndices(x)

  @views begin
    @unpack x_ξ, x_η, y_ξ, y_η = metrics
  end

  cell_center_derivatives!(scheme, x_ξ, x, ξ, domain)
  cell_center_derivatives!(scheme, x_η, x, η, domain)
  cell_center_derivatives!(scheme, y_ξ, y, ξ, domain)
  cell_center_derivatives!(scheme, y_η, y, η, domain)

  return nothing
end

"""
    forward_metrics!(scheme::DiscretizationScheme, metrics, x::AbstractArray{T,3}, y::AbstractArray{T,3}, z::AbstractArray{T,3}) where {T}

Compute the forward metrics ∂xᵢ/∂ξᵢ, i.e., `x_ξ, x_η, x_ζ, y_ξ, y_η, y_ζ, z_ξ, z_η, z_ζ`, based on the centroid coordinates `x` and `y`, and `z`.

"""
function forward_metrics!(
  scheme::DiscretizationScheme,
  metrics,
  x::AbstractArray{T,3},
  y::AbstractArray{T,3},
  z::AbstractArray{T,3},
) where {T}

  # axes
  ξ, η, ζ = (1, 2, 3)

  if !(size(x) == size(y) == size(z))
    error(
      "Size mismatch for the given x, y, z coordinate arrays, they must all be the same"
    )
  end

  domain = CartesianIndices(x)

  @views begin
    @unpack x_ξ, x_η, x_ζ, y_ξ, y_η, y_ζ, z_ξ, z_η, z_ζ = metrics
  end

  cell_center_derivatives!(scheme, x_ξ, x, ξ, domain)
  cell_center_derivatives!(scheme, x_η, x, η, domain)
  cell_center_derivatives!(scheme, x_ζ, x, ζ, domain)
  cell_center_derivatives!(scheme, y_ξ, y, ξ, domain)
  cell_center_derivatives!(scheme, y_η, y, η, domain)
  cell_center_derivatives!(scheme, y_ζ, y, ζ, domain)
  cell_center_derivatives!(scheme, z_ξ, z, ξ, domain)
  cell_center_derivatives!(scheme, z_η, z, η, domain)
  cell_center_derivatives!(scheme, z_ζ, z, ζ, domain)

  return nothing
end

"""
    conservative_metric!(scheme::DiscretizationScheme, ξ̂x, y_η, y_ζ, z, deriv_axes, domain)

Compute the Jacobian-normalized conservative metric. This is taken from 
Thomas P, Lombard C. AIAA J 1979;17(10):1030–7 (https://doi.org/10.2514/3.61273).
The arguments are set up to mimic the formula for the metric ξ̂x, however, it can 
be applied to any other metric, e.g., ξ̂, η̂, ζ̂ for (x,y,z). The formula is
`ξ̂x = (y_η z)_ζ − (y_ζ z)_η`, which involved inner and outer derivative terms 
(derivatives are denoted by underscores). The inner derivative terms `(y_η, y_ζ)` 
are precomputed elsewhere by the discretization scheme `scheme`.
"""
function conservative_metric!(
  scheme::DiscretizationScheme,
  ξ̂x::AbstractArray{T,3},
  y_η::AbstractArray{T,3},
  y_ζ::AbstractArray{T,3},
  z::AbstractArray{T,3},
  deriv_axes,
  domain;
  ϵ=50eps(T),
) where {T}

  #
  if isnothing(scheme.cache)
    error(
      "The DiscretizationScheme must have a cache enabled to compute conservative metrics"
    )
  end

  if !(size(ξ̂x) == size(y_η) == size(y_ζ) == size(z))
    error("Size mismatch for the given fields, they must all be the same")
  end

  ζ, η = deriv_axes

  # ξ̂x = (y_η z)_ζ − (y_ζ z)_η
  ∂ζ = mappedarray(*, y_η, z)
  ∂η = mappedarray(*, y_ζ, z)

  cell_center_derivatives!(
    scheme,
    scheme.cache.outer_deriv_1,
    scheme.cache.∂²ϕ,
    scheme.cache.∂ϕ,
    ∂ζ, # (y_η z)_ζ
    ζ, # do along the ζ dimension
    domain;
    compute_gradients=true, # compute the gradients ∂²ϕ, ∂ϕ required for (y_η z)_ζ
  ) # 1st outer deriv term

  cell_center_derivatives!(
    scheme,
    scheme.cache.outer_deriv_2,
    scheme.cache.∂²ϕ,
    scheme.cache.∂ϕ,
    ∂η, # (y_ζ z)_η
    η, # do along the η dimension
    domain;
    compute_gradients=true, # compute the gradients ∂²ϕ, ∂ϕ required for (y_ζ z)_η
  ) # 2nd outer deriv term

  @. ξ̂x = scheme.cache.outer_deriv_1 - scheme.cache.outer_deriv_2
  @. ξ̂x = ξ̂x * (abs(ξ̂x) >= ϵ)
end

"""
    conservative_metrics!(scheme::DiscretizationScheme, x::AbstractArray{T,3}, y::AbstractArray{T,3}, z::AbstractArray{T,3}, forward_metrics, inverse_metrics) where {T}

Compute all the inverse metrics ∂ξ̂ᵢ/∂xᵢ using the conservative scheme from Thomas P, Lombard C. AIAA J 1979;17(10):1030–7 (https://doi.org/10.2514/3.61273) 
"""
function conservative_metrics!(
  scheme::DiscretizationScheme,
  x::AbstractArray{T,3},
  y::AbstractArray{T,3},
  z::AbstractArray{T,3},
  forward_metrics,
  inverse_metrics,
) where {T}

  # axes
  ξ, η, ζ = (1, 2, 3)

  if !(size(x) == size(y) == size(z))
    error(
      "Size mismatch for the given x, y, z coordinate arrays, they must all be the same"
    )
  end

  domain = CartesianIndices(x)

  @views begin
    @unpack ξ̂x, η̂x, ζ̂x, ξ̂y, η̂y, ζ̂y, ξ̂z, η̂z, ζ̂z = inverse_metrics
    @unpack y_ξ, y_η, y_ζ, x_ξ, x_η, x_ζ, z_ξ, z_η, z_ζ = forward_metrics
  end

  # ξ̂x = (y_η z)_ζ − (y_ζ z)_η
  conservative_metric!(scheme, ξ̂x, y_η, y_ζ, z, (ζ, η), domain)

  # η̂x = (y_ζ z)_ξ − (y_ξ z)_ζ
  conservative_metric!(scheme, η̂x, y_ζ, y_ξ, z, (ξ, ζ), domain)

  # ζ̂x = (y_ξ z)_η − (y_η z)_ξ
  conservative_metric!(scheme, ζ̂x, y_ξ, y_η, z, (η, ξ), domain)

  # ξ̂y = (z_η x)_ζ − (z_ζ x)_η
  conservative_metric!(scheme, ξ̂y, z_η, z_ζ, x, (ζ, η), domain)

  # η̂y = (z_ζ x)_ξ − (z_ξ x)_ζ
  conservative_metric!(scheme, η̂y, z_ζ, z_ξ, x, (ξ, ζ), domain)

  # ζ̂y = (z_ξ x)_η − (z_η x)_ξ
  conservative_metric!(scheme, ζ̂y, z_ξ, z_η, x, (η, ξ), domain)

  # ξ̂z = (x_η y)_ζ − (x_ζ y)_η
  conservative_metric!(scheme, ξ̂z, x_η, x_ζ, y, (ζ, η), domain)

  # η̂z = (x_ζ y)_ξ − (x_ξ y)_ζ
  conservative_metric!(scheme, η̂z, x_ζ, x_ξ, y, (ξ, ζ), domain)

  # ζ̂z = (x_ξ y)_η − (x_η y)_ξ
  conservative_metric!(scheme, ζ̂z, x_ξ, x_η, y, (η, ξ), domain)

  return nothing
end

function conservative_metrics!(
  scheme::DiscretizationScheme,
  x::AbstractArray{T,2},
  y::AbstractArray{T,2},
  forward_metrics,
  inverse_metrics,
) where {T}
  if size(x) != size(y)
    error("Size mismatch for the given x, y coordinate arrays, they must all be the same")
  end

  domain = CartesianIndices(x)

  @views begin
    @unpack ξ̂x, η̂x, ξ̂y, η̂y = inverse_metrics
    @unpack x_ξ, x_η, y_ξ, y_η, J = forward_metrics
  end

  @kernel inbounds = true function cons_metrics_2d_kernel!(
    xξ, xη, yξ, yη, ξx, ξy, ηx, ηy, jacobian
  )
    idx = @index(Global, Cartesian)
    _jacobian_matrix = @SMatrix [
      xξ[idx] xη[idx]
      yξ[idx] yη[idx]
    ]

    jacobian[idx] = det(_jacobian_matrix)

    _inv_jacobian = inv(_jacobian_matrix)
    ξx[idx] = _inv_jacobian[1, 1]
    ξy[idx] = _inv_jacobian[1, 2]
    ηx[idx] = _inv_jacobian[2, 1]
    ηy[idx] = _inv_jacobian[2, 2]
  end

  cons_metrics_2d_kernel!(scheme.backend)(
    x_ξ, x_η, y_ξ, y_η, ξ_x, ξ_y, η_x, η_y, J; ndrange=size(domain)
  )

  return nothing
end

function conservative_metrics!(
  ::DiscretizationScheme, x::AbstractArray{T,1}, forward_metrics, inverse_metrics
) where {T}
  @. inverse_metrics.ξx = inv(forward_metrics.x_ξ)
  @. jacobian = abs(forward_metrics.x_ξ)
  return nothing
end

"""
    symmetric_conservative_metric!(scheme::DiscretizationScheme, ξ̂x, y_η, y_ζ, z, deriv_axes, domain)

Compute the Jacobian-normalized conservative metric. This is taken from 
T. Nonomura et al. / Computers & Fluids 107 (2015) 242–255 [http://dx.doi.org/10.1016/j.compfluid.2014.09.025]
The arguments are set up to mimic the formula for the metric ξ̂x, however, it can 
be applied to any other metric, e.g., ξ̂, η̂, ζ̂ for (x,y,z). The formula is
`ξ̂x = (1/2) * ((y_η z - z_η y)_ζ − (y_ζ z - z_ζ y)_η)`, which involved inner
and outer derivative terms (derivatives are denoted by underscores). 
The inner derivative terms `(y_η, y_ζ)` are precomputed elsewhere by the 
discretization scheme `scheme`.
"""
function symmetric_conservative_metric!(
  scheme::DiscretizationScheme,
  ξ̂x,
  y_η,
  z_η,
  y_ζ,
  z_ζ,
  z,
  y,
  deriv_axes,
  domain,
  ϵ=50eps(eltype(z)),
)
  if isnothing(scheme.cache)
    error(
      "The DiscretizationScheme must have a cache enabled, i.e., DiscretizationScheme(;use_cache=true, celldims=(...)) to compute symmetric conservative metrics",
    )
  end

  ζ, η = deriv_axes

  ∂ζ = mappedarray((a, b, c, d) -> a * b - c * d, y_η, z, z_η, y)
  ∂η = mappedarray((a, b, c, d) -> a * b - c * d, y_ζ, z, z_ζ, y)

  # From Nonomura et. al
  # ξ̂x =  (1/2) * [ 
  #           (y_η z - z_η y)_ζ −   <-- this is the "∂ζ" inner term
  #           (y_ζ z - z_ζ y)_η     <-- this is the "∂η" inner term
  #      ]

  cell_center_derivatives!(
    scheme,
    scheme.cache.outer_deriv_1,
    scheme.cache.∂²ϕ,
    scheme.cache.∂ϕ,
    ∂ζ,
    ζ,
    domain;
    compute_gradients=true,
  ) # 1st outer deriv term

  cell_center_derivatives!(
    scheme,
    scheme.cache.outer_deriv_2,
    scheme.cache.∂²ϕ,
    scheme.cache.∂ϕ,
    ∂η,
    η,
    domain;
    compute_gradients=true,
  ) # 2nd outer deriv term

  @. ξ̂x = (1 / 2) * (scheme.cache.outer_deriv_1 - scheme.cache.outer_deriv_2)
  @. ξ̂x = ξ̂x * (abs(ξ̂x) >= ϵ)
end

"""
    symmetric_conservative_metrics!(scheme::DiscretizationScheme, x::AbstractArray{T,3}, y::AbstractArray{T,3}, z::AbstractArray{T,3}, forward_metrics, inverse_metrics) where {T}

Compute all the inverse metrics ∂ξ̂ᵢ/∂xᵢ using the symmetric conservative scheme from Nonomura et al. / Computers & Fluids 107 (2015) 242–255 [http://dx.doi.org/10.1016/j.compfluid.2014.09.025]
"""
function symmetric_conservative_metrics!(
  scheme::DiscretizationScheme,
  x::AbstractArray{T,3},
  y::AbstractArray{T,3},
  z::AbstractArray{T,3},
  forward_metrics,
  inverse_metrics,
) where {T}

  # axes
  ξ, η, ζ = (1, 2, 3)

  if !(size(x) == size(y) == size(z))
    error(
      "Size mismatch for the given x, y, z coordinate arrays, they must all be the same"
    )
  end

  domain = CartesianIndices(x)

  @views begin
    @unpack ξ̂x, η̂x, ζ̂x, ξ̂y, η̂y, ζ̂y, ξ̂z, η̂z, ζ̂z = inverse_metrics
    @unpack y_ξ, y_η, y_ζ, x_ξ, x_η, x_ζ, z_ξ, z_η, z_ζ = forward_metrics
  end

  # ξ̂x = (1/2) * [(y_η z - z_η y)_ζ - (y_ζ z - z_ζ y)_η]
  symmetric_conservative_metric!(scheme, ξ̂x, y_η, z_η, y_ζ, z_ζ, z, y, (ζ, η), domain)
  # ξ̂z = (1/2) * [(z_η x - x_η z)_ζ - (z_ζ x - x_ζ z)_η]
  symmetric_conservative_metric!(scheme, ξ̂z, z_η, x_η, z_ζ, x_ζ, x, z, (ζ, η), domain)
  # ξ̂y = (1/2) * [(x_η y - y_η x)_ζ - (x_ζ y - y_ζ x)_η]
  symmetric_conservative_metric!(scheme, ξ̂y, x_η, y_η, x_ζ, y_ζ, y, x, (ζ, η), domain)

  # η̂x = (1/2) * [(y_ζ z - z_ζ y)_ξ - (y_ξ z - z_ξ y)_ζ]
  symmetric_conservative_metric!(scheme, η̂x, y_ζ, z_ζ, y_ξ, z_ξ, z, y, (ξ, ζ), domain)
  # η̂y = (1/2) * [(z_ζ x - x_ζ z)_ξ - (z_ξ x - x_ξ z)_ζ]
  symmetric_conservative_metric!(scheme, η̂y, z_ζ, x_ζ, z_ξ, x_ξ, x, z, (ξ, ζ), domain)
  # η̂z = (1/2) * [(x_ζ y - y_ζ x)_ξ - (x_ξ y - y_ξ x)_ζ]
  symmetric_conservative_metric!(scheme, η̂z, x_ζ, y_ζ, x_ξ, y_ξ, y, x, (ξ, ζ), domain)

  # ζ̂x = (1/2) * [(y_ξ z - z_ξ y)_η - (y_η z - z_η y)_ξ]
  symmetric_conservative_metric!(scheme, ζ̂x, y_ξ, z_ξ, y_η, z_η, z, y, (η, ξ), domain)
  # ζ̂y = (1/2) * [(z_ξ x - x_ξ z)_η - (z_η x - x_η z)_ξ]
  symmetric_conservative_metric!(scheme, ζ̂y, z_ξ, x_ξ, z_η, x_η, x, z, (η, ξ), domain)
  # ζ̂z = (1/2) * [(x_ξ y - y_ξ x)_η - (x_η y - y_η x)_ξ]
  symmetric_conservative_metric!(scheme, ζ̂z, x_ξ, y_ξ, x_η, y_η, y, x, (η, ξ), domain)

  return nothing
end