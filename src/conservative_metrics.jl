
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
  scheme::DiscretizationScheme, ξ̂x, y_η, y_ζ, z, deriv_axes, domain
)
  ζ, η = deriv_axes

  # ξ̂x = (y_η z)_ζ − (y_ζ z)_η
  ∂ζ = mappedarray(*, y_η, z)
  ∂η = mappedarray(*, y_ζ, z)
  cell_center_derivative!(scheme, scheme.∂₁, ∂ζ, ζ, domain) # 1st outer deriv term
  cell_center_derivative!(scheme, scheme.∂₂, ∂η, η, domain) # 2nd outer deriv term

  @. ξ̂x = scheme.∂₁ - cheme.∂₂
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
  scheme::DiscretizationScheme, ξ̂x, y_η, y_ζ, z, deriv_axes, domain
)
  ζ, η = deriv_axes

  ∂ζ = mappedarray((a, b, c, d) -> a * b - c * d, y_η, z, z_η, y)
  ∂η = mappedarray((a, b, c, d) -> a * b - c * d, y_ζ, z, z_ζ, y)

  # From Nonomura et. al
  # ξ̂x =  (1/2) * [ 
  #           (y_η z - z_η y)_ζ −   <-- this is the "∂ζ" inner term
  #           (y_ζ z - z_ζ y)_η     <-- this is the "∂η" inner term
  #      ]

  cell_center_derivative!(scheme, scheme.∂₁, ∂ζ, ζ, domain) # 1st outer deriv term
  cell_center_derivative!(scheme, scheme.∂₂, ∂η, η, domain) # 2nd outer deriv term

  @. ξ̂x = (1 / 2) * (scheme.∂₁ - cheme.∂₂)
end