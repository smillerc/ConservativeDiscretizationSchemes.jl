module CentralSchemes

using ..DiscretizationSchemes
using ..DiscretizationSchemes: DiscretizationScheme
# import ..DiscretizationSchemes: cell_center_derivative

export cell_center_derivatives!
export interface_derivative

struct CentralScheme{O,C,B} <: DiscretizationScheme
  cache::C
  backend::B
  nhalo::Int
end

function CentralScheme(
  order::Int, use_cache=true, celldims=nothing, backend=CPU(), T=Float64
)
  nhalo = 3
  if use_cache && isnothing(celldims)
    error(
      "When use_cache=true (default), celldims must be an NTuple providing the dimensions of the cell-based domain",
    )
  end

  if use_cache
    cache = (;
      ∂²ϕ=KernelAbstractions.zeros(backend, T, celldims),
      ∂ϕ=KernelAbstractions.zeros(backend, T, celldims),
      outer_deriv_1=KernelAbstractions.zeros(backend, T, celldims),
      outer_deriv_2=KernelAbstractions.zeros(backend, T, celldims),
    )
  else
    cache = nothing
  end

  return CentralScheme{order}(cache, backend, nhalo)
end

"""
    ϕᵢ₊½(ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃)

Reconstruct ϕ at the interface ᵢ₊½ using a 6th order central scheme
"""
@inline function ϕᵢ₊½(ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃)
  ((ϕᵢ₋₂ + ϕᵢ₊₃) − 8(ϕᵢ₋₁ + ϕᵢ₊₂) + 37(ϕᵢ + ϕᵢ₊₁)) / 60
end

"""
    cell_center_derivative(::CentralScheme{6}, ϕᵢ₋₃, ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ::T, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃, ϵ=eps(T)) where {T}

TBW
"""
function DiscretizationSchemes.cell_center_derivative(
  ::CentralScheme{6}, ϕᵢ₋₃, ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ::T, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃, ϵ=eps(T)
) where {T}
  _ϕᵢ₊½ = ϕᵢ₊½(ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃)
  _ϕᵢ₋½ = ϕᵢ₊½(ϕᵢ₋₃, ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ, ϕᵢ₊₁, ϕᵢ₊₂)
  _ϕ_ξ = _ϕᵢ₊½ - _ϕᵢ₋½
  ϕ_ξ = _ϕ_ξ * (abs(_ϕ_ξ) >= ϵ)
  return ϕ_ξ
end

"""
    interface_derivative(ϕᵢ₋₃, ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃, ϕᵢ₊₄)

TBW
"""
function interface_derivative(ϕᵢ₋₃, ϕᵢ₋₂, ϕᵢ₋₁, ϕᵢ, ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃, ϕᵢ₊₄)
  ∂ϕᵢ₊½ = (
    (3 / 8) * (ϕᵢ₊₁ - ϕᵢ) +
    (3 / 10) * (ϕᵢ₊₂ - ϕᵢ₋₁) +
    (1 / 15) * (ϕᵢ₋₂ - ϕᵢ₊₃) +
    (1 / 120) * (ϕᵢ₊₄ - ϕᵢ₋₃)
  )

  return ∂ϕᵢ₊½
end

"""
    cell_center_derivatives!(scheme::CentralScheme{6}, ϕ_ξ, ϕ, ξ::Int)

TBW
"""
function cell_center_derivatives!(scheme::CentralScheme{6}, ϕ_ξ, ϕ, ξ::Int)
  domain = CartesianIndices(ϕ)
  inner_domain = expand(domain, axis, -scheme.nhalo)

  for i in inner_domain
    ϕᵢ₋₃ = ϕ[shift(i, axis, -3)]
    ϕᵢ₋₂ = ϕ[shift(i, axis, -2)]
    ϕᵢ₋₁ = ϕ[shift(i, axis, -1)]
    ϕᵢ₊₁ = ϕ[shift(i, axis, +1)]
    ϕᵢ₊₂ = ϕ[shift(i, axis, +2)]
    ϕᵢ₊₃ = ϕ[shift(i, axis, +3)]

    ϕ_ξ[i] = cell_center_derivative(ϕᵢ₋₃, ϕᵢ₋₂, ϕᵢ₋₁, ϕ[i], ϕᵢ₊₁, ϕᵢ₊₂, ϕᵢ₊₃)
  end
end

end
