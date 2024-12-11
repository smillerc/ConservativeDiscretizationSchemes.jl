
# @testset "MontoneExplicitGradientScheme6thOrder" 
begin
  using Plots

  xs = LinRange(0, 10, 100)
  ys = LinRange(0, 10, 100)
  A = [cos(x) for x in xs, y in ys]

  ϕ_ξ = zeros(size(A)...)
  ∂²ϕ = zeros(size(A)...)
  ∂ϕ = zeros(size(A)...)

  fill!(ϕ_ξ, NaN)
  fill!(∂²ϕ, NaN)
  fill!(∂ϕ, NaN)
  axis = 1
  domain = CartesianIndices(A)

  meg6 = MontoneExplicitGradientScheme6thOrder()

  cell_center_derivatives!(meg6, ϕ_ξ, ∂²ϕ, ∂ϕ, A, axis, domain; compute_gradients=true)

  p1 = heatmap(A; title="ϕ")
  p2 = heatmap(∂ϕ; title="∂ϕ")
  p3 = heatmap(∂²ϕ; title="∂²ϕ")
  p4 = heatmap(ϕ_ξ; title="ϕ_ξ")

  plot(p1, p2, p3, p4; layout=(4, 1), legend=false, size=(600, 1600))
end

begin
  plot(A[10, :]; label="A")
  plot!(∂ϕ[10, :]; label="∂ϕ")
  plot!(ϕ_ξ[10, :]; label="ϕ_ξ")
end
d = @. abs(∂ϕ - ϕ_ξ)
maximum(d)
deriv = [-sin(x) / 10 for x in xs, y in ys]
# begin
#   plot(A[:, 10]; label="A")
#   # plot(d[:, 10]; label="d")
#   plot(∂ϕ[:, 10]; label="∂ϕ")
#   plot!(ϕ_ξ[:, 10]; label="ϕ_ξ")
#   plot!(deriv[:, 10]; label="analytic")
# end

maximum(abs.(deriv .- ϕ_ξ))
maximum(abs.(deriv .- ∂ϕ))

@show extrema(d)
heatmap(d)