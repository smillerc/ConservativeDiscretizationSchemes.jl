
# @testset "MontoneExplicitGradientScheme6thOrder" 
begin
  using Plots

  function meshgrid(x, y)
    X = [x for _ in y, x in x]
    Y = [y for y in y, _ in x]
    X, Y
  end

  x, y = meshgrid(0.0:100.0, 0.0:100.0)

  xs = LinRange(0, 10, 100)
  ys = LinRange(0, 10, 100)
  A = [cos(x) for x in xs, y in ys]
  deriv = [-sin(x) / 10 for x in xs, y in ys]

  ϕ_ξ = zeros(size(A)...)
  ∂²ϕ = zeros(size(A)...)
  ∂ϕ = zeros(size(A)...)

  fill!(ϕ_ξ, NaN)
  fill!(∂²ϕ, NaN)
  fill!(∂ϕ, NaN)
  axis = 1
  domain = CartesianIndices(A)

  @test_nowarn begin
    MontoneExplicitGradientScheme6thOrder(; use_cache=false)
  end
  meg6 = MontoneExplicitGradientScheme6thOrder(; use_cache=false)

  cell_center_derivatives!(meg6, ϕ_ξ, ∂²ϕ, ∂ϕ, A, axis, domain; compute_gradients=true)

  # p1 = heatmap(A; title="ϕ")
  # p2 = heatmap(∂ϕ; title="∂ϕ")
  # p3 = heatmap(∂²ϕ; title="∂²ϕ")
  # p4 = heatmap(ϕ_ξ; title="ϕ_ξ")

  # plot(p1, p2, p3, p4; layout=(4, 1), legend=false, size=(600, 1600))
  # end

  # begin
  #   plot(A[10, :]; label="A")
  #   plot!(∂ϕ[10, :]; label="∂ϕ")
  #   plot!(ϕ_ξ[10, :]; label="ϕ_ξ")
  # end
  # d = @. abs(∂ϕ - ϕ_ξ)
  # maximum(d)
  # begin
  #   plot(A[:, 10]; label="A")
  #   # plot(d[:, 10]; label="d")
  #   plot(∂ϕ[:, 10]; label="∂ϕ")
  #   plot!(ϕ_ξ[:, 10]; label="ϕ_ξ")
  #   plot!(deriv[:, 10]; label="analytic")
  # end

  @test maximum(abs.(deriv .- ϕ_ξ)) < 5e-3
  @test maximum(abs.(deriv .- ∂ϕ)) < 5e-3

  # ξ̂x = zeros(size(A))
  # conservative_metric!(meg6, ξ̂x, y_η, y_ζ, z, deriv_axes, domain)
end

@testset "Conservative Metrics on Uniform 3D Grid" begin
  function meshgrid(x, y, z)
    X = zeros(length(x), length(y), length(z))
    Y = zeros(length(x), length(y), length(z))
    Z = zeros(length(x), length(y), length(z))
    for idx in CartesianIndices(X)
      i, j, k = idx.I
      X[idx] = x[i]
      Y[idx] = y[j]
      Z[idx] = z[k]
    end

    X, Y, Z
  end

  x, y, z = meshgrid(0.0:10.0, 0.0:10.0, 0.0:10.0)

  forward_metrics = (
    x_ξ=zeros(size(x)...),
    x_η=zeros(size(x)...),
    x_ζ=zeros(size(x)...),
    y_ξ=zeros(size(x)...),
    y_η=zeros(size(x)...),
    y_ζ=zeros(size(x)...),
    z_ξ=zeros(size(x)...),
    z_η=zeros(size(x)...),
    z_ζ=zeros(size(x)...),
  )

  inverse_metrics = (
    ξ̂x=zeros(size(x)...),
    η̂x=zeros(size(x)...),
    ζ̂x=zeros(size(x)...),
    ξ̂y=zeros(size(x)...),
    η̂y=zeros(size(x)...),
    ζ̂y=zeros(size(x)...),
    ξ̂z=zeros(size(x)...),
    η̂z=zeros(size(x)...),
    ζ̂z=zeros(size(x)...),
  )

  inverse_edge_metrics = (;
    j₊½=(
      ξ̂x=zeros(size(x)...),
      η̂x=zeros(size(x)...),
      ζ̂x=zeros(size(x)...),
      ξ̂y=zeros(size(x)...),
      η̂y=zeros(size(x)...),
      ζ̂y=zeros(size(x)...),
      ξ̂z=zeros(size(x)...),
      η̂z=zeros(size(x)...),
      ζ̂z=zeros(size(x)...),
    )
  )

  ξ, η, ζ = (1, 2, 3)
  domain = CartesianIndices(∂ϕ)

  @test_throws ErrorException begin
    MontoneExplicitGradientScheme6thOrder(; use_cache=true) # errors b/c no celldims are provided
  end

  meg6 = MontoneExplicitGradientScheme6thOrder(; use_cache=true, celldims=size(x))

  forward_metrics!(meg6, forward_metrics, x, y, z)

  conservative_metrics!(meg6, x, y, z, forward_metrics, inverse_metrics)
  @test all(isapprox.(inverse_metrics.ξ̂x, 1.0))
  @test all(isapprox.(inverse_metrics.η̂x, 0.0))
  @test all(isapprox.(inverse_metrics.ζ̂x, 0.0))
  @test all(isapprox.(inverse_metrics.ξ̂y, 0.0))
  @test all(isapprox.(inverse_metrics.η̂y, 1.0))
  @test all(isapprox.(inverse_metrics.ζ̂y, 0.0))
  @test all(isapprox.(inverse_metrics.ξ̂z, 0.0))
  @test all(isapprox.(inverse_metrics.η̂z, 0.0))
  @test all(isapprox.(inverse_metrics.ζ̂z, 1.0))

  symmetric_conservative_metrics!(meg6, x, y, z, forward_metrics, inverse_metrics)
  @test all(isapprox.(inverse_metrics.ξ̂x, 1.0))
  @test all(isapprox.(inverse_metrics.η̂x, 0.0))
  @test all(isapprox.(inverse_metrics.ζ̂x, 0.0))
  @test all(isapprox.(inverse_metrics.ξ̂y, 0.0))
  @test all(isapprox.(inverse_metrics.η̂y, 1.0))
  @test all(isapprox.(inverse_metrics.ζ̂y, 0.0))
  @test all(isapprox.(inverse_metrics.ξ̂z, 0.0))
  @test all(isapprox.(inverse_metrics.η̂z, 0.0))
  @test all(isapprox.(inverse_metrics.ζ̂z, 1.0))

  interpolate_to_edge!(meg6, inverse_edge_metrics.j₊½.η̂y, inverse_metrics.η̂y, 2)
  @test all(isapprox.(inverse_edge_metrics.j₊½.η̂y, 1.0))
end
