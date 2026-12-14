function adaptive_method_1D(f::Function, f_der::Function, x_0::Union{Float64,Float128,BigFloat},
                            N::Float64, C_N::Union{Float64,Float128,BigFloat}, C_f::Float64=1.;
                            ho::Bool=false, alt_stop::Bool=false,
                            bnd_C_N::Bool=true)::Tuple{Float64, Int}
    """
        adaptive_method_1D(f, f_der, x_0, N, C_N, C_f=1., ho=false, alt_stop=false, 
                           bnd_C_N=true) -> (t, cost)

    Implementation of adaptive method for estimating explosion time of 1D ODE.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `f_der` : Derivative of right-hand side.
    - `x_0` : Initial value of ODE.
    - `N` : Parameter used in computations.
    - `C_N` : Value for the correction constant.
    - `C_f` : Value for the C_f constant, only used if altStop is true (default: `1.`).
    - `ho` : Higher-order scheme is used if true (default: `false`). 
    - `alt_stop` : Flag indicating if normal stopping or using Prop 2 (default: `false`).
    - `bnd_C_N` : Flag indicating if C_N is bounded or using Prop 3 (default: `true`).

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.
    """
    t = 0; N_bar = 0; x = x_0
    if !ho 
        cost_const = 2
        if bnd_C_N
            stop_crit = N*C_N
        else
            stop_crit = N*C_N^2
        end
    else
        cost_const = 4
        stop_crit = sqrt(N)*C_N
    end
    while true
        if !ho 
            if bnd_C_N
                h = 1/(N*sqrt(f_der(x)))
            else
                h = 1/(N*C_N*sqrt(f_der(x)))
            end
            x += f(x)*h
            N_bar += 1
        else
            h = 1/(N^(1/2)*f_der(x)^(2/3))
            x += f(x)*h + 1/2*f(x)*f_der(x)*h^2
            N_bar += 1
        end
        t += h 

        if (!alt_stop & (N_bar >= stop_crit)) | (alt_stop & (f(x) > N^2/(4*C_f)))
            break
        end
    end
    return t, cost_const*N_bar
end

function uniform_method_1D(f::Function, x_0::Union{Float64,Float128,BigFloat}, N::Float64,
                           h_func::Function, fix_r::Union{Float64,BigFloat,Nothing}=nothing,
                           f_der::Union{Function,Nothing}=nothing,
                           ho::Bool=false)::Tuple{Float64, Int}
    """
        uniform_method_1D(f, x_0, N, h_func, fix_r=nothing, f_der=nothing,
                          ho=false) -> (t, cost)

    Function estimating explosion time of 1D ODE using uniform steps.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `x_0` : Initial value of ODE.
    - `N` : Parameter used in computations.
    - `h_func` : Function returning uniform step length used.
    - `fix_r` : Manually seting the upper integration limit r (default: `nothing`).
    - `f_der` : Derivative of right-hand side (default: `nothing`).
    - `ho` : Higher-order scheme is used if true (default: `false`). 

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.
    """
    t = 0; x = x_0
    if isnothing(fix_r)
        r = 2*max(x_0, 1)
        # Find r using that b'(r) = O(eps^alpha)
        while f_der(r) < log(N)^2*N
            r *= 1.001
        end
    elseif !isnothing(fix_r)
        r = fix_r
    end
    h = h_func(N, r)
    cost = 0
    while x < r
        if !ho
            x += f(x)*h
            cost += 1
        else
            x += f(x)*h + 1/2*f(x)*f_der(x)*h^2
            cost += 3
        end
        t += h
    end
    return t, cost
end

function adaptive_method_nD(f::Function, f_der::Function, 
                            x_0::Union{Vector{Float64},Vector{Float128},Vector{BigFloat}},
                            N::Float64, r_func::Function,
                            c::Union{Float64,Nothing}=nothing)::Tuple{Float64, Int}
    """
        adaptive_method_nD(f, f_der, x_0, N, r_func, c=nothing) -> (t, cost)

    Implementation of adaptive method for estimating explosion time of system of ODEs.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `f_der` : Derivative of right-hand side.
    - `x_0` : Initial value of ODE.
    - `N` : Parameter used in computations.
    - `r_func` : Function for setting r
    - `c` : Parameter c used when solving systems in the setting of Assumption C
            (default: `nothing`).

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.
    """
    t = 0; x = x_0
    r = r_func(N)
    cost = 0
    while norm(x) < r
        if isnothing(c) || (c > 2)
            # If in regular setting
            h = 1/(N*sqrt(opnorm(f_der(x))))
            cost += 2
        elseif c < 2
            # If solving problem in setting of Assumption C with c < 1
            h = N^(-(1/2 + 1/(2*(c-1))))*sqrt(norm(f(x))/(norm(f_der(x)*f(x))))
            cost += 4
        else
            # If solving problem in setting of Assumption C with c = 1
            h = sqrt(norm(f(x))/((N*log(N))^2*norm(f_der(x)*f(x))))
            cost += 4
        end
        x += f(x)*h
        t += h
    end
    return t, cost
end

function uniform_method_nD(f::Function, 
                           x_0::Union{Vector{Float64},Vector{Float128},Vector{BigFloat}},
                           N::Float64, r_func::Function, h_func::Function,
                           log_case::Bool=false)::Tuple{Float64, Int}
    """
        uniform_method_nD(f, x_0, N, r_func, h_func, log_case=false) -> (t, cost)

    Function estimating explosion time of system of ODEs using uniform steps.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `x_0` : Initial value of ODE.
    - `N` : Tolerance used in computations.
    - `r_func` : Function for setting r
    - `h_func` : Function returning uniform step length used.
    - `log_case` : Flag being true if in the setting of Assumption C (default: `false`).

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.
    """
    t = 0; x = x_0
    r = r_func(N)
    h = h_func(N)
    cost = 0
    while norm(x) < r
        x += f(x)*h
        t += h
        cost += 1
    end
    return t, cost
end

function hirota_ozawa(f::Function, n::Int, 
                      x_0::Union{Vector{Float64},Vector{Float128},Vector{BigFloat}},
                      s_0::Union{Float64,Float128,BigFloat} = 16,
                      gamma::Union{Float64,Float128,BigFloat} = 2, L::Int = 12,
                      k::Int = 4, tol::Float64 = 1e-10)::Tuple{Float64, Int}
    """
        hirota_ozawa(f, n, x_0, s_0=16, gamma=2, L=12, k=4, tol=1e-10) -> (t, cost)

    Function estimating explosion time of system of ODEs using the method by Hirota & Ozawa.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `n` : Number of equations in system + 1, giving the number of equations in the system
            for the arc length.
    - `x_0` : Initial value of ODE.
    - `s_0` : Initial arc length solving up to  (default: `16`).
    - `gamma` : Factor used to find length solving up to in next iteration (default: `2`).
    - `L` : Number of iterations, last length we solve for is s_0*gamma^L (default: `12`).
    - `k` : Number of recursions used for Aitken delta squared method (default: `4`).
    - `tol` : Tolerance used in computations (default: `1e-10`).

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of total time steps used in computations.
    """
    cost = 0
    # Right-hand side of system solving for the arc length
    function g!(ds, s, p, t)
        ds[1] = 1/sqrt(1+sum(f(s[2:n]).^2))
        ds[2:n] = f(s[2:n])/sqrt(1+sum(f(s[2:n]).^2))
    end
    alg = DP5();  atol=tol; rtol=tol
    s_l = s_0
    t = []
    # Solving system
    for i = 1:L
        prob = ODEProblem(g!, vcat([(0)], x_0),
                          ((0), s_l))
        sol = solve(prob, alg, abstol=atol, reltol=rtol)
        cost += sol.stats.nf
        index = length(sol.t)
        t_l_0 = sol.u[index][1]
        push!(t, [t_l_0])
        s_l *= gamma
    end
    # Performing Aitken delta squared
    for l = 1:L
        for k = 1:convert(Int, min(floor((l-1)/2), k))
            push!(t[l], t[l][k] - ((t[l][k]-t[l-1][k])^2/(t[l][k]-2*t[l-1][k]+t[l-2][k])))
        end
    end
    t_idx_1 = length(t)
    t_idx_2 = length(t[t_idx_1])
    t = !isnan(t[t_idx_1][t_idx_2]) ? t[t_idx_1][t_idx_2] : maximum(filter(!isnan, t[t_idx_1]))
    return t, cost
end

function cho(f::Function, x_0::Float64, H::Function, h::Float64)::Tuple{Float64, Int}
    """
        cho(f, x_0, H, h) -> (t, cost)

    Function estimating explosion time of ODEs by using the uniform method by Cho.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `x_0` : Initial value of ODE.
    - `H` : Function used in stopping criterion
    - `h` : Step length

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.    
    """
    x = x_0
    n = 0
    cost_per_iter = 2
    while h*H(x) < 1
        x += f(x)*h
        n += cost_per_iter
    end
    return h*n/cost_per_iter, n
end

function stuart_floater_x_sqrd(f_der::Function, x_0::Float64, H::Function,
                               N::Float64)::Tuple{Float64, Int}
    """
        stuart_floater_x_sqrd(f_der, x_0, H, N) -> (t, cost)

    Function estimating explosion time of x' = x^2 using the method by Stuart & Floater
    with a fully implicit scheme.

    # Arguments
    - `f_der` : Derivative of right-hand side.
    - `x_0` : Initial value of ODE.
    - `H` : Function used to find adaptive step length.
    - `N` : Parameter used in computations.

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.
    """
    r = 2
    # Find r using that b'(r) = O(eps^alpha) (see Remark 2 in v.1)
    while f_der(r) < log(N)^2*N
        r *= 1.001
    end
    h = 1/N
    t = 0
    x = x_0
    cost = 0
    while x < r
        cost += 1
        t += h*H(x)
        x = ((1 - sqrt(1-4*h))/(2*h))^cost*x_0
    end
    return t, cost
end

function mod_rescaling(f::Function, f_der::Function, x_0::Float64, alpha::Float64, beta::Float64,
                       lambda::Float64, M::Float64, h::Float64, ho::Bool,
                       H::Function)::Tuple{Float64, Int}
    """
        mod_rescaling(f, f_der, x_0, alpha, beta, lambda, M, h, ho, H) -> (t, cost)

    Function estimating explosion time of ODEs by using the method Modified rescaling
    algorithm by Cho and Wu.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `f_der` : Derivative of right-hand side.
    - `x_0` : Initial value of ODE.
    - `alpha` : Parameter used in rescaling
    - `beta` : Parameter used in rescaling
    - `lambda` : Parameter used in rescaling
    - `M` : Parameter deciding when rescaling is triggered
    - `h` : Step length
    - `ho` : Higher-order scheme is used if true. 
    - `H` : Function used in stopping criterion

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations.    
    """
    x = x_0; t = 0; n = 0; cost = 0
    done = false
    while !done
        while x < M
            x_prev = x
            if ho 
                x += f(x)*h + 1/2*f(x)*f_der(x)*h^2
                cost += 5
            else
                x += f(x)*h
                cost += 3
            end
            t += lambda^(n*beta)*h
            if (h*H(x_prev/lambda^(n*alpha))) < 1 && (h*H(x/lambda^(n*alpha)) >= 1)
                done = true
                break
            end
        end
        x *= lambda^alpha
        n += 1
    end
    return t, cost
end

function holm_wihler(f::Function, x_0::Vector{Float64}, c_f::Float64, alpha::Float64,
                     beta::Float64, gamma::Float64, N::Float64, dG::Bool=false,
                     tol::Float64=1e-16)::Tuple{Float64, Int}
    """
        holm_wihler(f, x_0, c_f, alpha, beta, gamma, N, dG=false, tol=1e-16) -> (t, cost)

    Function estiamting explosion time of ODEs by use of the method by Holm and Wihler.

    # Arguments
    - `f` : Function representing right-hand side of ODE.
    - `x_0` : Initial value of ODE.
    - `c_f` : Parameter used in computations.
    - `alpha` : Parameter related to growth of f
    - `beta` : Parameter related to growth of f
    - `gamma` : Parameter related to local Lipschitz property of f
    - `N` : Parameter used in computations.
    - `dG` : Using dG when this is true, cG otherwise (default: `false`).
    - `tol` : Tolerance used in computations (default: `1e-16`).

    # Returns
    - `t` : Estimate of explosion time.
    - `cost` : Number of iterations needed for computations. 
    """
    x = x_0; m = 0; t = 0; n = 0
    while true
        m += 1
        k_m = 1/c_f*gamma^(-beta)*1/N*(gamma-alpha/N)^(beta-1)*norm(x)^(1-beta)
        if t + k_m == t
            return t, n
        end
        x_next = x; x_current = 2 .*x 
        while norm(x_next .- x_current) > tol
            x_current = x_next
            if dG
                x_next = x .+ k_m.*f(x_current)
                n += 1
            else
                x_next = x .+ k_m/2 .*(f(x) .+ f(x_current))
                n += 2
            end
        end
        x = x_next
        t += k_m
    end
    return t, n
end

function plot_data(costs::Dict{String,Vector{Any}}, errors::Dict{String,Vector{Any}},
                   example::String)::Figure
    """
        plot_data(costs, errors, example) -> fig

    Function used to plot results from experiments. 

    # Arguments
    - `costs` : Dictionary mapping method name to vector of compuational costs.
    - `errors` : Dictionary mapping method name to vector of errors.
    - `example` : String deciding how to draw reference lines

    # Returns
    - `fig` : Figures with data from experiment.
    """
    fig = Figure(size = (1000, 675))
    fontsize = 23
    markersize = 13
    col = Makie.wong_colors()
    col_map = Dict("Adaptive" => col[1], "Adaptive HO" => col[1], "Uniform" => col[3],
                   "Uniform HO" => col[3], "Hirota & Ozawa" => col[2],
                   "Modified rescaling" => col[4], "MR_HO" => col[4],
                   "Holm & Wihler dG" => col[6], "Holm & Wihler cG HO" => col[6], "Cho" => col[7],
                   "Stuart & Floater" => col[5], "Log Uniform" => col[2])
    mrk = [:circle, :rect, :diamond, :utriangle, :dtriangle, :xcross, :cross]
    mrk_map = Dict("Adaptive" => mrk[1], "Adaptive HO" => mrk[1], "Uniform" => mrk[3],
                   "Uniform HO" => mrk[3], "Hirota & Ozawa" => mrk[2],
                   "Modified rescaling" => mrk[4], "MR_HO" => mrk[4],
                   "Holm & Wihler dG" => mrk[6], "Holm & Wihler cG HO" => mrk[6], "Cho" => mrk[7],
                   "Stuart & Floater" => mrk[5], "Log Uniform" => mrk[2])

    ax = Axis(fig[1,1],  xscale=log10, yscale=log10, xlabel="Cost",
              ylabel=L"|\overline{\tau}-\tau|", xlabelsize=fontsize, ylabelsize=fontsize,
              xticklabelsize=fontsize, yticklabelsize=fontsize)
    i = 1
    for name in sort(collect(keys(costs)))
        if !occursin("HO", name) & !occursin("dG", name)
            CairoMakie.scatter!(ax, costs[name], errors[name], label=name, marker=mrk_map[name],
                                color=col_map[name], markersize=markersize)
            lines!(ax, costs[name], errors[name], label=name, color=col_map[name])
            i += 1
        end
    end

    if example == "x_sqrd"
        CairoMakie.scatter!(ax, costs["Holm & Wihler dG"][7:end],
                            errors["Holm & Wihler dG"][7:end], label="Holm & Wihler dG",
                            marker=mrk_map["Holm & Wihler dG"], color=col_map["Holm & Wihler dG"], 
                            markersize=markersize)
        lines!(ax, costs["Holm & Wihler dG"][7:end], errors["Holm & Wihler dG"][7:end],
               label="Holm & Wihler dG", color=col_map["Holm & Wihler dG"])

        ax1 = Axis(fig[1,2],  xscale=log10, yscale=log10, xlabel="Cost",
              ylabel=L"|\overline{\tau}-\tau|", xlabelsize=fontsize, ylabelsize=fontsize,
              xticklabelsize=fontsize, yticklabelsize=fontsize)
        CairoMakie.scatter!(ax1, costs["Adaptive HO"], errors["Adaptive HO"], label="Adaptive",
                            marker=mrk_map["Adaptive HO"], color=col_map["Adaptive HO"],
                            markersize=markersize)
        lines!(ax1, costs["Adaptive HO"], errors["Adaptive HO"], label="Adaptive", 
               color=col_map["Adaptive HO"])
        CairoMakie.scatter!(ax1, costs["Hirota & Ozawa"], errors["Hirota & Ozawa"],
                            label="Hirota & Ozawa", marker=mrk_map["Hirota & Ozawa"],
                            color=col_map["Hirota & Ozawa"], markersize=markersize)
        lines!(ax1, costs["Hirota & Ozawa"], errors["Hirota & Ozawa"], label="Hirota & Ozawa",
               color=col_map["Hirota & Ozawa"])
        CairoMakie.scatter!(ax1, costs["MR_HO"][1:10], errors["MR_HO"][1:10],
                            label="Modified rescaling", marker=mrk_map["Modified rescaling"],
                            color=col_map["Modified rescaling"], markersize=markersize)
        lines!(ax1, costs["MR_HO"][1:10], errors["MR_HO"][1:10], label="Modified rescaling",
               color=col_map["Modified rescaling"])
        CairoMakie.scatter!(ax1, costs["Uniform HO"], errors["Uniform HO"], label="Uniform",
                            marker=mrk_map["Uniform HO"], color=col_map["Uniform HO"],
                            markersize=markersize)
        lines!(ax1, costs["Uniform HO"], errors["Uniform HO"], label="Uniform",
               color=col_map["Uniform HO"])
        CairoMakie.scatter!(ax1, costs["Holm & Wihler cG HO"], errors["Holm & Wihler cG HO"], 
                            label="Holm & Wihler cG", marker=mrk_map["Holm & Wihler cG HO"],
                            color=col_map["Holm & Wihler cG HO"],
                            markersize=markersize)
        lines!(ax1, costs["Holm & Wihler cG HO"], errors["Holm & Wihler cG HO"], 
               label="Holm & Wihler cG", color=col_map["Holm & Wihler cG HO"])

        axislegend(ax1, merge=true, position=:rt, framevisible=false, labelsize=fontsize)
        hidespines!(ax1, :t, :r)
        hidedecorations!(ax1, ticks=false, ticklabels=false, label=false, minorticks=false)

        lines!(ax, costs["Adaptive"], 6 ./costs["Adaptive"], linestyle=:dashdot, color=:black)
        text!(ax, costs["Adaptive"][4], 2.4 ./costs["Adaptive"][7], text =L"\text{Cost}^{-1}",
              align=(:left, :top), fontsize=fontsize)
        lines!(ax, costs["Uniform"], 2*log.(costs["Uniform"]) ./costs["Uniform"],
               linestyle=:dashdot, color=:black)
        text!(ax, costs["Uniform"][end-7], 1.5*log(costs["Uniform"][5])/costs["Uniform"][5],
              text =L"\log(\text{Cost})\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)

        lines!(ax1, costs["Adaptive HO"], (30 ./costs["Adaptive HO"]).^2, linestyle=:dashdot,
               color=:black)
        text!(ax1, costs["Adaptive HO"][7], (20/costs["Adaptive HO"][end-8])^2,
              text=L"\text{Cost}^{-2}", align=(:left, :top), fontsize=fontsize)
        lines!(ax1, costs["MR_HO"][1:10], 
               40*log.(costs["MR_HO"][1:10]).^2 ./(costs["MR_HO"][1:10].^2), linestyle=:dashdot,
               color=:black)
        text!(ax1, 0.6*costs["MR_HO"][3], 30*log(costs["MR_HO"][9])^2/(costs["MR_HO"][9]^2),
              text =L"\log(\text{Cost})^2\text{Cost}^{-2}", align=(:left, :top), fontsize=fontsize)
        lines!(ax1, costs["Uniform HO"], 1.8 ./costs["Uniform HO"], label="Uniform",
               linestyle=:dashdot, color=:black)
        text!(ax1, costs["Uniform HO"][8], 2.4 ./costs["Uniform HO"][6],
              text =L"\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)
    elseif example == "exp_x_2"
        lines!(ax, costs["Adaptive"], 8*(2^(1/4)*gamma(3/4, 1/2))^2 ./costs["Adaptive"], 
               linestyle=:solid, color=:black)
        lines!(ax, costs["Adaptive"], 0.35 ./costs["Adaptive"], linestyle=:dashdot, color=:black)
        text!(ax, costs["Adaptive"][5], 2 ./costs["Adaptive"][end-1], text =L"\text{Cost}^{-1}",
              align=(:left, :top), fontsize=fontsize)
        lines!(ax, costs["Uniform"], 0.06.*log.(costs["Uniform"]) ./costs["Uniform"],
               linestyle=:dashdot, color=:black)
        text!(ax, 1.4*costs["Uniform"][end-2], 
              0.25.*log(costs["Uniform"][end-1])/costs["Uniform"][end-1],
              text=L"\log(\text{Cost})\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)
        ax.ylabel = L"|\overline{\tau}-\tau_{\text{ref}}|"
    elseif example == "poly_sin"
        lines!(ax, costs["Adaptive"], 224/9 ./costs["Adaptive"], linestyle=:solid, color=:black)
        lines!(ax, costs["Adaptive"], 1.7 ./costs["Adaptive"], linestyle=:dashdot, color=:black)
        text!(ax, costs["Adaptive"][3], 1 ./costs["Adaptive"][1], text =L"\text{Cost}^{-1}",
              align=(:left, :top), fontsize=fontsize)
        lines!(ax, costs["Uniform"], 0.05.*log.(costs["Uniform"]) ./costs["Uniform"],
               linestyle=:dashdot, color=:black)
        text!(ax, 1.4*costs["Uniform"][end-4], 
              0.15.*log(costs["Uniform"][end])/costs["Uniform"][end],
              text=L"\log(\text{Cost})\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)
        ax.ylabel = L"|\overline{\tau}-\tau_{\text{ref}}|"
    elseif example == "simple_multidim"
        lines!(ax, costs["Adaptive"], 0.3 ./costs["Adaptive"], linestyle=:dashdot, color=:black)
        text!(ax, costs["Adaptive"][1], 0.4 ./costs["Adaptive"][3], text =L"\text{Cost}^{-1}",
              align=(:left, :top), fontsize=fontsize)
        lines!(ax, costs["Log Uniform"], 0.075 .*log.(costs["Log Uniform"]) ./costs["Log Uniform"],
               linestyle=:dashdot, color=:black)
        text!(ax, costs["Log Uniform"][end-3],
              0.2*log(costs["Log Uniform"][end-3])/costs["Log Uniform"][end-3],
              text=L"\log(\text{Cost})\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)
        lines!(ax, costs["Uniform"], 0.2 ./costs["Uniform"] .^(1/2), linestyle=:dashdot,
               color=:black)
        text!(ax, costs["Uniform"][1], 6.5 ./costs["Uniform"][end-1]^(1/2), 
              text =L"\text{Cost}^{-1/2}", align=(:left, :top), fontsize=fontsize)
    elseif example == "coupled_problem"
        lines!(ax, costs["Adaptive"], 1.15 ./costs["Adaptive"], linestyle=:dashdot, color=:black)
        text!(ax, costs["Adaptive"][end-3], 1 ./costs["Adaptive"][end-1], 
              text =L"\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)
        lines!(ax, costs["Uniform"], 0.25 .*log.(costs["Uniform"]) ./costs["Uniform"],
               linestyle=:dashdot, color=:black)
        text!(ax, costs["Uniform"][2], 1 .*log(costs["Uniform"][3])/costs["Uniform"][3],
              text=L"\log(\text{Cost})\text{Cost}^{-1}", align=(:left, :top), fontsize=fontsize)
        ax.ylabel = L"|\overline{\tau}-\tau_{\text{ref}}|"
    end

    if example == "simple_multidim"
        axislegend(ax, merge=true, position=:rb, framevisible=false, labelsize=fontsize)
    else
        axislegend(ax, merge=true, position=:rt, framevisible=false, labelsize=fontsize)
    end
    hidespines!(ax, :t, :r)
    hidedecorations!(ax, ticks=false, ticklabels=false, label=false, minorticks=false)
    return fig
end

function plot_data_xlogx(costs::Dict{String,Vector{Any}}, errors::Dict{String,Vector{Any}},
                         N::Vector{Float64}, c::Float64, multidim::Bool)::Figure
    """
        plot_data_xlogx(costs, errors, N, c, multidim) -> fig

    Function used to plot results from experiments where the rhs has a log-factor. 

    # Arguments
    - `costs` : Dictionary mapping method name to vector of compuational costs.
    - `errors` : Dictionary mapping method name to vector of errors.
    - `N` : List containing Ns used in computation
    - `c` : Variable for exponent used in rhs to get correct labels and placement.
    - `multidim` : Flag used to signal if we are in the multidim case

    # Returns
    - `fig` : Figures with data from experiment.
    """
    fig = Figure(size = (1000, 500))
    fontsize = 23
    markersize = 13
    markers = [:circle, :rect, :diamond, :utriangle, :xcross]

    ax = Axis(fig[1,1],  xscale=log10, yscale=log10, xlabel="Cost",
              ylabel=L"|\overline{\tau}-\tau|", xlabelsize=fontsize, ylabelsize=fontsize,
              xticklabelsize=fontsize, yticklabelsize=fontsize, title="c = $c", titlesize=fontsize)
    for (j, name) in enumerate(sort(collect(keys(costs))))
        CairoMakie.scatter!(ax, costs[name], errors[name], label=name, marker=markers[j],
                            markersize=markersize)
        lines!(ax, costs[name], errors[name], label=name,)
    end
    if multidim
        if c == 1
            lines!(ax, costs["Adaptive"], 0.005 .*log.(costs["Adaptive"]).^2 ./costs["Adaptive"],
                   linestyle=:dashdot, color=:black)
            text!(ax, costs["Adaptive"][1], 1 ./costs["Adaptive"][4],
                  text=L"\log(\text{Cost})^2\text{Cost}^{-1}", align=(:left, :top),
                  fontsize=fontsize)
            lines!(ax, costs["Uniform"], 0.007 ./costs["Uniform"].^(1/2), linestyle=:dashdot,
                   color=:black)
            text!(ax, costs["Uniform"][end-1], 0.008 ./costs["Uniform"][end-2].^(1/2),
                  text=L"\text{Cost}^{-1/2}", align=(:left, :top), fontsize=fontsize)
        else
            lines!(ax, costs["Adaptive"], 5.45 ./costs["Adaptive"].^(1/2), linestyle=:dashdot,
                   color=:black)
            text!(ax, costs["Adaptive"][3], 2. ./costs["Adaptive"][1].^(1/2),
                  text=L"\text{Cost}^{-1/2}", align=(:left, :top), fontsize=fontsize)
            lines!(ax, costs["Uniform"], 2.5 ./costs["Uniform"].^(1/3), linestyle=:dashdot,
                   color=:black)
            text!(ax, costs["Uniform"][end-1], 1 ./costs["Uniform"][end-3].^(1/3),
                  text=L"\text{Cost}^{-1/3}", align=(:left, :top), fontsize=fontsize)
        end
        ax.ylabel = L"|\overline{\tau}-\tau_{\text{ref}}|"
    else
        x_0 = 2.0
        if c == 1
            u(x) = sqrt(1+2/x)
            corr_const = N -> -2*u(N)+log((u(N)+1)/(u(N)-1))+2*u(log(x_0))-log((u(log(x_0))+1)/(u(log(x_0))-1))
            lines!(ax, costs["Adaptive"], 2 .*corr_const.(N).^2 ./costs["Adaptive"],
                   linestyle=:solid, color=:black)
            text!(ax, 1.25*costs["Adaptive"][end], 3 ./costs["Adaptive"][5],
                  text=L"\log(\text{Cost})^2\text{Cost}^{-1}", align=(:left, :top),
                  fontsize=fontsize)
            lines!(ax, costs["Uniform"], 0.9 ./costs["Uniform"].^(1/2), linestyle=:dashdot,
                   color=:black)
            text!(ax, costs["Uniform"][end-1], 0.95 ./costs["Uniform"][end-2].^(1/2),
                  text=L"\text{Cost}^{-1/2}", align=(:left, :top), fontsize=fontsize)
        else
            corr_const = N -> 2/(1-c)*sqrt(1+(1+c)/log(x_0))*((N/c)^((1-c)/(2*c))-(log(x_0))^((1-c)/(2*c)))
            lines!(ax, costs["Adaptive"], 2 .*corr_const.(N).^2 ./costs["Adaptive"],
                   linestyle=:solid, color=:black)
            lines!(ax, costs["Adaptive"], 0.7 ./costs["Adaptive"].^(1/2), linestyle=:dashdot,
                   color=:black)
            text!(ax, costs["Adaptive"][end-1], 0.09 ./costs["Adaptive"][2].^(1/2),
                  text=L"\text{Cost}^{-1/2}", align=(:left, :top), fontsize=fontsize)
            lines!(ax, costs["Uniform"], 1.15 ./costs["Uniform"].^(1/3), linestyle=:dashdot,
                   color=:black)
            text!(ax, costs["Uniform"][end-1], 1.15 ./costs["Uniform"][end-2].^(1/3),
                  text=L"\text{Cost}^{-1/3}", align=(:left, :top), fontsize=fontsize)
        end
    end
    axislegend(ax, merge=true, position=:rt, framevisible=false, labelsize=fontsize)
    hidespines!(ax, :t, :r)
    hidedecorations!(ax, ticks=false, ticklabels=false, label=false, minorticks=false)
    return fig
end
