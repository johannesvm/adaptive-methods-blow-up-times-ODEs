using JLD2
using LambertW
using Quadmath
using Integrals
using CairoMakie
CairoMakie.activate!(type = "pdf")
using LaTeXStrings
using DoubleFloats
using LinearAlgebra
using SpecialFunctions
using DifferentialEquations

include("methods.jl")

function x_sqrd(run_comp::Bool=true)
    """
        x_sqrd(run_comp=true)

    Run and plot the results of a numerical experiment where f(x) = x^2. 

    # Arguments
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "x_sqrd"
    println("Running example: $example")
    if run_comp
        x_0 = 0.75
        f = x -> x^2
        f_der = x -> 2*x
        corr_const = 2*sqrt(2)/sqrt(x_0)
        corr_const_HO = 3*2^(2/3)/(x_0^(1/3))
        C_f = 1.0
        true_solution = 1/x_0
        r = N -> N
        h_uni = (N, r) -> min(1/(N*log(f(r)/f(x_0))), 1/(2*f_der(r)))
        N_start = 10; N_stop = 24
        Ns = [2.0^i for i = N_start:N_stop]

        methods = Dict(["Adaptive" => N -> adaptive_method_1D(f, f_der, x_0, N, 
                                                              corr_const),
                        "Adaptive HO" => N -> adaptive_method_1D(f, f_der, x_0, N,
                                                                 corr_const_HO, ho=true),
                        "Uniform" => N -> uniform_method_1D(f, x_0, N, h_uni, r(N)),
                        "Hirota & Ozawa" => N -> N,
                        "Stuart & Floater" => N -> stuart_floater_x_sqrd(f_der, x_0, x -> x/f(x),
                                                                         N),
                        "Modified rescaling" => N -> mod_rescaling(f, f_der, x_0, 1.0, 1.0, 1/2, 
                                                                   2.0, 2.0^4/N, false, 
                                                                   x -> sqrt(x)),
                        "MR_HO" => N -> mod_rescaling(f, f_der, x_0, 1.0, 1.0, 1/2, 2.0, 2.0^4/N,
                                                      true, x -> sqrt(x)),
                        "Cho" => N -> cho(f, x_0, x -> x, 1/(N*2.0^4)),
                        "Uniform HO" => N -> uniform_method_1D(f, x_0, N, (N, r) -> 1/N, N, f_der,
                                                               true),
                        "Holm & Wihler dG" => N -> holm_wihler(x -> [f(x[1])], [x_0], 1.0, 1.0, 
                                                               2.0, 2.0, N, true),
                        "Holm & Wihler cG HO" => N -> holm_wihler(x -> [f(x[1])], [x_0], 1.0, 1.0,
                                                                  2.0, 2.0, N/2^10, false),
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            for (name, method) in methods
                if (name != "Hirota & Ozawa") & (!occursin("HO", name) | (N > 2^(11)))
                    tau, cost = method(N)
                    push!(errors[name], abs(tau - true_solution))
                    push!(costs[name], cost)
                end
            end
        end

        shift = 8
        for N in [2.0^i for i = N_stop-1:N_stop+shift]
            for (name, method) in methods
                if (name == "Adaptive HO") | ((name == "Holm & Wihler cG HO") & (N < 2.0^(26)))
                    tau, cost = method(N)
                    push!(errors[name], abs(tau - true_solution))
                    push!(costs[name], cost)
                end
            end
        end

        gamma_start = 1; gamma_jump = 1; gamma_end = 11
        for gamma_exp in gamma_start:gamma_jump:gamma_end
            tau, cost = hirota_ozawa(x -> [f(x[1])], 2, [x_0], 1.01, 1.03^(1*gamma_exp))
            push!(errors["Hirota & Ozawa"], abs(tau - true_solution))
            push!(costs["Hirota & Ozawa"], cost)
        end
        @save "./data/$example.jld2" costs errors
    else
        @load "./data/$example.jld2" costs errors
    end

    fig = plot_data(costs, errors, example)
    save("./figures/$example.pdf", fig)
end

function exp_x_2(run_comp::Bool=true)
    """
        exp_x_2(run_comp=true)

    Run and plot the results of a numerical experiment where f(x) = exp(x^2).

    # Arguments
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "exp_x_2"
    println("Running example: $example")
    if run_comp
        x_0 = 1.0
        f = x -> exp(x^2)
        f_der = x -> 2*x*exp(x^2)
        h_uni = (N, r) -> min(1/(N*log(f(r)/f(x_0))), 1/(2*f_der(r)))
        N_start = 9; N_stop = N_start + 9
        Ns = [2.0^i for i = N_start:N_stop]
        pseudo_sol = adaptive_method_1D(f, f_der, x_0, 2.0^(N_stop+8), 0., alt_stop=true)[1]
        methods = Dict(["Adaptive" => N -> adaptive_method_1D(f, f_der, x_0, N, 0.,
                                                              alt_stop=true),
                        "Uniform" => N -> uniform_method_1D(f, x_0, N/2.0^3, h_uni, nothing,
                                                            f_der),
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            for (name, method) in methods
                if name != "Hirota & Ozawa"
                    tau, cost = method(N)
                    push!(errors[name], abs(tau - pseudo_sol))
                    push!(costs[name], cost)
                end
            end
        end
        @save "./data/$example.jld2" costs errors
    else
        @load "./data/$example.jld2" costs errors
    end

    fig = plot_data(costs, errors, example)
    save("./figures/$example.pdf", fig)
end

function xlogx_c(c::Float64, N_start::Int, N_stop::Int, run_comp::Bool=true)
    """
        xlogx_c(c, N_start, N_stop, run_comp=true)

    Run and plot the results of a numerical experiment where f(x) = xlog(x)^(1+c).

    # Arguments
    - `c` : Parameter used to set exponent of log-factor in f(x).
    - `N_start` : Parameter setting largest tolerance.
    - `N_stop` : Parameter setting smallest tolerance.
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "xlogx_$(c)"
    println("Running example: $example")
    if run_comp
        x_0 = BigFloat("2", precision=256)
        f = x -> x*log(x)^(1+c)
        f_der = x -> log(x)^(1+c) + (1+c)*log(x)^(c)
        if c == 1
            u(x) = sqrt(1+2/x)
            corr_const = N -> -2*u(N)+log((u(N)+1)/(u(N)-1))+2*u(log(x_0))-log((u(log(x_0))+1)/(u(log(x_0))-1))
        else
            corr_const = N -> 2/(1-c)*sqrt(1+(1+c)/log(x_0))*((N/c)^((1-c)/(2*c)))
        end
        r = N -> exp((BigFloat("1", precision=256)*c*1/N)^(-1/c))
        true_solution = 1/(c*log(x_0)^c)
        h_uni = (N, r) -> (1/N)^(1+1/c)
        Ns = [2.0^i for i = N_start:N_stop]

        methods = Dict(["Adaptive" => N -> adaptive_method_1D(f, f_der, x_0, N, corr_const(N), 
                                                              bnd_C_N=false),
                        "Uniform" => N -> uniform_method_1D(f, x_0, N, h_uni, r(N)),
                        "Hirota & Ozawa" => N -> N
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            println(log2(N))
            for (name, method) in methods
                if name != "Hirota & Ozawa"
                    tau, cost = method(N)
                    push!(errors[name], abs(tau - true_solution))
                    push!(costs[name], cost)
                end
            end
        end
        if c == 1/2
            gamma_end = 1601
        else
            gamma_end = 1001;
        end
        gamma_start = 1; gamma_jump = 200
        for gamma_exp in gamma_start:gamma_jump:gamma_end
            println(gamma_exp)
            tau, cost = hirota_ozawa(x -> [x[1]*log(x[1])^(1 + c)], 2, [x_0],
                                     BigFloat(8.0, precision=256),
                                     BigFloat(10.0, precision=256)^(4*gamma_exp))
            push!(errors["Hirota & Ozawa"], abs(tau - true_solution))
            push!(costs["Hirota & Ozawa"], cost)
        end
        @save "./data/$example.jld2" costs errors
    else
        @load "./data/$example.jld2" costs errors
    end

    Ns = [2.0^i for i = N_start:N_stop]
    fig = plot_data_xlogx(costs, errors, Ns, c, false)
    save("./figures/$example.pdf", fig)
end

function poly_sin(run_comp::Bool=true)
    """
        poly_sin(run_comp=true)

    Run and plot the results of a numerical experiment where f(x) = exp(x^2).

    # Arguments
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "poly_sin"
    println("Running example: $example")
    if run_comp
        x_0 = 1.0
        f = x -> x^4 + x^2*sin(x^2)
        g = x -> 7*x^3
        h_uni = (N, r) -> min(1/(N*log(f(r)/f(x_0))), 1/(2*g(r)))
        N_start = 16; N_stop = 28
        Ns = [2.0^i for i = N_start:N_stop]
        pseudo_sol = adaptive_method_1D(f, g, x_0, 2.0^(N_stop+6), 0., alt_stop=true)[1]
        methods = Dict(["Adaptive" => N -> adaptive_method_1D(f, g, x_0, N, 0., alt_stop=true),
                        "Uniform" => N -> uniform_method_1D(f, x_0, N/2.0^3, h_uni, nothing, g)
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            println(log2(N))
            for (name, method) in methods
                if ((name != "Uniform") | (N < 2^26))
                    tau, cost = method(N)
                    push!(errors[name], abs(tau - pseudo_sol))
                    push!(costs[name], cost)
                end
            end
        end
        @save "./data/$example.jld2" costs errors
    else
        @load "./data/$example.jld2" costs errors
    end

    fig = plot_data(costs, errors, example)
    save("./figures/$example.pdf", fig)
end

function simple_multidim(run_comp::Bool=true)
    """
        simple_multidim(run_comp=true)

    Run and plot the results of a numerical experiment with a simple uncoupled rhs.

    # Arguments
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "simple_multidim"
    println("Running example: $example")
    if run_comp
        x_0 = [2^(1/2), 1] 
        alpha = 2.0; gamma = 4;
        f = x -> [x[1]^3, x[2]^5]
        f_der = x -> [3*x[1]^2 0; 0 5*x[2]^4]
        h_uni = N -> 2*N^(-gamma/alpha)
        h_uni_log = N -> 1/2*1/(N*log(N))
        r = N -> sqrt(N)
        true_solution = min(1/(2*x_0[1]^2), 1/(4*x_0[2]^4))
        N_start = 14; N_stop = 21
        Ns = [2.0^i for i = N_start:N_stop]
        methods = Dict(["Adaptive" => N -> adaptive_method_nD(f, f_der, x_0, N, r),
                        "Uniform" => N -> uniform_method_nD(f, x_0, 2.0^(-6)*N, r, h_uni),
                        "Log Uniform" => N -> uniform_method_nD(f, x_0, N, r, h_uni_log)
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            for (name, method) in methods
                tau, cost = method(N)
                push!(errors[name], abs(tau - true_solution))
                push!(costs[name], cost)
            end
        end
        @save "./data/$example.jld2" costs errors
    else
        @load "./data/$example.jld2" costs errors
    end

    fig = plot_data(costs, errors, example)
    save("./figures/$example.pdf", fig)
end

function coupled_problem(pseudo_steps::Int=10, run_comp::Bool=true)
    """
        coupled_problem(pseudo_steps=10, run_comp=true)

    Run and plot the results of a numerical experiment with a simple uncoupled rhs. 

    # Arguments
    - `pseudo_steps` : Parameter setting tolerance used for pseudo solution (default: `10`).
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "coupled_problem"
    println("Running example: $example")
    if run_comp
        x_0 = [1.0, 2.0] 
        f = x -> [x[1]^3 + x[1]*x[2]^2, x[2]^3 + x[1]^2*x[2]]
        f_der = x -> [3*x[1]^2+x[2]^2 2*x[1]*x[2]; 2*x[1]*x[2] x[1]^2+3*x[2]^2]
        h_uni = N -> 1/3*1/(N*log(N))
        r = N -> sqrt(N/2)
        N_start = 10; N_stop = 21
        Ns = [2.0^i for i = N_start:N_stop]
        pseudo_solution = adaptive_method_nD(f, f_der, x_0, 2.0^(N_stop+pseudo_steps), r)[1]
        methods = Dict(["Adaptive" => N -> adaptive_method_nD(f, f_der, x_0, N, r),
                        "Uniform" => N -> uniform_method_nD(f, x_0, N, r, h_uni),
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            for (name, method) in methods
                tau, cost = method(N)
                push!(errors[name], abs(tau - pseudo_solution))
                push!(costs[name], cost)
            end
        end
        @save "./data/$example.jld2" costs errors
    else
        @load "./data/$example.jld2" costs errors
    end

    fig = plot_data(costs, errors, example)
    save("./figures/$example.pdf", fig)
end

function log_multidim(c::Float64, N_start::Int=7, N_stop::Int=13, pseudo_steps::Int=4,
                      h_uni_factor::Float64=1/2.25, run_comp::Bool=true)
    """
        log_multidim(c, N_start=-7, N_stop=-13, pseudo_steps=4, h_uni_factor=1/2.25,
                     run_comp=true)

    Run and plot the results of a numerical experiment where the rhs is a system with
    log-factors.

    # Arguments
    - `c` : Parameter used to set exponent of log-factor in f(x).
    - `N_start` : Parameter setting largest tolerance (default: `7`).
    - `N_stop` : Parameter setting smallest tolerance (default: `13`).
    - `pseudo_steps` : Parameter setting tolerance used for pseudo solution (default: `4`).
    - `h_uni_factor` : Factor multiplied with uniform step length (default: `1/2.25`).
    - `run_comp` : Running all computations if true, else read from file (default: `true`).
    """
    example = "log_multidim_$c"
    println("Running example: $example")
    if run_comp
        x_0 = [BigFloat("4", precision=256), BigFloat("3", precision=256)] 
        f = x -> [x[1]*log(x[1]^2 + 2*x[2]^2)^(c+1), x[2]*log(2*x[1]^2 + x[2]^2)^(c+1)]
        f_der = x -> [log(x[1]^2+2*x[2]^2)^(c+1)+2*(1+c)*x[1]^2/(x[1]^2+2*x[2]^2)*log(x[1]^2+2*x[2]^2)^c 4*(c+1)*x[1]*x[2]/(x[1]^2+2*x[2]^2)*log(x[1]^2+2*x[2]^2)^c; 
                      4*(c+1)*x[1]*x[2]/(2*x[1]^2+x[2]^2)*log(2*x[1]^2+x[2]^2)^c log(2*x[1]^2+x[2]^2)^(c+1)+2*(1+c)*x[2]^2/(2*x[1]^2+x[2]^2)*log(2*x[1]^2+x[2]^2)^c]
        h_uni = N -> h_uni_factor/(N*N^(1/c))
        C = BigFloat("$c", precision=256) # Setting higer precision to let r have higher precision
        r = N -> exp((N/C)^(1/c))
        Ns = [2.0^i for i = N_start:N_stop]
        pseudo_solution = adaptive_method_nD(f, f_der, x_0, 2.0^(N_stop+pseudo_steps), r, c+1)[1]
        methods = Dict(["Adaptive" => N -> adaptive_method_nD(f, f_der, x_0, N, r, c+1),
                        "Uniform" => N -> uniform_method_nD(f, x_0, N, r, h_uni, true),
                        "Hirota & Ozawa" => N -> N
                        ])
        errors = Dict([(name, []) for name in keys(methods)])
        costs = Dict([(name, []) for name in keys(methods)])
        for N in Ns
            println(log2(N))
            for (name, method) in methods
                if name != "Hirota & Ozawa"
                    println(name)
                    tau, cost = method(N)
                    push!(errors[name], abs(tau - pseudo_solution))
                    push!(costs[name], cost)
                end
            end
        end
        if c == 1/2
            gamma_end = 1001
        else
            gamma_end = 1001;
        end
        gamma_start = 1; gamma_jump = 100
        for gamma_exp in gamma_start:gamma_jump:gamma_end
            println(gamma_exp)
            tau, cost = hirota_ozawa(x -> f(x), 3, x_0,
                                     BigFloat(8.0, precision=256),
                                     BigFloat(10.0, precision=256)^(4*gamma_exp))
            push!(errors["Hirota & Ozawa"], abs(tau - pseudo_solution))
            push!(costs["Hirota & Ozawa"], cost)
        end
        @save "./data/$example.jld2" costs errors Ns
    else
        @load "./data/$example.jld2" costs errors Ns
    end

    fig = plot_data_xlogx(costs, errors, Ns, c, true)
    save("./figures/$example.pdf", fig)
end

x_sqrd(false)
exp_x_2(false)
xlogx_c(1.0, 6, 16, false)
xlogx_c(1/2, 4, 10, false) 
poly_sin(false)
simple_multidim(false)
coupled_problem(4, false)
log_multidim(1.0, 7, 13, 4, 1/1.75, false)
log_multidim(1/2, 5, 10, 3, 4.0, false)
