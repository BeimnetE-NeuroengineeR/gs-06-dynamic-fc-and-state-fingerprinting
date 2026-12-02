using LinearAlgebra, Statistics, Random, Printf

function zscore_vec(x::Vector{Float64})
    mu = mean(x)
    sd = std(x; corrected=false)
    sd < 1e-12 ? zeros(length(x)) : (x .- mu) ./ sd
end

function shift_vec(x::Vector{Float64}, lag_steps::Float64)
    T = length(x)
    out = zeros(T)
    for t in 1:T
        src = Float64(t) - lag_steps
        i0 = floor(Int, src)
        frac = src - i0
        c0 = clamp(i0, 1, T)
        c1 = clamp(i0 + 1, 1, T)
        out[t] = (1.0 - frac) * x[c0] + frac * x[c1]
    end
    return out
end

function moving_avg(x::Vector{Float64}, half_win::Int)
    T = length(x)
    out = zeros(T)
    for t in 1:T
        lo = clamp(t - half_win, 1, T)
        hi = clamp(t + half_win, 1, T)
        out[t] = mean(x[lo:hi])
    end
    return out
end

function regress_out(y::Vector{Float64}, X::Matrix{Float64})
    p = size(X, 2)
    p == 0 && return copy(y)
    XtX = X' * X + 1e-8 * I(p)
    beta = XtX \ (X' * y)
    return y .- X * beta
end

function safe_r2(a::Vector{Float64}, b::Vector{Float64})
    if std(a; corrected=false) < 1e-12 || std(b; corrected=false) < 1e-12
        return 0.0
    end
    r = cor(a, b)
    return isnan(r) ? 0.0 : clamp(r^2, 0.0, 1.0)
end

function upper_tri_vec(M::Matrix{Float64})
    N = size(M, 1)
    vals = Float64[]
    for i in 1:(N-1), j in (i+1):N
        push!(vals, M[i, j])
    end
    return zscore_vec(vals)
end

function simulate_run(rng::AbstractRNG, trait_load::Matrix{Float64}, arousal_amp::Float64, seed_shift::Int)
    T = 240
    N = size(trait_load, 1)
    tr = 2.0
    t = collect(0:(T-1)) .* tr
    f_ar = 0.017 + 0.0005 * mod1(seed_shift, 5)
    arousal = zscore_vec(sin.(2pi * f_ar .* t .+ 0.25 * seed_shift) .+ 0.30 .* cos.(2pi * 0.024 .* t .- 0.3))
    vasc_base = zscore_vec(sin.(2pi * 0.075 .* t .+ 0.7) .+ 0.25 .* cos.(2pi * 0.098 .* t .+ 0.1))
    lags_sec = collect(range(-1.8, 1.8; length=N))

    latents = randn(rng, T, 5)
    for k in 1:5
        latents[:, k] = zscore_vec(moving_avg(latents[:, k], 2))
    end

    bold = zeros(T, N)
    vasc_parcels = zeros(T, N)
    for n in 1:N
        vp = shift_vec(vasc_base, lags_sec[n] / tr)
        vasc_parcels[:, n] = vp
        trait_ts = latents * trait_load[n, :]
        ar_w = arousal_amp * (0.65 + 0.35 * sin(pi * n / N))
        bold[:, n] = trait_ts .+ ar_w .* arousal .+ 0.85 .* vp .+ 0.35 .* randn(rng, T)
    end
    return bold, arousal, vasc_parcels
end

function clean_run(bold::Matrix{Float64}, method::String)
    T, N = size(bold)
    gs = vec(mean(bold; dims=2))
    if method == "No_GSR"
        return copy(bold)
    elseif method == "Mean_GSR"
        out = zeros(T, N)
        for n in 1:N
            out[:, n] = regress_out(bold[:, n], reshape(gs, T, 1))
        end
        return out
    end
    hf_gs = zscore_vec(vcat([0.0], [gs[k] - 0.85 * gs[k-1] for k in 2:T]))
    est_lags = zeros(N)
    for n in 1:N
        p_ts = bold[:, n]
        hf_p = zscore_vec(vcat([0.0], [p_ts[k] - 0.85 * p_ts[k-1] for k in 2:T]))
        best_r = -2.0
        best_l = 0.0
        for s in -10:10
            cand = s * 0.25
            r = cor(hf_p, shift_vec(hf_gs, cand))
            if !isnan(r) && r > best_r
                best_r = r
                best_l = cand
            end
        end
        est_lags[n] = best_l
    end
    if method == "Lag_Adjusted_GSR"
        out = zeros(T, N)
        for n in 1:N
            out[:, n] = regress_out(bold[:, n], reshape(shift_vec(gs, est_lags[n]), T, 1))
        end
        return out
    else
        slow_mat = hcat([moving_avg(bold[:, n], 7) for n in 1:N]...)
        F = svd(slow_mat)
        basis = hcat(zscore_vec(moving_avg(gs, 7)), zscore_vec(F.U[:, 1]), zscore_vec(F.U[:, 2]))
        vasc_gs = regress_out(gs, basis)
        out = zeros(T, N)
        for n in 1:N
            out[:, n] = regress_out(bold[:, n], reshape(shift_vec(vasc_gs, est_lags[n]), T, 1))
        end
        return out
    end
end

function main()
    length(ARGS) < 1 && error("Usage: julia dynamic_fc_fingerprinting.jl <out_csv>")
    out_csv = ARGS[1]
    rng = MersenneTwister(2026)
    S = 8
    N = 40
    methods = ["No_GSR", "Mean_GSR", "Lag_Adjusted_GSR", "Arousal_Preserving_Reg"]
    traits = [randn(rng, N, 5) for _ in 1:S]

    open(out_csv, "w") do io
        println(io, "method,fc_fingerprint_acc,fc_stability_r,arousal_state_r2,vasc_leakage_r2")
        for m in methods
            fc1_vecs = Vector{Vector{Float64}}(undef, S)
            fc2_vecs = Vector{Vector{Float64}}(undef, S)
            stab_vals = Float64[]
            ar_vals = Float64[]
            va_vals = Float64[]
            for s in 1:S
                b1, a1, v1 = simulate_run(rng, traits[s], 0.70, s)
                b2, a2, v2 = simulate_run(rng, traits[s], 0.95, s + 10)
                c1 = clean_run(b1, m)
                c2 = clean_run(b2, m)
                f1 = upper_tri_vec(cor(c1))
                f2 = upper_tri_vec(cor(c2))
                fc1_vecs[s] = f1
                fc2_vecs[s] = f2
                push!(stab_vals, cor(f1, f2))
                for n in 1:N
                    push!(ar_vals, 0.5 * (safe_r2(c1[:, n], a1) + safe_r2(c2[:, n], a2)))
                    push!(va_vals, 0.5 * (safe_r2(c1[:, n], v1[:, n]) + safe_r2(c2[:, n], v2[:, n])))
                end
            end
            correct = 0
            for i in 1:S
                best_j = 1
                best_c = -2.0
                for j in 1:S
                    sc = cor(fc1_vecs[i], fc2_vecs[j])
                    if !isnan(sc) && sc > best_c
                        best_c = sc
                        best_j = j
                    end
                end
                best_j == i && (correct += 1)
            end
            @printf(io, "%s,%.4f,%.6f,%.6f,%.6f\n", m, correct / S, mean(stab_vals), mean(ar_vals), mean(va_vals))
        end
    end
end

main()
