# Bayesian local-level (Gaussian random walk) model of daily Dutch solar output, with RxInfer.
#   hidden level:  x_t ~ Normal(x_{t-1}, q_drift)      (q_drift = how fast the true level drifts)
#   observation:   y_t ~ Normal(x_t, r_noise)          (r_noise = day-to-day noise around the level, e.g. weather)
using RxInfer, CSV, DataFrames, Dates, Statistics, Plots

data  = CSV.read("data/nl_solar_daily_2024.csv", DataFrame)
y     = data.solar_gwh
train = data.date .< Date(2024, 4, 1)          # Jan–Mar: only used to choose q_drift and r_noise
test  = .!train                                # Apr–Dec: only used to score forecasts

# ---- 1. Full-sequence model, used to pick q_drift and r_noise by model evidence on the training months ----
@model function local_level(y, q_drift, r_noise)
    x_prev ~ Normal(mean = y[1], variance = 100.0)         # vague prior on the starting level
    for t in eachindex(y)
        x[t] ~ Normal(mean = x_prev, variance = q_drift)
        y[t] ~ Normal(mean = x[t], variance = r_noise)
        x_prev = x[t]
    end
end

# Bethe free energy = -log p(y | q_drift, r_noise) here (exact for this linear-Gaussian model). Lower is better.
free_energy(q_drift, r_noise) = last(infer(model = local_level(q_drift = q_drift, r_noise = r_noise), data = (y = y[train],),
                               free_energy = true).free_energy)
grid = [(q_drift, r_noise) for q_drift in 10.0 .^ (-1:0.25:3), r_noise in 10.0 .^ (0:0.25:3)]
q_drift, r_noise = grid[argmin(map(p -> free_energy(p...), grid))]
println("chosen q_drift = $(round(q_drift, digits=2)), r_noise = $(round(r_noise, digits=2))  (GWh^2)")

# ---- 2. One-step model for online filtering: yesterday's posterior becomes today's prior ----
@model function local_level_step(y, m_prev, v_prev, q_drift, r_noise)
    x_prev ~ Normal(mean = m_prev, variance = v_prev)
    x ~ Normal(mean = x_prev, variance = q_drift)
    y ~ Normal(mean = x, variance = r_noise)
end
autoupdates = @autoupdates begin
    m_prev, v_prev = mean_var(q(x))
end
init = @initialization begin
    q(x) = NormalMeanVariance(y[1], 100.0)
end
res = infer(model = local_level_step(q_drift = q_drift, r_noise = r_noise), data = (y = y,), autoupdates = autoupdates,
            initialization = init, keephistory = length(y), historyvars = (x = KeepLast(),))
post   = res.history[:x]                          # filtered p(x_t | y_1..y_t)
m_filt = mean.(post); v_filt = var.(post)

# ---- 3. One-step-ahead forecasts for day t+1, made at the end of day t ----
# Random walk => predicted level = today's filtered mean; uncertainty adds drift q_drift and noise r_noise.
fc_mean  = [NaN; m_filt[1:end-1]]
fc_sd    = [NaN; sqrt.(v_filt[1:end-1] .+ q_drift .+ r_noise)]
persist  = [NaN; y[1:end-1]]                      # baseline: tomorrow = today

mae(f) = mean(abs.(y[test] .- f[test]))
mae_model, mae_pers = mae(fc_mean), mae(persist)
coverage = mean(abs.(y[test] .- fc_mean[test]) .<= 1.96 .* fc_sd[test])
println("Test period Apr–Dec 2024 ($(sum(test)) days), mean absolute error of one-day-ahead forecast:")
println("  RxInfer local-level model: $(round(mae_model, digits=2)) GWh/day")
println("  Persistence baseline:      $(round(mae_pers, digits=2)) GWh/day")
println("  95% forecast band covered $(round(100coverage, digits=1))% of test days")
CSV.write("results.csv", DataFrame(metric = ["q_drift", "r_noise", "mae_model", "mae_persistence", "coverage95"],
                                   value = [q_drift, r_noise, mae_model, mae_pers, coverage]))

# ---- 4. Plots ----
mkpath("figures")
p1 = scatter(data.date, y, ms = 2, msw = 0, color = :gray, label = "measured (GWh/day)")
plot!(p1, data.date, m_filt, ribbon = 1.96 .* sqrt.(v_filt), color = :orange, fillalpha = 0.3,
      label = "filtered level ± 95%", ylabel = "solar energy (GWh/day)",
      title = "Netherlands daily solar output 2024: RxInfer filter", legend = :topleft)
vline!(p1, [Date(2024, 4, 1)], color = :black, ls = :dash, label = "train | test")
savefig(p1, "figures/filtered_level.png")

p2 = plot(data.date[test], abs.(y[test] .- persist[test]), color = :gray, label = "persistence (MAE $(round(mae_pers, digits=1)))")
plot!(p2, data.date[test], abs.(y[test] .- fc_mean[test]), color = :orange,
      label = "RxInfer local level (MAE $(round(mae_model, digits=1)))",
      ylabel = "absolute error (GWh/day)", title = "One-day-ahead forecast errors, Apr–Dec 2024")
savefig(p2, "figures/forecast_errors.png")
