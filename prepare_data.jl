# Turn the Energy-Charts JSON (15-minute Dutch generation, MW) into a daily solar CSV (GWh/day).
# Source: https://api.energy-charts.info/public_power?country=nl&start=2024-01-01&end=2025-01-01
# Data: Fraunhofer ISE Energy-Charts (based on ENTSO-E), licence CC BY 4.0.
using JSON3, DataFrames, CSV, Dates

raw = JSON3.read(read("raw/nl_public_power_2024.json", String))
times = unix2datetime.(raw.unix_seconds)                      # UTC timestamps
solar = only(t for t in raw.production_types if t.name == "Solar").data

df = DataFrame(time = times, mw = [isnothing(v) ? missing : Float64(v) for v in solar])
df.date = Date.(df.time)          # UTC day; the boundary falls at night, when solar output is ~0
println("missing 15-min values: ", count(ismissing, df.mw), " of ", nrow(df))

# Energy per 15 minutes = MW * 0.25 h. Sum per day and convert MWh -> GWh.
daily = combine(groupby(df, :date),
    :mw => (x -> sum(skipmissing(x)) * 0.25 / 1000) => :solar_gwh,
    :mw => (x -> count(!ismissing, x)) => :n_obs)
daily = filter(r -> r.n_obs >= 90 && year(r.date) == 2024, daily)   # keep (nearly) complete days
mkpath("data")
CSV.write("data/nl_solar_daily_2024.csv", select(daily, :date, :solar_gwh))
println("wrote ", nrow(daily), " days; total ", round(sum(daily.solar_gwh) / 1000, digits = 1), " TWh")
