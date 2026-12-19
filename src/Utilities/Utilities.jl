module Utilities

using Random
using StableRNGs
using Dates
using TOML

export set_seed!, ensure_dir, timestamp_string, load_config, save_config

function set_seed!(seed::Integer)
    Random.seed!(seed)
    return StableRNG(seed)
end

timestamp_string() = Dates.format(now(), "yyyymmdd_HHMMSS")

function ensure_dir(path)
    isdir(path) || mkpath(path)
    return path
end

load_config(path::AbstractString) = TOML.parsefile(path)

function save_config(path::AbstractString, data::AbstractDict)
    open(path, "w") do io
        TOML.print(io, data)
    end
end

end
