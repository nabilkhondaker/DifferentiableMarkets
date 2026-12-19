module Constraints

export ParameterBounds, softplus, invsoftplus, logistic, invlogistic
export transform_to_constrained, transform_to_unconstrained, project_box!

struct ParameterBounds
    lower::Vector{Float64}
    upper::Vector{Float64}
end

function ParameterBounds(lower::AbstractVector, upper::AbstractVector)
    @assert length(lower) == length(upper)
    return ParameterBounds(collect(Float64, lower), collect(Float64, upper))
end

softplus(x) = log1p(exp(x))
invsoftplus(y) = log(expm1(max(y, 1e-15)))
logistic(x) = 1 / (1 + exp(-x))
invlogistic(y) = log(clamp(y, 1e-15, 1-1e-15) / (1 - clamp(y, 1e-15, 1-1e-15)))

function transform_to_constrained(u::AbstractVector, kinds::Vector{Symbol};
                                  lowers=nothing, uppers=nothing)
    θ = similar(u, Float64)
    for i in eachindex(u)
        if kinds[i] === :positive
            θ[i] = softplus(u[i])
        elseif kinds[i] === :unit
            θ[i] = logistic(u[i])
        elseif kinds[i] === :bounded
            lo = lowers[i]; hi = uppers[i]
            θ[i] = lo + (hi - lo) * logistic(u[i])
        else
            θ[i] = u[i]
        end
    end
    return θ
end

function transform_to_unconstrained(θ::AbstractVector, kinds::Vector{Symbol};
                                    lowers=nothing, uppers=nothing)
    u = similar(θ, Float64)
    for i in eachindex(θ)
        if kinds[i] === :positive
            u[i] = invsoftplus(θ[i])
        elseif kinds[i] === :unit
            u[i] = invlogistic(θ[i])
        elseif kinds[i] === :bounded
            lo = lowers[i]; hi = uppers[i]
            u[i] = invlogistic((θ[i] - lo) / (hi - lo))
        else
            u[i] = θ[i]
        end
    end
    return u
end

function project_box!(θ::AbstractVector, bounds::ParameterBounds)
    @inbounds for i in eachindex(θ)
        θ[i] = clamp(θ[i], bounds.lower[i], bounds.upper[i])
    end
    return θ
end

end
