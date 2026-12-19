module Diagnostics

using LinearAlgebra
using Statistics

export gradient_error_metrics, GradientDiagnostics
export relative_error, cosine_similarity, sign_agreement

function relative_error(g::AbstractVector, g_ref::AbstractVector; ε=1e-12)
    return norm(g - g_ref) / (norm(g_ref) + ε)
end

function cosine_similarity(g::AbstractVector, g_ref::AbstractVector; ε=1e-12)
    return dot(g, g_ref) / (norm(g) * norm(g_ref) + ε)
end

function sign_agreement(g::AbstractVector, g_ref::AbstractVector)
    return mean(sign.(g) .== sign.(g_ref))
end

struct GradientDiagnostics
    abs_error::Float64
    rel_error::Float64
    cosine::Float64
    sign_agree::Float64
    component_errors::Vector{Float64}
    g_norm::Float64
    g_ref_norm::Float64
end

function gradient_error_metrics(g::AbstractVector, g_ref::AbstractVector)
    abs_e = norm(g - g_ref)
    rel_e = relative_error(g, g_ref)
    cos_s = cosine_similarity(g, g_ref)
    sgn   = sign_agreement(g, g_ref)
    return GradientDiagnostics(abs_e, rel_e, cos_s, sgn, abs.(g .- g_ref), norm(g), norm(g_ref))
end

end
