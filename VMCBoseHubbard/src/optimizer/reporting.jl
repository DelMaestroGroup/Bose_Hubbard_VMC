# reporting.jl
#
# Moved from Pigsfli.jl (src/io/console.jl), where both of its optimizers reported
# through it; written by the Pigsfli authors under the MIT licence.
#
# ── Progress reporting as a callback ─────────────────────────────────────────
#
# Every optimizer in this package reports its progress through one optional
# `callback`, called with a NamedTuple whose `kind` says what happened:
#
#   (kind = :start,     name)                                 an optimization begins
#   (kind = :iteration, iter, energy, sem, fs_step, acceptance, label)
#                                                             an accepted SR step
#   (kind = :rejection, iter, energy, energy_new, eta, usable, label)
#                                                             a step that was undone
#   (kind = :note,      message)                              a restart, a ladder
#   (kind = :summary,   name, converged, energy, iterations, rejects, acceptance,
#                       reason, param_name, params)           the verdict
#
# `callback = nothing` is silent. `VMCConsoleReporter()` prints the events as a
# table, one line per iteration; a caller that wants another format, a log file or
# a live plot passes its own function. Nothing an optimizer decides, and no random
# number it draws, depends on the callback.
#
# The console format: a header naming the optimizer, ONE line per iteration,
# `  Iter <n> | E = … ± … | FS step = … | acc = …`, with fixed column widths so a
# long run scrolls as a readable table (a cold 6×6 Gutzwiller starts near +145, a
# converged 3×3 Jastrow sits near −1.8), and a `✓ … completed:` / `✗ … did not
# converge` block with the findings indented under it. Every line is flushed: a
# cluster job block-buffers stdout to a file, so an hour-long optimization would
# otherwise show nothing until it exited.

const _VMC_W_ITER = 3
const _VMC_W_E = 13
const _VMC_W_SEM = 8
const _VMC_W_FS = 9
const _VMC_W_ACC = 6

_vmc_num(x, w; digits=6) = lpad(isfinite(x) ? string(round(x; digits=digits)) : "n/a", w)
_vmc_sig(x, w; sigdigits=3) = lpad(isfinite(x) ? string(round(x; sigdigits=sigdigits)) : "n/a", w)

"""
    vmc_phase_header(kind; io = stdout)

Announce an optimization phase (`"Jastrow VMC:"`); the iteration lines below it are
indented under it.
"""
function vmc_phase_header(kind::AbstractString; io::IO=stdout)
    println(io, "$(kind) VMC:")
    flush(io)
    return nothing
end

"""
    vmc_iteration(iter, E, sem, fs_step; acceptance = nothing, label = "", io = stdout)

One accepted SR iteration. `acceptance = nothing` leaves the acceptance column out.
"""
function vmc_iteration(
    iter::Int,
    E::Float64,
    sem::Float64,
    fs_step::Float64;
    acceptance::Union{Float64,Nothing}=nothing,
    label::AbstractString="",
    io::IO=stdout
)
    acc = acceptance === nothing ? "" : " | acc = $(_vmc_num(acceptance, _VMC_W_ACC; digits=4))"
    println(
        io,
        "  $(label)Iter $(lpad(iter, _VMC_W_ITER)) | " *
        "E = $(_vmc_num(E, _VMC_W_E)) ± $(_vmc_sig(sem, _VMC_W_SEM)) | " *
        "FS step = $(_vmc_sig(fs_step, _VMC_W_FS; sigdigits=4))" *
        acc
    )
    flush(io)
    return nothing
end

"""
    vmc_rejection(iter, E, E_new, eta; usable = true, label = "", io = stdout)

A trust-region step that was rejected and cost a cut in η, on one line in the same
column family as [`vmc_iteration`](@ref).
"""
function vmc_rejection(
    iter::Int,
    E::Float64,
    E_new::Float64,
    eta::Float64;
    usable::Bool=true,
    label::AbstractString="",
    io::IO=stdout
)
    what =
        usable ? "E $(round(E, digits=5)) → $(round(E_new, digits=5))" :
        "sampler returned nothing usable"
    println(
        io,
        "  $(label)Iter $(lpad(iter, _VMC_W_ITER)) | Step rejected ($(what)), " *
        "η → $(round(eta, sigdigits=3))"
    )
    flush(io)
    return nothing
end

"""
    vmc_note(msg; io = stdout)

A one-off remark between iterations (a restart, a continuation ladder).
"""
function vmc_note(msg::AbstractString; io::IO=stdout)
    println(io, "    $(msg)")
    flush(io)
    return nothing
end

"""
    vmc_params_str(name, v; digits = 6) -> String

The fitted parameter(s) for the summary block: a scalar as-is, a vector in full with
its length, so it can be pasted back as an input.
"""
function vmc_params_str(name::AbstractString, v::AbstractVector{<:Real}; digits::Int=6)
    r = round.(v; digits=digits)
    return "$(name) = [$(join(string.(r), ", "))]  ($(length(r)) shells)"
end
vmc_params_str(name::AbstractString, x::Real; digits::Int=6) =
    "$(name) = $(round(x; digits=digits))"

"""
    vmc_summary(kind, converged, E, iters; rejects = 0, acceptance = nothing, reason = "", params = nothing, io = stdout)

The closing block: a ✓/✗ verdict line, the findings indented under it, a blank line.
"""
function vmc_summary(
    kind::AbstractString,
    converged::Bool,
    E::Float64,
    iters::Int;
    rejects::Int=0,
    acceptance::Union{Float64,Nothing}=nothing,
    reason::AbstractString="",
    params::Union{Nothing,AbstractString}=nothing,
    io::IO=stdout
)
    if converged
        println(io, "\n  ✓ $(kind) VMC completed:")
    else
        println(
            io,
            "\n  ✗ $(kind) VMC did not converge" * (isempty(reason) ? "" : " ($(reason))") * ":"
        )
    end
    println(io, "    E = $(isfinite(E) ? round(E, digits=6) : E)")
    println(io, "    iterations = $(iters)" * (rejects > 0 ? " ($(rejects) rejected)" : ""))
    acceptance !== nothing && println(io, "    acceptance = $(round(acceptance, digits=4))")
    params === nothing || println(io, "    $(params)")
    println(io)
    flush(io)
    return nothing
end

"""
    VMCConsoleReporter(; io = stdout)

A progress callback that prints the optimizer's events as a table (see the format at
the top of `optimizer/reporting.jl`). Pass it as `callback` to [`optimize_SR`](@ref),
[`optimize_trust_region`](@ref) or [`run_trust_region`](@ref).
"""
Base.@kwdef struct VMCConsoleReporter{I<:IO}
    io::I = stdout
end

function (r::VMCConsoleReporter)(ev::NamedTuple)
    k = ev.kind
    if k === :start
        vmc_phase_header(ev.name; io=r.io)
    elseif k === :iteration
        vmc_iteration(
            ev.iter,
            ev.energy,
            ev.sem,
            ev.fs_step;
            acceptance=ev.acceptance,
            label=ev.label,
            io=r.io
        )
    elseif k === :rejection
        vmc_rejection(
            ev.iter,
            ev.energy,
            ev.energy_new,
            ev.eta;
            usable=ev.usable,
            label=ev.label,
            io=r.io
        )
    elseif k === :note
        vmc_note(ev.message; io=r.io)
    elseif k === :summary
        vmc_summary(
            ev.name,
            ev.converged,
            ev.energy,
            ev.iterations;
            rejects=ev.rejects,
            acceptance=ev.acceptance,
            reason=ev.reason,
            params=ev.params === nothing ? nothing : vmc_params_str(ev.param_name, ev.params),
            io=r.io
        )
    end
    return nothing
end

# Deliver an event to an optional callback.
@inline _report(::Nothing, ev) = nothing
@inline _report(cb, ev) = (cb(ev); nothing)
