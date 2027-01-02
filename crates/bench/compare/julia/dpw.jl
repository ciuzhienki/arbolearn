# Compare the installed MCTS.jl solver with the Rust example under the same random draws.

using MCTS, POMDPs, Random, Statistics

# Port of src/rng.rs. Action proposals and the choice of a cached transition use one stream. Samples of the dynamics use a separate stream.
const Words = NTuple{4, UInt64}

function scramble(x::UInt64)
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

seeded(seed::UInt64) = ntuple(i -> scramble(seed + UInt64(i) * 0x9e3779b97f4a7c15), 4)
output(s::Words) = bitrotate(s[1] + s[4], 23) + s[1]

function advance(s::Words)
    a, b, c, d = s
    c = c ⊻ a
    d = d ⊻ b
    return (a ⊻ d, b ⊻ c, c ⊻ (b << 17), bitrotate(d, 45))
end

mutable struct Streams <: AbstractRNG
    choices::Words
    dynamics::Words
end

function restart!(rng, id)
    original = seeded(UInt64(20261221 + id))
    rng.choices = advance(original)
    rng.dynamics = seeded(output(original))
end

function draw!(rng)
    bits = output(rng.choices)
    rng.choices = advance(rng.choices)
    return bits
end

function uniform(seed)
    mid = (Float64(output(seeded(seed)) >> 11) + 0.5) * 0x1p-53
    return 2.0 * min(mid, prevfloat(1.0)) - 1.0
end

function Random.rand(rng::Streams, entries::Vector{Tuple{Int, Float64}})
    n = UInt64(length(entries))
    n == 1 && return only(entries)
    while true
        product = widemul(draw!(rng), n)
        if (product % UInt64) >= mod(-n, n)
            return entries[1 + Int(product >> 64)]
        end
    end
end

struct Control <: MDP{Float64, Float64}
    noise::Bool
end

POMDPs.discount(::Control) = 0.95
POMDPs.isterminal(::Control, x) = false

function POMDPs.gen(m::Control, x, a, rng::Streams)
    seed = output(rng.dynamics)
    rng.dynamics = advance(rng.dynamics)
    shock = m.noise ? 0.125 * uniform(seed) : 0.0
    return (sp=0.5*x+a+shock, r=-(x*x+0.125*(a*a)))
end

function build(visits, noise)
    rng = Streams(seeded(UInt64(0)), seeded(UInt64(1)))
    solver = DPWSolver(
        n_iterations=visits, depth=6, exploration_constant=0.5,
        k_action=1.0, alpha_action=0.5, k_state=1.0, alpha_state=0.5,
        check_repeat_action=false, check_repeat_state=false,
        enable_state_pw=noise, keep_tree=false, estimate_value=0.0,
        next_action=(_, _, _) -> uniform(draw!(rng)), rng=rng,
    )
    return solve(solver, Control(noise))
end

start(id, cases) = 2.0 * ((id + 0.5)/cases) - 1.0

function validate(planner, binary, cases, visits, noise)
    lines = readlines(`$binary rows $cases $visits $noise`)
    @assert length(lines) == cases + 1
    max_error = 0.0
    for id in 0:cases-1
        restart!(planner.rng, id)
        a, info = MCTS.action_info(planner, start(id, cases); tree_in_info=true)
        tree = info[:tree]
        root = tree.children[1]
        record = split(lines[id+1])
        @assert record[1] == "root" && parse(Int, record[2]) == id
        @assert info[:tree_queries] == visits
        @assert length(tree.s_labels)-1 == parse(Int,record[3]) (id,visits,noise)
        @assert a == parse(Float64,record[4]) (id,visits,noise)
        @assert length(record) == 4 + 3*length(root)
        for (slot, node) in enumerate(root)
            offset = 4 + 3*(slot-1)
            @assert tree.a_labels[node] == parse(Float64,record[offset+1]) (id,slot)
            @assert tree.n[node] == parse(Int,record[offset+2]) (id,slot)
            err = abs(tree.q[node] - parse(Float64,record[offset+3]))
            @assert err <= 2e-12 (id,slot,err)
            max_error = max(err,max_error)
        end
    end
    println(last(lines), " max_error=",max_error)
end

function elapsed(planner, cases)
    sum = 0.0
    t = time_ns()
    for id in 0:cases-1
        restart!(planner.rng,id)
        sum += action(planner,start(id,cases))
    end
    return time_ns()-t, sum
end

function rust(binary,cases,visits,noise)
    ns, check = split(read(`$binary time $cases $visits $noise`,String))
    return parse(UInt64,ns),parse(Float64,check)
end

function trial(binary,cases,visits,noise,repeats)
    planner = build(visits,noise)
    validate(planner,binary,cases,visits,noise)
    elapsed(planner,cases)
    a, b = Float64[], Float64[]
    for rep in 1:repeats
        if isodd(rep)
            x, r = elapsed(planner,cases)
            y, s = rust(binary,cases,visits,noise)
        else
            y, s = rust(binary,cases,visits,noise)
            x, r = elapsed(planner,cases)
        end
        @assert r == s
        push!(a, x/1000/cases)
        push!(b, y/1000/cases)
    end
    println("us/root julia=",median(a)," rust=",median(b)," paired_ratio=",median(a ./ b),
            " rust_faster=",count(a .> b),"/",repeats)
    flush(stdout)
end

function main(args)
    binary = args[1]
    cases = length(args) > 1 ? parse(Int,args[2]) : 256
    repeats = length(args) > 2 ? parse(Int,args[3]) : 9
    @assert cases > 0 && repeats > 0
    println("Julia ", VERSION, " MCTS ", pkgversion(MCTS), " POMDPs ",pkgversion(POMDPs),
            " threads=", Threads.nthreads())
    for noise in (false,true), visits in (16,64,256,1024)
        trial(binary,cases,visits,noise,repeats)
    end
end
main(ARGS)
