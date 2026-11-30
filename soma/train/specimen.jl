# Train the specimen from scratch and write it out as a gene.
#
#     julia --startup-file=no train/specimen.jl      →  build/specimen.{gene,abc,cases,logits}
#
# The specimen is PicoGPT's smallest model, 1,007 parameters trained on one line of text by
# the book's recipe: AdamW on the full batch, warmup then cosine, clipping. A second model,
# with random parameters and a different shape, is written only to test the forward pass
# where the specimen cannot: several blocks, four heads, shorter contexts.

include("gene.jl")

const corpus = "to be or not to be"
const hyper = (η = 2e-2, ηmin = 2e-3, warmup = 20, steps = 200,
               β1 = 0.9, β2 = 0.95, ε = 1e-8, λ = 0.01, clip = 1.0)

abc = alphabet(corpus)
data = encode(corpus, abc)
c = Config(V = length(abc), D = 8, H = 2, L = 1, T = 8, F = 32)
x, y = windows(data, c.T)                       # every window of length T

θ = init(c; rng = Xoshiro(1))
opt = AdamW(θ; hyper.β1, hyper.β2, hyper.ε, λ = decay(c, hyper.λ))
first_loss = first(loss(θ, x, y, c))
for t in 1:hyper.steps
    step!(θ, opt, x, y, c; η = warmup_cosine(t; hyper.η, hyper.warmup, hyper.steps, hyper.ηmin),
          hyper.clip)
end
floor = (2log(2) + 3log(3)) / 80
@printf("specimen: %d parameters; loss %.4f → %.4f (floor %.4f)\n",
        nparams(c), first_loss, first(loss(θ, x, y, c)), floor)
println("greedy from \"t\": ", repr(decode(generate(θ, c, encode("t", abc), 17; τ = 0), abc)))

write_gene(joinpath(BUILD, "specimen.gene"), θ, c)
write(joinpath(BUILD, "specimen.abc"), String(abc))
write_cases(joinpath(BUILD, "specimen"), θ, c, x)

# A random model of another shape. Every parameter is drawn at random, the gains and
# biases too, so that an error anywhere in the forward pass changes the logits.
rng = Xoshiro(2)
c′ = Config(V = 65, D = 32, H = 4, L = 3, T = 24, F = 96)
θ′ = init(c′; rng) .+ 0.3 .* randn(rng, nparams(c′))
write_gene(joinpath(BUILD, "random.gene"), θ′, c′)
write_cases(joinpath(BUILD, "random"), θ′, c′, rand(rng, 1:c′.V, 17, 6))
@printf("random:   %d parameters, shape %s\n", nparams(c′), c′)
