module TrueSkillThroughTime
"""
# TrueskillThroughTime.jl
# ~~~~~~~~~~~~~~~~~~~~~~~~~~


A Julia implementation of the TrueSkill Through Time algorithm for
estimating time-varying skill levels of players/agents in competitive games.

TrueSkill Through Time extends the Bayesian skill rating framework to handle:
- Temporal dynamics: skills that evolve over time
- Multiple observation models: rankings (Ordinal), scores (Continuous), and counts (Discrete)
- Team compositions: individual players or multi-player teams
- Online and batch learning: process games sequentially or all at once
- Draw probabilities: account for tied outcomes
- Weighted contributions: players with different impact levels

## Main Types

- `Gaussian`: Gaussian distribution with algebraic operations
- `Player`: Player/agent with skill distribution and parameters (beta, gamma)
- `Game`: Single game/match with teams, results, and outcome likelihood
- `History`: Sequence of games with temporal skill inference
- `GameType`: Observation model enum (Ordinal, Continuous, Discrete)

## Key Functions

- `convergence(history)`: Run iterative message passing until convergence
- `learning_curves(history)`: Extract skill trajectories over time
- `posteriors(game)`: Compute posterior skill distributions after a game
- `add_history!(history, composition, ...)`: Add new games to existing history

## Example Usage

```julia
using TrueSkillThroughTime

# Create a history of games
composition = [[["Alice"], ["Bob"]], [["Bob"], ["Charlie"]], [["Alice"], ["Charlie"]]]
results = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]  # 1.0 = win, 0.0 = loss

h = History(composition=composition, results=results)
convergence(h)

# Get skill trajectories
lc = learning_curves(h)
println("Alice's final skill: ", lc["Alice"][end][2])
```

## References

Landfried, G., Mocskos, E. (2025).
"TrueSkill Through Time: Reliable Initial Skill Estimates and Historical Comparability with Julia, Python, and R."
*Journal of Statistical Software*, 112(6), 1-41.

## License

Copyright (c) 2019-2026 Gustavo Landfried.
Licensed under the BSD 3 License.
"""

export BETA, MU, SIGMA, GAMMA, P_DRAW
export Gaussian, +, -, /, *, isapprox
export Player, performance
export Game, posteriors
export GameType, Ordinal, Continuous, Discrete
export History, convergence, learning_curves, log_evidence, add_history!

using SpecialFunctions
using Distributions

# Simple DefaultDict implementation
struct DefaultDict{K,V} <: AbstractDict{K,V}
    dict::Dict{K,V}
    default::V
end

DefaultDict{K,V}(default::V) where {K,V} = DefaultDict(Dict{K,V}(), default)

Base.getindex(d::DefaultDict{K,V}, key::K) where {K,V} = get(d.dict, key, d.default)
Base.setindex!(d::DefaultDict{K,V}, value::V, key::K) where {K,V} = setindex!(d.dict, value, key)
Base.get(d::DefaultDict{K,V}, key::K, default) where {K,V} = get(d.dict, key, default)
Base.haskey(d::DefaultDict, key) = haskey(d.dict, key)
Base.keys(d::DefaultDict) = keys(d.dict)
Base.values(d::DefaultDict) = values(d.dict)
Base.iterate(d::DefaultDict) = iterate(d.dict)
Base.iterate(d::DefaultDict, state) = iterate(d.dict, state)
Base.length(d::DefaultDict) = length(d.dict)

# Default prior parameters
const MU = 0.0      # Default prior mean (skill center)
const SIGMA = 6.0   # Default prior standard deviation (skill uncertainty)
const PI = SIGMA^-2 # Precision (inverse variance)
const TAU = PI * MU # Precision-adjusted mean

# Default performance and dynamics parameters
const BETA = 1.0    # Performance noise std dev (within-game variability)
const GAMMA = 0.03  # Skill drift rate per time unit (between-game dynamics)

# Basic utility functions
const sqrt2 = sqrt(2)
const sqrt2pi = sqrt(2 * π)

# Helper functions
function cdf(x::Float64, mu::Float64=0.0, sigma::Float64=1.0)
    """
    Cumulative distribution function of a Gaussian distribution.

    Args:
        x: Value at which to evaluate the CDF
        mu: Mean of the distribution (default: 0)
        sigma: Standard deviation (default: 1)

    Returns:
        float: Probability that a sample from N(mu, sigma²) is less than or equal to x
    """
    z = -(x - mu) / (sigma * sqrt2)
    return 0.5 * erfc(z)
end

function pdf(x::Float64, mu::Float64, sigma::Float64)
    """
    Probability density function of a Gaussian distribution.

    Args:
        x: Value at which to evaluate the PDF
        mu: Mean of the distribution
        sigma: Standard deviation

    Returns:
        float: Probability density at x for N(mu, sigma²)
    """
    normalizer = (sqrt2pi * sigma)^-1
    functional = exp(-((x - mu)^2) / (2sigma^2))
    return normalizer * functional
end

function ppf(p::Float64, mu::Float64, sigma::Float64)
    """
    Percent point function (inverse CDF) of a Gaussian distribution.

    Args:
        p: Probability value (between 0 and 1)
        mu: Mean of the distribution
        sigma: Standard deviation

    Returns:
        float: Value x such that P(X ≤ x) = p for X ~ N(mu, sigma²)
    """
    return mu - sigma * sqrt2 * erfcinv(2 * p)
end

function v_w(mu::Float64, sigma::Float64, margin::Float64, tie::Bool)
    """
    Compute correction factors v and w for truncated Gaussian moments.

    These factors are used in the expectation propagation approximation
    for updating beliefs based on win/loss/tie outcomes.

    Args:
        mu: Mean of the Gaussian
        sigma: Standard deviation
        margin: Draw margin (determines tie region)
        tie: Boolean indicating if the outcome is a tie

    Returns:
        tuple: (v, w) correction factors for mean and variance
    """
    if !tie
        alpha = (margin - mu) / sigma
        v = pdf(-alpha, 0.0, 1.0) / cdf(-alpha, 0.0, 1.0)
        w = v * (v + (-alpha))
    else
        alpha = (-margin - mu) / sigma
        beta = (margin - mu) / sigma
        v = (pdf(alpha, 0.0, 1.0) - pdf(beta, 0.0, 1.0)) / (cdf(beta, 0.0, 1.0) - cdf(alpha, 0.0, 1.0))
        u = (alpha * pdf(alpha, 0.0, 1.0) - beta * pdf(beta, 0.0, 1.0)) / (cdf(beta, 0.0, 1.0) - cdf(alpha, 0.0, 1.0))
        w = -(u - v^2)
    end
    return v, w
end

function trunc(mu::Float64, sigma::Float64, margin::Float64, tie::Bool)
    """
    Compute parameters of a truncated Gaussian distribution.

    Args:
        mu: Mean of the original Gaussian
        sigma: Standard deviation of the original Gaussian
        margin: Draw margin
        tie: Boolean indicating if the outcome is a tie

    Returns:
        tuple: (mu_trunc, sigma_trunc) parameters of the truncated distribution
    """
    v, w = v_w(mu, sigma, margin, tie)
    mu_trunc = mu + sigma * v
    sigma_trunc = sigma * sqrt(1-w)
    return mu_trunc, sigma_trunc
end


# Gaussian struct and methods
mutable struct Gaussian
    """
    Represents a Gaussian (normal) distribution with algebraic operations.

    This class implements a Gaussian distribution N(mu, sigma²) with support
    for addition, subtraction, multiplication, and division operations that
    correspond to common probabilistic operations.

    Attributes:
        mu (float): Mean of the distribution
        sigma (float): Standard deviation of the distribution

    Properties:
        pi (float): Precision (inverse variance) = 1/sigma²
        tau (float): Precision-adjusted mean = mu/sigma²
    """
    mu::Float64
    sigma::Float64
    
    function Gaussian(mu::Real=MU, sigma::Real=SIGMA)
        sigma >= 0.0 || throw(ArgumentError("sigma should be greater than 0"))
        new(Float64(mu), Float64(sigma))
    end
end
Gaussian(;mu::Real=MU, sigma::Real=SIGMA) = Gaussian(mu, sigma)
Gaussian(mu::Real) = Gaussian(mu, SIGMA)


function approx(N::Gaussian, margin::Float64, tie::Bool)
    """
    Create a Gaussian approximation of a truncated distribution.

    Args:
        N: Gaussian object representing the prior distribution
        margin: Draw margin
        tie: Boolean indicating if the outcome is a tie

    Returns:
        Gaussian: Approximation of the truncated distribution
    """
    mu, sigma = trunc(N.mu, N.sigma, margin, tie)
    return Gaussian(mu, sigma)
end

function compute_kappa(k_prev::Float64, r::Real, mu::Float64, sigma2::Float64)
    # Just for fixed_point_approx (see below)
    term = k_prev - mu - r * sigma2 - 1
    sqrt_term = sqrt(term^2 + 2*sigma2)
    numerator = mu + r*sigma2 - 1 - k_prev + sqrt_term
    return log(numerator/(2*sigma2))
end

function fixed_point_approx(r::Real, mu::Float64, sigma::Float64, max_iter::Int= 16, tol::Float64 = 1e-6)
    """
    Gaussian approximation via fixed-point iteration for Poisson observations.

    Solves the fixed-point equations for the Gaussian approximation of p(d|r)
    when the result r is a non-negative score r ~ Poisson(r|exp(d)) and the
    difference of performance is Gaussian, d ~ N(d|mu, sigma²).

    Based on: Guo et al. (2012) "Score-based Bayesian skill learning"

    Args:
        r: Observed score difference (non-negative integer)
        mu: Prior mean of performance difference
        sigma: Prior standard deviation of performance difference
        max_iter: Maximum number of iterations (default: 16)
        tol: Convergence tolerance (default: 1e-6)

    Returns:
        tuple: (mu_new, sigma_new) parameters of the Gaussian approximation
    """
    sigma2 = sigma^2
    #
    # Initialize kappa
    kappa = 1.0
    #
    # Fixed-point iteration
    i = 0
    step = Inf
    while ((i < max_iter) & (step > tol))
        kappa_new = compute_kappa(kappa, r, mu, sigma2)
        step = abs(kappa_new - kappa)
        kappa = kappa_new
        #print(i, " ", step)
        i += 1
    end
    # Compute final mu_new and sigma2_new
    mu_new = mu + sigma2 * (r - exp(kappa))
    sigma2_new = sigma2 / (1 + sigma2 * exp(kappa))
    #
    #print(mu_new, sigma2_new)
    return mu_new, sqrt(sigma2_new)
end

function compute_margin(p_draw::Float64, sd::Float64)
    """
    Compute the draw margin based on draw probability.

    Args:
        p_draw: Probability of a draw (between 0 and 1)
        sd: Standard deviation of the performance difference

    Returns:
        float: Draw margin (positive value defining the tie region)
    """
    return abs(ppf(0.5-p_draw/2, 0.0, sd ))
end

# Base methods for Gaussian
Base.iterate(g::Gaussian) = (g.mu, 1)
Base.iterate(g::Gaussian, state::Int) = state == 1 ? (g.sigma, 2) : nothing

Base.show(io::IO, g::Gaussian) = print(io, "N(mu=$(round(g.mu, digits=6)), sigma=$(round(g.sigma, digits=6)))")

# Properties
# Precision: 1/sigma² (returns inf if sigma=0)
pi(g::Gaussian) = g.sigma > 0.0 ? 1/g.sigma^2 : Inf
# Precision-adjusted mean: mu/sigma² (returns 0 if sigma=0)
tau(g::Gaussian) = g.sigma > 0.0 ? g.mu * pi(g) : 0.0

# Operators
import Base: +, -, *, /, ==

function +(g1::Gaussian, g2::Gaussian)
    """
    Addition of independent Gaussians (convolution).

    If X ~ N(mu1, sigma1²) and Y ~ N(mu2, sigma2²) are independent,
    then X + Y ~ N(mu1+mu2, sigma1²+sigma2²)
    """
    Gaussian(g1.mu + g2.mu, sqrt(g1.sigma^2 + g2.sigma^2))
end

function -(g1::Gaussian, g2::Gaussian)
    """
    Subtraction of independent Gaussians.

    If X ~ N(mu1, sigma1²) and Y ~ N(mu2, sigma2²) are independent,
    then X - Y ~ N(mu1-mu2, sigma1²+sigma2²)
    """
    Gaussian(g1.mu - g2.mu, sqrt(g1.sigma^2 + g2.sigma^2))
end

function *(g::Gaussian, m::Union{Float64,Int})
    """
    Scalar multiplication: k*N(mu, sigma²) = N(k*mu, (k*sigma)²)
    """
    isinf(m) && return N_inf
    Gaussian(m * g.mu, abs(m) * g.sigma)
end
*(m::Union{Float64,Int}, g::Gaussian) = g * m

function *(g1::Gaussian, g2::Gaussian)
    """
    Multiplication of Gaussians.

    N(mu1, sigma1²) * N(mu2, sigma2²) ∝ N(mu_new, sigma_new²)
    where precision-based formulas are used for numerical stability
    """
    pi(g2) == 0 && return g1
    pi(g1) == 0 && return g2
    pi_new = pi(g1) + pi(g2)
    Gaussian((tau(g1) + tau(g2))/pi_new, pi_new^(-1/2))
end

function /(g1::Gaussian, g2::Gaussian)
    """
    Division of Gaussians (removes the contribution of M from self).

    Used in message passing to compute marginals from joint distributions.
    Computed using precision: pi_new = pi_self - pi_M
    """
    pi_new = pi(g1) - pi(g2)
    sigma_new = pi_new == 0.0 ? Inf : pi_new^(-1/2)
    mu_new = pi_new == 0.0 ? 0.0 : (tau(g1) - tau(g2))/pi_new
    Gaussian(mu_new, sigma_new)
end

function cdf(N::Gaussian, x::Float64)
    """Evaluate CDF at x"""
    return cdf(x, N.mu, N.sigma)
end
function pdf(N::Gaussian, x::Float64)
    """Evaluate PDF at x"""
    return pdf(x, N.mu, N.sigma)
end
function ppf(N::Gaussian, p::Float64)
    """Evaluate PPF at p"""
    return ppf(p, N.mu, N.sigma)
end

function delta(g1::Gaussian, g2::Gaussian)
    """
    Compute the difference between two Gaussians.

    Returns:
        tuple: (|mu1 - mu2|, |sigma1 - sigma2|)
    """
    (abs(g1.mu - g2.mu), abs(g1.sigma - g2.sigma))
end

function Base.isapprox(N::Gaussian, M::Gaussian, atol::Real=1e-5)
    """
    Check if two Gaussians are approximately equal.

    Args:
        M: Another Gaussian object
        tol: Tolerance for comparison (default: 1e-5)

    Returns:
        bool: True if both mu and sigma are within tolerance
    """
    return (abs(N.mu - M.mu) < atol) & (abs(N.sigma - M.sigma) < atol)
end

# Constants
const N01 = Gaussian(0.0, 1.0)
const N00 = Gaussian(0.0, 0.0)
const N_inf = Gaussian(0.0, Inf)
const Nms = Gaussian(MU, SIGMA)




# Player struct
mutable struct Player
    """
    Represents a player/agent with skill distribution and performance parameters.

    Attributes:
        prior (Gaussian): Player's skill distribution
        beta (float): Standard deviation of performance noise (within-game variability)
        gamma (float): Skill drift rate per time unit (between-game learning/decay)
    """
    prior::Gaussian
    beta::Float64
    gamma::Float64
    
    function Player(prior::Gaussian=Gaussian(MU, SIGMA), beta::Float64=BETA, gamma::Float64=GAMMA)
        new(prior, beta, gamma)
    end
end

function performance(p::Player)
    """
    Generate a performance distribution: skill + noise.

    Returns:
        Gaussian: Performance ~ N(skill_mu, skill_sigma² + beta²)
    """
    p.prior + Gaussian(0.0, p.beta)
end

"""String representation of the Player."""
Base.show(io::IO, p::Player) = print(io, "Player($(p.prior), beta=$(p.beta), gamma=$(p.gamma))")

# Team variable struct
mutable struct TeamVariable
    """
    Internal class representing a team's performance variable in message passing.

    Attributes:
        prior: Team performance prior distribution
        likelihood_lose: Likelihood message from losing constraint
        likelihood_win: Likelihood message from winning constraint
    """
    prior::Gaussian
    likelihood_lose::Gaussian
    likelihood_win::Gaussian
    
    function TeamVariable(prior::Gaussian, likelihood_lose::Gaussian=N_inf, likelihood_win::Gaussian=N_inf)
        new(prior, likelihood_lose, likelihood_win)
    end
end

# Properties for TeamVariable

# Full posterior: prior * all likelihoods
p(t::TeamVariable) = t.prior * t.likelihood_lose * t.likelihood_win

# Posterior after incorporating lose constraint
posterior_win(t::TeamVariable) = t.prior * t.likelihood_lose

# Posterior after incorporating win constraint
posterior_lose(t::TeamVariable) = t.prior * t.likelihood_win

# Combined likelihood from both constraints
likelihood(t::TeamVariable) = t.likelihood_win * t.likelihood_lose


# Difference Messages struct
mutable struct DiffMessages
    """
    Internal class for performance difference variables in message passing.

    Attributes:
        prior: Prior distribution of performance difference
        likelihood: Likelihood message from outcome observation
    """
    prior::Gaussian
    likelihood::Gaussian

    function DiffMessages(prior::Gaussian, likelihood::Gaussian=N_inf)
        new(prior, likelihood)
    end
end

# Get posterior probability
function p(d::DiffMessages)
    return d.prior * d.likelihood
end


# Game types enum
@enum GameType Ordinal Continuous Discrete

# Helper functions for sorting
function orden(xs::Vector; reverse::Bool=true)
    sorted_indices = sortperm(xs, rev=reverse)
    return sorted_indices
end


mutable struct Game
    """
    Represents a single game/match with multiple teams and an outcome.

    This class performs Bayesian inference on player skills given a game result
    using expectation propagation with Gaussian message passing.

    Attributes:
        teams: List of teams, where each team is a list of Player objects
        result: Outcome for each team (lower is better, ties have equal values)
        p_draw: Probability of a draw (defines draw margin)
        weights: Contribution weight of each player in each team
        obs: Observation model - "Ordinal" (ranking), "Continuous" (score), or "Discrete" (count)
        evidence: Marginal likelihood of the observed outcome
        likelihoods: Likelihood messages for each player's skill

    Example:
        > playerA = Player()
        > playerB = Player()
        > playerC = Player()
        > teams = [[playerA, playerB], [playerC]]
        > result = [1, 2]  # First team wins
        > game = Game(teams, result)
        > posteriors = posteriors(game)
    """
    teams::Vector{Vector{Player}}
    result::Vector{Float64}
    p_draw::Float64
    weights::Vector{Vector{Float64}}
    o::Vector{Int}
    t::Vector{TeamVariable}
    d::Vector{DiffMessages}
    tie::Union{Vector{Bool}, Nothing}
    margin::Union{Vector{Float64}, Nothing}
    obs::String
    evidence::Float64
    likelihoods::Vector{Vector{Gaussian}}

    function Game(teams::Vector{Vector{Player}},
                 result::Vector{Float64}=Float64[],
                 p_draw::Float64=0.0,
                 weights::Vector{Vector{Float64}}=Vector{Vector{Float64}}(),
                 obs::String="Ordinal")
        """
        Initialize a Game.

        Args:
            teams: List of teams, each team is a list of Player objects
            result: List of outcomes (one per team). Lower is better.
                   Equal values indicate ties. Default: decreasing order
            p_draw: Draw probability, between 0 and 1 (default: 0.0)
            weights: Player contribution weights (default: all 1.0)
            obs: Observation model - "Ordinal", "Continuous", or "Discrete" (default: "Ordinal")
        """
        # Initialize default result if not provided
        if isempty(result)
            result = collect(length(teams)-1:-1:0)
        end

        # Initialize default weights if not provided
        if isempty(weights)
            weights = [[1.0 for _ in t] for t in teams]
        end

        # Create new instance
        g = new()
        g.teams = teams
        g.result = result
        g.weights = weights
        g.p_draw = p_draw
        g.obs = obs
        g.evidence = 1.0

        # Calculate derived properties
        g.o = orden(g)
        g.t = performance_teams(g)
        g.d = difference_teams(g)

        # Initialize tie and margin based on observation type
        if obs == "Ordinal"
            g.tie = [g.result[g.o[e]] == g.result[g.o[e+1]] for e in 1:length(g.d)]
            g.margin = margin(g)
        else
            g.tie = nothing
            g.margin = nothing
        end

        # Calculate likelihoods
        g.likelihoods = likelihoods(g)

        return g
    end
end
Game(teams::Vector{Vector{Player}}, result::Vector{Float64}, p_draw::Float64) = Game(teams, result, p_draw, Vector{Vector{Float64}}())
Game(teams::Vector{Vector{Player}}, result::Vector{Float64}; p_draw::Float64=0.0,weights::Vector{Vector{Float64}}=Vector{Vector{Float64}}()) = Game(teams, result, p_draw, weights)
Game(teams::Vector{Vector{Player}}; result::Vector{Float64}=Float64[],p_draw::Float64=0.0,weights::Vector{Vector{Float64}}=Vector{Vector{Float64}}()) = Game(teams, result, p_draw, weights)
# Int
Game(teams::Vector{Vector{Player}}, result::Vector{Int64}, p_draw::Float64) = Game(teams, Float64.(result), p_draw, Vector{Vector{Float64}}())
Game(teams::Vector{Vector{Player}}, result::Vector{Int64}; p_draw::Float64=0.0,weights::Vector{Vector{Float64}}=Vector{Vector{Float64}}()) = Game(teams, Float64.(result), p_draw, weights)
Game(teams::Vector{Vector{Player}}; result::Vector{Int64}=Int64[],p_draw::Float64=0.0,weights::Vector{Vector{Float64}}=Vector{Vector{Float64}}()) = Game(teams, Float64.(result), p_draw, weights)


# Basic operations
function Base.show(io::IO, game::Game)
    """String representation of the Game."""
    print(io, "Game($(game.teams))")
end

function Base.length(game::Game)
    """Return number of teams in the game."""
    return length(game.teams)
end

# Core methods
function orden(game::Game)
    """
    Compute the ordering of teams by result (best to worst).

    Returns:
        list: Indices of teams sorted by result (descending order)
    """
    return sortperm(game.result, rev=true)
end

function margin(game::Game)
    if game.p_draw == 0.0
        return zeros(length(game.d))
    end
    return [begin
        sd = sqrt(sum(a.beta^2 for a in game.teams[game.o[e]]) +
                 sum(a.beta^2 for a in game.teams[game.o[e+1]]))
        compute_margin(game.p_draw, sd)
    end for e in 1:length(game.d)]
end

function performance_individuals(game::Game)
    # Generate individual performances by adding noise to skills
    res = Vector{Vector{Any}}()
    for t in 1:length(game.teams)
        push!(res, [])  # Team container
        for i in 1:length(game.teams[t])
            push!(res[end], performance(game.teams[t][i]) * game.weights[t][i])
        end
    end
    return res
end

function performance_teams(game::Game)
    # Sum of individual performances
    performances = performance_individuals(game)
    return [TeamVariable(sum(team)) for team in performances]
end

function difference_teams(game::Game)
    res = Vector{Any}()
    for e in 1:length(game)-1
        push!(res, DiffMessages(game.t[game.o[e]].prior - game.t[game.o[e+1]].prior))
    end
    return res
end

function partial_evidence!(game::Game, i_d::Int)
    """Compute partial evidence for a difference variable."""
    mu, sigma = game.d[i_d].prior

    if game.obs == "Ordinal"
        if game.tie[i_d]
            game.evidence *= (cdf(game.margin[i_d], mu, sigma) - cdf(-game.margin[i_d], mu, sigma))
        else
            game.evidence *= (1 - cdf(game.margin[i_d], mu, sigma))
        end
    elseif game.obs == "Continuous"
        game.evidence *= pdf(game.result[game.o[i_d]] - game.result[game.o[i_d+1]], mu, sigma)
    elseif game.obs == "Discrete"
        r = Int(round(game.result[game.o[i_d]] - game.result[game.o[i_d+1]]))
        # Monte Carlo Solution
        N = 5000
        hardcoded_lower_bound = 1/(2*N)
        count = 0
        for _ in 1:N
            d_sample = rand(Normal(mu, sigma))
            lambda = min(exp(d_sample), 1e10)  # Cap lambda to avoid overflow
            if rand(Poisson(lambda)) == r
                count += 1
            end
        end
        evidence = count / N
        game.evidence *= hardcoded_lower_bound + evidence
    end
end

function likelihood_difference(game::Game, i_d::Int)
    if game.obs == "Ordinal"
        return approx(game.d[i_d].prior, game.margin[i_d], game.tie[i_d]) / game.d[i_d].prior
    elseif game.obs == "Continuous"
        return Gaussian(game.result[game.o[i_d]] - game.result[game.o[i_d+1]], 0.0)
    elseif game.obs == "Discrete"
        r = game.result[game.o[i_d]] - game.result[game.o[i_d+1]]
        mu, sigma = game.d[i_d].prior
        return Gaussian(fixed_point_approx(r, mu, sigma)...) / game.d[i_d].prior
    end
end

function likelihood_convergence!(game::Game)
    """Iterate likelihood messages until convergence."""
    # Convergence loop
    for i in 1:5
        # Forward pass
        for e in 1:length(game.d)
            game.d[e].prior = posterior_win(game.t[game.o[e]]) - posterior_lose(game.t[game.o[e+1]])
            if i == 1
                partial_evidence!(game, e)
            end
            game.d[e].likelihood = likelihood_difference(game, e)
            likelihood_lose = posterior_win(game.t[game.o[e]]) - game.d[e].likelihood
            game.t[game.o[e+1]].likelihood_lose = likelihood_lose
        end

        # Backward pass
        for e in length(game.d):-1:1
            game.d[e].prior = posterior_win(game.t[game.o[e]]) - posterior_lose(game.t[game.o[e+1]])
#             if (i == 1) && (e == length(game.d)-1)
#                 partial_evidence!(game, e)
#             end
            game.d[e].likelihood = likelihood_difference(game, e)
            likelihood_win = posterior_lose(game.t[game.o[e+1]]) + game.d[e].likelihood
            game.t[game.o[e]].likelihood_win = likelihood_win
        end
    end

    # Handle single difference case
    if length(game.d) == 1
        partial_evidence!(game, 1)
        game.d[1].prior = posterior_win(game.t[game.o[1]]) - posterior_lose(game.t[game.o[2]])
        game.d[1].likelihood = likelihood_difference(game, 1)
    end

    # Update final likelihoods
    game.t[game.o[1]].likelihood_win = posterior_lose(game.t[game.o[2]]) + game.d[1].likelihood
    game.t[game.o[end]].likelihood_lose = posterior_win(game.t[game.o[end-1]]) - game.d[end].likelihood

    return [likelihood(game.t[e]) for e in 1:length(game.t)]
end

function likelihood_performance(game::Game)
    """Compute likelihood messages for individual performances."""
    performances = performance_individuals(game)
    likelihood_teams = likelihood_convergence!(game)
    # te = p1 + p2 + p3  <=>  p1 = te - (p2 + p3) = te - te_without_i
    res = Vector{Vector{Any}}()
    for e in 1:length(game.teams)
        push!(res, [])
        for i in 1:length(game.teams[e])
            te = likelihood_teams[e]
            te_without_i = Gaussian(
                game.t[e].prior.mu - performances[e][i].mu,
                sqrt(game.t[e].prior.sigma^2 - performances[e][i].sigma^2)
            )

            w_i = game.weights[e][i]
            push!(res[end], (w_i == 0 ? Inf : 1/w_i) * (te - te_without_i))
        end
    end
    return res
end

function likelihood_skill(game::Game)
    """Compute likelihood messages for player skills."""
    lh_p = likelihood_performance(game)
    res = Vector{Vector{Any}}()

    for e in 1:length(lh_p)
        push!(res, [])
        for i in 1:length(lh_p[e])
            ruido = Gaussian(0, game.teams[e][i].beta)
            push!(res[end], lh_p[e][i] - ruido)
        end
    end
    return res
end

function likelihood_analytic(game::Game)
    partial_evidence!(game, 1)
    """Compute likelihoods analytically for 2-team games."""
    ψ, ϑ = game.d[1].prior
    ψ_div, ϑ_div = likelihood_difference(game, 1)

    res = Vector{Vector{Any}}()
    for t in 1:length(game.t)
        push!(res, [])
        lose_case = (t == 2)

        for i in 1:length(game.teams[game.o[t]])
            mu_i, sigma_i = game.teams[game.o[t]][i].prior
            w_i = game.weights[game.o[t]][i]
            inv_w_i = w_i == 0 ? Inf : 1/w_i

            mu_analytic = mu_i + inv_w_i * (-ψ + ψ_div) * (-1)^lose_case
            sigma_analytic = sqrt((inv_w_i^2) * ϑ_div^2 + (inv_w_i^2) * ϑ^2 - sigma_i^2)

            push!(res[end], Gaussian(mu_analytic, sigma_analytic))
        end
    end

    return game.o[1] < game.o[2] ? [res[1], res[2]] : [res[2], res[1]]
end

function likelihoods(game::Game)
    """Compute likelihood messages using appropriate method."""
    if length(game.teams) == 2
        return likelihood_analytic(game)
    else
        return likelihood_skill(game)
    end
end

function posteriors(game::Game)
    """
    Compute posterior skill distributions for all players.

    Combines each player's prior skill with the likelihood from the game outcome.

    Returns:
        list: Nested list of Gaussian posteriors, structured as [team][player]
    """
    res = Vector{Vector{Any}}()
    for e in 1:length(game.teams)
        push!(res, [])
        for i in 1:length(game.teams[e])
            push!(res[end], game.teams[e][i].prior * game.likelihoods[e][i])
        end
    end
    return res
end


# Skill structure
mutable struct Skill
    """
    Internal class representing a player's skill at a specific time point.

    Stores messages from forward/backward passes and likelihoods from games.
    Used internally by History for temporal inference.

    Attributes:
        bevents: Indices of games (within batch) this player participated in
        forward: Forward message from past games
        backward: Backward message from future games
        likelihoods: List of likelihood messages from games at this time
        online: Online estimate (for online learning mode)
    """
    bevents::Vector{Int}
    forward::Gaussian
    backward::Gaussian
    likelihoods::Vector{Gaussian}
    online::Union{Nothing, Gaussian}

    Skill(bevents::Vector{Int}=Vector{Int}(),
          forward::Gaussian=Gaussian(0, Inf),
          backward::Gaussian=Gaussian(0, Inf),
          likelihoods::Vector{Gaussian}=Vector{Gaussian}(),
          online::Union{Nothing, Gaussian}=nothing) = 
        new(bevents, forward, backward, likelihoods, online)
end
Skill(;bevents::Vector{Int}=Vector{Int}(),
      forward::Gaussian=Gaussian(0, Inf),
      backward::Gaussian=Gaussian(0, Inf),
      likelihoods::Vector{Gaussian}=Vector{Gaussian}(),
      online::Union{Nothing, Gaussian}=nothing) = 
    Skill(bevents, forward, backward, likelihoods, online)
Skill(;bevents::Vector{Int}=Vector{Int}(),
      likelihoods::Vector{Gaussian}=Vector{Gaussian}()) = 
    Skill(bevents, Gaussian(0, Inf), Gaussian(0, Inf), likelihoods, nothing)


Base.show(io::IO, s::Skill) = print(io,
    "Skill(events=$(length(s.bevents)))")

prior(s::Skill) = s.forward * s.backward

# Full posterior: forward * backward * all likelihoods
posterior(s::Skill) = s.forward * s.backward * prod(s.likelihoods)

# Forward posterior: forward message * likelihoods
forward_posterior(s::Skill) = s.forward * prod(s.likelihoods)

# Backward posterior: backward message * likelihoods
backward_posterior(s::Skill) = s.backward * prod(s.likelihoods)

function likelihood(s::Skill, e::Int)
    """Get likelihood for event e."""
    i = findfirst(x -> x == e, s.bevents)
    return s.likelihoods[i]
end
function update_likelihood!(s::Skill, e::Int, new_likelihood::Gaussian)
    i = findfirst(x -> x == e, s.bevents)
    step = delta(new_likelihood, s.likelihoods[i])
    s.likelihoods[i] = new_likelihood
    return step
end

"""
    History

Represents a sequence of games with temporal skill inference.

The History object manages multiple games over time, performing Bayesian inference
to estimate how player skills evolve. It supports both batch (offline) and online
(sequential) learning modes.

# Constructor

```julia
History(composition, results=[], times=[], priors=nothing;
        mu=0.0, sigma=3.0, beta=1.0, gamma=0.15, p_draw=0.0,
        online=false, weights=[], obs=[])
```

# Arguments

- `composition::Vector{Vector{Vector{String}}}`: Games structure. Each game is a vector of teams,
  each team is a vector of player names. Example: `[[["Alice"], ["Bob"]], [["Bob"], ["Charlie"]]]`
- `results::Vector{Vector{Float64}}`: Game outcomes. Each game has a vector of team scores/ranks.
  For ordinal games: use 1.0 for winner, 0.0 for loser. For draws: both 0.5.
  Default: auto-generates based on composition order
- `times::Vector{Int}`: Time point for each game (must be unique and sorted).
  Default: sequential integers [1, 2, 3, ...]
- `priors::Union{Nothing, Dict{String,Player}}`: Initial skill distributions for specific players.
  Default: all players initialized with N(mu, sigma²)

# Keyword Arguments

- `mu::Float64=0.0`: Default prior mean for player skills
- `sigma::Float64=3.0`: Default prior standard deviation for player skills
- `beta::Float64=1.0`: Performance noise (within-game variability)
- `gamma::Float64=0.15`: Skill drift per time unit (between-game dynamics)
- `p_draw::Float64=0.0`: Draw probability (0.0 = no draws, 1.0 = always draws)
- `online::Bool=false`: Online learning mode (process games sequentially)
- `weights::Vector{Vector{Vector{Float64}}}`: Player contribution weights per game/team
- `obs::Vector{GameType}`: Observation model per game (Ordinal, Continuous, or Discrete)

# Attributes

- `size::Int`: Total number of games
- `batches`: Games grouped by time point
- `bresults`: Results grouped by time point
- `btimes`: Unique time points
- `bskills`: Skill states at each time point (internal)
- `bweights`: Weights grouped by time point
- `bobs`: Observation models grouped by time point
- `bevidence`: Evidence (likelihood) for each game
- `online::Bool`: Learning mode flag
- `b_until::Int`: Current batch index (for online mode)

# Examples

## Basic usage (batch mode)

```julia
# Simple 1v1 games
composition = [[["Alice"], ["Bob"]], 
               [["Bob"], ["Charlie"]], 
               [["Alice"], ["Charlie"]]]
results = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]  # Alice beats Bob, etc.

h = History(composition=composition, results=results)
convergence(h)
lc = learning_curves(h)
println("Alice's final skill: ", lc["Alice"][end][2])
```

## Team games with explicit times

```julia
composition = [[["Alice", "Bob"], ["Charlie", "Dave"]],
               [["Alice", "Dave"], ["Bob", "Charlie"]]]
results = [[1.0, 0.0], [0.5, 0.5]]  # First game: team 1 wins, second: draw
times = [1, 5]  # Games happen at different times

h = History(composition=composition, results=results, times=times, p_draw=0.1)
convergence(h)
```

## Online learning mode

```julia
# Process games sequentially as they arrive
h = History(composition=initial_games, online=true)
convergence(h)  # Process first batch

# Add more games later
add_history!(h, new_games, results=new_results)
convergence(h)  # Process new batch

lc = learning_curves(h, online=true)  # Get online estimates
```

## Custom priors and parameters

```julia
# Set specific priors for known players
priors = Dict(
    "Expert" => Player(Gaussian(10.0, 1.0), 1.0, 0.1),
    "Novice" => Player(Gaussian(-5.0, 2.0), 1.5, 0.2)
)

h = History(composition=games,
            priors=priors,
            mu=0.0,         # Default prior mean
            sigma=3.0,      # Default prior std
            beta=1.0,       # Performance noise
            gamma=0.15)     # Skill drift rate
```

## Different observation models

```julia
using TrueSkillThroughTime
const ttt = TrueSkillThroughTime

# Mix of ordinal (rankings) and continuous (scores)
obs = [ttt.Ordinal, ttt.Continuous, ttt.Ordinal]
results = [[1.0, 0.0],    # Ordinal: winner/loser
           [10.5, 8.3],   # Continuous: actual scores
           [1.0, 0.0]]    # Ordinal: winner/loser

h = History(composition=games, results=results, obs=obs)
```

# See Also

- `convergence(h)`: Run inference to estimate skills
- `learning_curves(h)`: Extract skill trajectories
- `add_history!(h, ...)`: Add new games to existing history
- `log_evidence(h)`: Compute model fit
"""
mutable struct History
    size::Int
    batches::Vector{Vector{Vector{Vector{String}}}}
    bresults::Vector{Vector{Vector{Float64}}}
    btimes::Vector{Int64}
    bskills::Vector{Dict{String, Skill}}
    bweights::Vector{Vector{Vector{Vector{Float64}}}}
    bobs::Vector{Vector{Int}}
    bevidence::Vector{Vector{Union{Nothing, Float64}}}
    mu::Float64
    sigma::Float64
    beta::Float64
    gamma::Float64
    p_draw::Float64
    priors::Dict{String, Player}
    _last_message::Union{Nothing,DefaultDict{String, Gaussian}}
    _last_time::Union{Nothing,Dict{String, Int}}
    online::Bool
    b_until::Int

    function History(
        composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}}=Vector{Vector{Float64}}(),
        times::Vector{Int}=Int[],
        priors::Union{Nothing, Dict{String,Player}}=nothing,
        mu::Float64=0.0,
        sigma::Float64=3.0,
        beta::Float64=1.0,
        gamma::Float64=0.15,
        p_draw::Float64=0.0,
        online::Bool=false,
        weights::Vector{Vector{Vector{Float64}}}=Vector{Vector{Vector{Float64}}}(),
        obs::Vector{GameType}=GameType[]
    )
        check_input(composition, results, times, priors, mu, sigma, beta, gamma, p_draw, weights, obs)

        h = new()
        h.size = 0
        h.batches = Vector{Vector{Vector{Vector{String}}}}()
        h.bresults = Vector{Vector{Vector{Float64}}}()
        h.btimes = Int64[]
        h.bskills = Vector{Dict{String, Skill}}()
        h.bweights = Vector{Vector{Vector{Vector{Float64}}}}()
        h.bobs = Vector{Vector{Int}}()
        h.bevidence = Vector{Vector{Union{Nothing, Float64}}}()

        h.mu = mu
        h.sigma = sigma
        h.beta = beta
        h.gamma = gamma
        h.p_draw = p_draw

        # Initialize priors with default values if not provided
        h.priors = if isnothing(priors)
            Dict{String, Player}()
        else
            priors
        end

        h._last_message = nothing
        h._last_time = nothing
        h.online = online

        init_batches!(h, composition, results, times, weights, obs)

        h.b_until = h.online ? 1 : length(h.batches)

        return h
    end
end
History(composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}}=Vector{Vector{Float64}}(),
        times::Vector{Int}=Int[],
        priors::Union{Nothing, Dict{String,Player}}=nothing;
        mu::Float64=0.0,
        sigma::Float64=3.0,
        beta::Float64=1.0,
        gamma::Float64=0.15,
        p_draw::Float64=0.0,
        online::Bool=false,
        weights::Vector{Vector{Vector{Float64}}}=Vector{Vector{Vector{Float64}}}(),
        obs::Vector{GameType}=GameType[]) =
    History(composition, results, times, priors, mu, sigma, beta, gamma, p_draw, online, weights, obs)
History(;composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}}=Vector{Vector{Float64}}(),
        times::Vector{Int}=Int[],
        priors::Union{Nothing, Dict{String,Player}}=nothing,
        mu::Float64=0.0,
        sigma::Float64=3.0,
        beta::Float64=1.0,
        gamma::Float64=0.15,
        p_draw::Float64=0.0,
        online::Bool=false,
        weights::Vector{Vector{Vector{Float64}}}=Vector{Vector{Vector{Float64}}}(),
        obs::Vector{GameType}=GameType[]) =
    History(composition, results, times, priors, mu, sigma, beta, gamma, p_draw, online, weights, obs)


# Helper methods
function check_input(
        composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}},
        times::Vector{Int},
        priors::Union{Nothing, Dict{String,Player}},
        mu::Float64,
        sigma::Float64,
        beta::Float64,
        gamma::Float64,
        p_draw::Float64,
        weights::Vector{Vector{Vector{Float64}}},
        obs::Vector{GameType})
    check_data(composition, results, times, priors, weights, obs)
    sigma < 0.0 && throw(ArgumentError("sigma < 0.0"))
    beta < 0.0 && throw(ArgumentError("beta < 0.0"))
    gamma < 0.0 && throw(ArgumentError("gamma < 0.0"))
    (p_draw < 0.0 || p_draw > 1.0) && throw(ArgumentError("p_draw < 0.0 or p_draw > 1.0"))
end

function check_data(
        composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}},
        times::Vector{Int},
        priors::Union{Nothing, Dict{String,Player}},
        weights::Vector{Vector{Vector{Float64}}},
        obs::Vector{GameType})
    if !isempty(results) && length(composition) != length(results)
        throw(ArgumentError("len(composition) != len(results)"))
    end
    if !isempty(times) && length(composition) != length(times)
        throw(ArgumentError("len(composition) != len(times)"))
    end
    if !isnothing(priors) && !isa(priors, Dict)
        throw(ArgumentError("priors must be a Dict"))
    end
    if !isempty(weights) && length(composition) != length(weights)
        throw(ArgumentError("len(composition) != len(weights)"))
    end
    if !isempty(obs) && length(composition) != length(obs)
        throw(ArgumentError("len(composition) != len(obs)"))
    end
end

function init_batches!(h::History,
        composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}},
        times::Vector{Int},
        weights::Vector{Vector{Vector{Float64}}},
        obs::Vector{GameType})
    times = isempty(times) ? collect(0:length(composition)-1) : times
    last_time = -Inf
    for i_e in sortperm(times)
        h.size += 1
        t = times[i_e]
        if t != last_time
            push!(h.btimes, t)
            push!(h.batches, Vector{Vector{Vector{String}}}())
            push!(h.bresults, Vector{Vector{Float64}}())
            push!(h.bweights, Vector{Vector{Vector{Float64}}}())
            push!(h.bskills, Dict{String, Skill}())
            push!(h.bobs, Vector{Int}())
            push!(h.bevidence, Vector{Union{Nothing, Float64}}())
            last_time = t
        end
        add_to_batch!(h, length(h.batches), i_e, composition, results, times, weights, obs)
    end
end

function add_history!(h::History, 
                      composition::Vector{Vector{Vector{String}}}, 
                      results::Vector{Vector{Float64}}=Vector{Vector{Float64}}(),
                      times::Vector{Int}=Int[], 
                      priors::Union{Nothing, Dict{String,Player}}=nothing, 
                      weights::Vector{Vector{Vector{Float64}}}=Vector{Vector{Vector{Float64}}}(), 
                      obs::Vector{GameType}=GameType[])
    """
    Add new games to an existing History object.
    
    This function allows incremental updates to a history, useful for online learning
    or when new game data becomes available. New players are automatically initialized,
    and the history is re-converged after adding games (unless in online mode).
    
    Args:
        h: Existing History object to update
        composition: Vector of games, each game is a vector of teams, each team is a vector of player names
        results: Vector of game outcomes (default: empty, auto-generates)
        times: Vector of time points for each game (default: sequential after existing games)
        priors: Dictionary of Player objects for new players (default: use h's default priors)
        weights: Vector of player contribution weights per game (default: equal weights)
        obs: Vector of observation models per game (default: Ordinal for all)
    
    Example:
        ```julia
        # Create initial history
        h = History(composition=initial_games, online=true)
        convergence(h)
        
        # Add more games later
        add_history!(h, new_games, results=new_outcomes)
        convergence(h)
        
        # Get updated learning curves
        lc = learning_curves(h)
        ```
    
    Note:
        - In offline mode, automatically re-runs convergence after adding games
        - In online mode, new batches need explicit convergence() call
        - New players are initialized with History's default μ, σ, β, γ unless specified in priors
    """
    
    check_data(composition, results, times, priors, weights, obs)

    # Merge priors and initialize new agents
    priors_input = isnothing(priors) ? Dict() : priors
    h.priors = merge(priors_input, h.priors)

    last_t = isempty(h.btimes) ? 0 : h.btimes[end]
    times = isempty(times) ? collect(last_t+1:last_t+length(composition)) : times
    
    # Sort by time and add to appropriate batches
    for i_e in 1:length(composition)
        h.size += 1
        t = times[i_e]
        i_b = findfirst(==(t), h.btimes)

        if isnothing(i_b)
            # Need to insert in sorted order
            insert_idx = searchsortedfirst(h.btimes, t)
            insert!(h.btimes, insert_idx, t)
            insert!(h.batches, insert_idx, Vector{Vector{Vector{String}}}())
            insert!(h.bresults, insert_idx, Vector{Vector{Float64}}())
            insert!(h.bweights, insert_idx, Vector{Vector{Vector{Float64}}}())
            insert!(h.bskills, insert_idx, Dict{String, Skill}())
            insert!(h.bobs, insert_idx, Vector{Int}())
            insert!(h.bevidence, insert_idx, Vector{Union{Nothing, Float64}}())
            i_b = insert_idx
        end

        add_to_batch!(h, i_b, i_e, composition, results, times, weights, obs)
    end
    
    # Re-run convergence
    h.b_until = length(h.batches)
    if !h.online
        convergence(h, verbose=false)
    end
end

function add_to_batch!(h::History, i_b::Int, i::Int,
        composition::Vector{Vector{Vector{String}}},
        results::Vector{Vector{Float64}},
        times::Vector{Int},
        weights::Vector{Vector{Vector{Float64}}},
        obs::Vector{GameType})
    push!(h.batches[i_b], composition[i])
    push!(h.bresults[i_b], !isempty(results) ? results[i] : Float64[])
    push!(h.bweights[i_b], !isempty(weights) ? weights[i] : Vector{Vector{Float64}}())
    push!(h.bobs[i_b], !isempty(obs) ? Int(obs[i]) : Int(Ordinal))
    push!(h.bevidence[i_b], nothing)

    e = length(h.batches[i_b])
    for team in composition[i]
        for name in team
            if haskey(h.bskills[i_b], name)
                push!(h.bskills[i_b][name].bevents, e)
                push!(h.bskills[i_b][name].likelihoods, N_inf)
            else
                h.bskills[i_b][name] = Skill(bevents=[e], likelihoods=[N_inf])
            end
        end
    end
end

function _in_skills!(h::History, b::Int, forward::Bool)
    for name in keys(h.bskills[b])#name="b"
        old_t = haskey(h._last_time, name) ? h._last_time[name] : nothing
        elapsed = !isnothing(old_t) ? abs(h.btimes[b] - old_t) : 0
        
        # Get the appropriate player (either from priors or use default values)
        if haskey(h.priors, name)
            gamma = h.priors[name].gamma
        else
            gamma = h.gamma
        end
        
        recive = h._last_message[name] + Gaussian(0, min(sqrt(elapsed * (gamma^2)), 1.67 * h.sigma))

        if forward
            h.bskills[b][name].forward = recive
            # Initialize online estimate if in online mode and not already set
            if h.online && isnothing(h.bskills[b][name].online)
                h.bskills[b][name].online = recive
            end
        else
            h.bskills[b][name].backward = recive
        end
    end
end
function _up_skills!(h::History, b::Int, e::Int)
    # Get the observation model string
    obs_string = string(GameType(h.bobs[b][e]))
    
    g = Game(
        within_priors(h, b, e),
        h.bresults[b][e],
        h.p_draw,
        isempty(h.bweights[b][e]) ? Vector{Vector{Float64}}() : h.bweights[b][e],
        obs_string
    )
    likelihoods = g.likelihoods

    # Update evidence
    if h.online & isnothing(h.bevidence[b][e])
        h.bevidence[b][e] = g.evidence
    elseif !h.online
        h.bevidence[b][e] = g.evidence
    end

    mu_step_max = 0.0
    sigma_step_max = 0.0

    for t in 1:length(h.batches[b][e])
        for i in 1:length(h.batches[b][e][t])
            name = h.batches[b][e][t][i]
            mu_step, sigma_step = update_likelihood!(h.bskills[b][name], e, likelihoods[t][i])
            mu_step_max = max(mu_step_max, mu_step)
            sigma_step_max = max(sigma_step_max, sigma_step)
        end
    end
    return (mu_step_max, sigma_step_max)
end

function _out_skills!(h::History, b::Int, forward::Bool)
    for name in keys(h.bskills[b])
        h._last_time[name] = h.btimes[b]
        if forward
            h._last_message[name] = forward_posterior(h.bskills[b][name])
        else
            h._last_message[name] = backward_posterior(h.bskills[b][name])
        end
    end
end
function within_priors(h::History, b::Int, e::Int, online::Bool=false)
    priors = Vector{Vector{Player}}()

    for t in 1:length(h.batches[b][e])
        push!(priors, Player[])
        for i in 1:length(h.batches[b][e][t])
            name = h.batches[b][e][t][i]
            
            # Use online estimate if in online mode, otherwise use full posterior
            if !online
                prior = posterior(h.bskills[b][name]) / likelihood(h.bskills[b][name], e)
            else
                prior = h.bskills[b][name].online
            end

            # Get player parameters (beta, gamma)
            if haskey(h.priors, name)
                beta = h.priors[name].beta
                gamma = h.priors[name].gamma
            else
                beta = h.beta
                gamma = h.gamma
            end

            push!(priors[end], Player(prior, beta, gamma))
        end
    end
    return priors
end
function forward_propagation!(h::History)
    """
    Forward pass: propagate skill estimates from past to future.
    
    Processes games chronologically, updating beliefs about player skills
    as we move forward in time. Updates forward messages and likelihoods.
    
    Args:
        h: History object
    
    Returns:
        tuple: (max_mu_step, max_sigma_step) - maximum likelihood change
    """
    # Initialize default dictionaries
    h._last_message = DefaultDict{String,Gaussian}(Gaussian(h.mu, h.sigma))
    for (k,v) in h.priors
        h._last_message[k] = v.prior
    end
    h._last_time = Dict{String,Int}()

    mu_step_max = 0.0; sigma_step_max = 0.0
    for b in 1:h.b_until# b=1
        _in_skills!(h, b, true)
        for e in 1:length(h.batches[b])#e=1
            mu_step, sigma_step = _up_skills!(h, b, e)
            mu_step_max = max(mu_step_max, mu_step)
            sigma_step_max = max(sigma_step_max, sigma_step)
        end
        _out_skills!(h, b, true)
    end

    return (mu_step_max, sigma_step_max)
end

function backward_propagation!(h::History)
    """
    Backward pass: propagate skill information from future to past.
    
    Processes games in reverse chronological order, incorporating information
    from future games into past skill estimates. Updates backward messages.
    
    Args:
        h: History object
    
    Returns:
        tuple: (max_mu_step, max_sigma_step) - maximum likelihood change
    """
    # Initialize default dictionaries
    h._last_message = DefaultDict{String,Gaussian}(Gaussian(0.0, Inf))
    h._last_time = Dict{String,Int}()

    mu_step_max = 0.0; sigma_step_max = 0.0
    _out_skills!(h, h.b_until, false)
    for b in (h.b_until-1):-1:1
        _in_skills!(h, b, false)
        for e in 1:length(h.batches[b])
            mu_step, sigma_step = _up_skills!(h, b, e)
            mu_step_max = max(mu_step_max, mu_step)
            sigma_step_max = max(sigma_step_max, sigma_step)
        end
        _out_skills!(h, b, false)
    end

    h._last_message = nothing
    h._last_time = nothing

    return (mu_step_max, sigma_step_max)
end

function iteration!(h::History)
    """
    Perform one complete iteration: forward pass followed by backward pass.
    
    Args:
        h: History object to update
    
    Returns:
        tuple: (max_mu_step, max_sigma_step) - maximum likelihood change across both passes
    """
   mu_forward, sigma_forward = forward_propagation!(h)
   mu_backward, sigma_backward = backward_propagation!(h)
   return (max(mu_forward, mu_backward), max(sigma_forward, sigma_backward))
end

function convergence(h::History, iterations::Int=10, epsilon::Float64=0.00001, verbose::Bool=true)
    """
    Run iterative message passing until convergence.
    
    Performs forward and backward passes, iterating until convergence or maximum
    iterations reached. In online mode, processes batches sequentially.
    
    Args:
        h: History object
        iterations: Maximum number of iterations per batch (default: 10)
        epsilon: Convergence threshold for message updates (default: 1e-5)
        verbose: Print iteration progress (default: true)
    
    Returns:
        tuple: (final_step, num_iterations) - convergence metrics
    
    Example:
        ```julia
        h = History(composition=games, results=outcomes)
        step, iters = convergence(h, iterations=20, epsilon=1e-6, verbose=true)
        println("Converged in \$iters iterations with step \$step")
        ```
    """
    i = 0
    step = (Inf, Inf)
    
    # If not online mode, process all batches at once
    if !h.online
        while i < iterations && maximum(step) > epsilon
            verbose && print("Iteration = ", i)
            step = iteration!(h)
            i += 1
            verbose && println(", step = ", step)
        end
        return step, i
    end
    
    # Online mode: unveil batches one by one
    while h.b_until <= length(h.batches)
        i = 0
        step = (Inf, Inf)
        
        verbose && println("Batch = ", h.b_until)
        
        while i < iterations && maximum(step) > epsilon
            verbose && print("Iteration = ", i)
            step = iteration!(h)
            i += 1
            verbose && println(", step = ", step)
        end
        
        unveil_batch!(h)
    end

    return step, i
end

function convergence(h::History; iterations::Int=10, epsilon::Float64=0.00001, verbose::Bool=true)
    return convergence(h, iterations, epsilon, verbose)
end

function unveil_batch!(h::History)
    """
    Unveil the next batch for online processing.
    
    Increments the batch counter to include the next time step in processing.
    Used internally for online learning mode.
    
    Args:
        h: History object
    """
    if h.b_until <= length(h.batches)
        h.b_until += 1
    end
end

function learning_curves(h::History, who::Union{Vector{String}, Nothing}=nothing, online::Bool=false)
    """
    Extract learning curves (skill over time) for players.
    
    Returns the temporal trajectory of skill estimates for each player across
    all time points where they participated in games.
    
    Args:
        h: History object
        who: Vector of player names to extract (default: nothing, returns all players)
        online: Use online estimates instead of batch posteriors (default: false)
    
    Returns:
        Dict{String, Vector{Tuple{Int, Gaussian}}}: Maps player names to vectors of
            (time, skill) tuples
    
    Example:
        ```julia
        h = History(composition=games, results=outcomes, times=[1,2,3,4,5])
        convergence(h)
        
        # Get all players
        lc = learning_curves(h)
        
        # Get specific players
        lc = learning_curves(h, who=["Alice", "Bob"])
        
        # Get online estimates (for online mode)
        lc_online = learning_curves(h, online=true)
        
        for (time, skill) in lc["Alice"]
            println("Time \$time: μ=\$(skill.mu), σ=\$(skill.sigma)")
        end
        ```
    """
    res = Dict{String, Vector{Tuple{Int, Gaussian}}}()

    for b in eachindex(h.bskills)
        time = h.btimes[b]

        for (name, skill_data) in h.bskills[b]
            if isnothing(who) || name in who
                # Use online estimate if requested and available
                if h.online && online
                    skill = skill_data.online
                else
                    skill = posterior(skill_data)
                end
                t_p = (time, skill)

                if haskey(res, name)
                    push!(res[name], t_p)
                else
                    res[name] = [t_p]
                end
            end
        end
    end

    return res
end

function learning_curves(h::History; who::Union{Vector{String}, Nothing}=nothing, online::Bool=false)
    return learning_curves(h, who, online)
end

# Helper function to get posterior for a specific agent in a specific batch
function posterior(h::History, b::Int, name::String)
    return posterior(h.bskills[b][name])
end
function log_evidence(h::History)
    """
    Compute the log marginal likelihood of all observed game outcomes.
    
    The log evidence is the sum of log probabilities across all games given
    the current skill estimates. Higher values indicate better model fit.
    
    Args:
        h: History object (after convergence)
    
    Returns:
        float: Sum of log evidences across all games
    
    Example:
        ```julia
        h = History(composition=games, results=outcomes)
        convergence(h)
        log_ev = log_evidence(h)
        println("Log evidence: \$log_ev")
        ```
    """
    return sum(log(evidence) for bevidence in h.bevidence for evidence in bevidence if !isnothing(evidence))
end

function geometric_mean(h::History)
    """
    Compute the geometric mean of game outcome probabilities.
    
    Returns exp(log_evidence / num_games), which gives the average probability
    assigned to each observed outcome. Values close to 0.5 suggest poor predictions,
    while values closer to 1.0 indicate confident correct predictions.
    
    Args:
        h: History object (after convergence)
    
    Returns:
        float: Geometric mean of outcome probabilities (between 0 and 1)
    
    Example:
        ```julia
        h = History(composition=games, results=outcomes)
        convergence(h)
        gm = geometric_mean(h)
        println("Average prediction accuracy: \$gm")
        ```
    """
    unveil_size = sum(!isnothing(e) for bevidence in h.bevidence for e in bevidence)
    return exp(log_evidence(h) / unveil_size)
end

# Show method
function Base.show(io::IO, h::History)
    print(io, "History(Events=$(h.size))")
end

end # module

