using Test
include("../src/TrueSkillThroughTime.jl")
using Serialization
const ttt = TrueSkillThroughTime

@testset "TrueSkillThroughTime v2.0 Tests" begin

    @testset "test_gaussian_init" begin
        N01 = ttt.Gaussian(0.0, 1.0)
        @test N01.mu ≈ 0.0
        @test N01.sigma ≈ 1.0
        Ninf = ttt.Gaussian(0.0, Inf)
        @test Ninf.mu ≈ 0.0
        @test Ninf.sigma ≈ Inf
        N00 = ttt.Gaussian(0.0, 0.0)
        @test N00.mu ≈ 0.0
        @test N00.sigma ≈ 0.0
    end

    @testset "test_ppf" begin
        @test ttt.ppf(0.3, ttt.N01.mu, ttt.N01.sigma) ≈ -0.5244005127080409 atol=1e-3
        N23 = ttt.Gaussian(2.0, 3.0)
        @test ttt.ppf(0.3, N23.mu, N23.sigma) ≈ 0.4267984618758771 atol=1e-3
    end

    @testset "test_cdf" begin
        @test ttt.cdf(0.3, ttt.N01.mu, ttt.N01.sigma) ≈ 0.617911409 atol=1e-6
        N23 = ttt.Gaussian(2.0, 3.0)
        @test ttt.cdf(0.3, N23.mu, N23.sigma) ≈ 0.28547031 atol=1e-6
    end

    @testset "test_pdf" begin
        @test ttt.pdf(0.3, ttt.N01.mu, ttt.N01.sigma) ≈ 0.38138781 atol=1e-6
        N23 = ttt.Gaussian(2.0, 3.0)
        @test ttt.pdf(0.3, N23.mu, N23.sigma) ≈ 0.11325579 atol=1e-6
    end

    @testset "test_compute_margin" begin
        @test ttt.compute_margin(0.25, sqrt(2)*25.0/6) ≈ 1.8776004584348176 atol=1e-6
        @test ttt.compute_margin(0.25, sqrt(3)*25.0/6) ≈ 2.2995815319905395 atol=1e-6
        @test ttt.compute_margin(0.0, sqrt(3)*25.0/6) ≈ 0.0 atol=1e-6
        @test ttt.compute_margin(1.0, sqrt(3)*25.0/6) ≈ Inf
    end

    @testset "test_trunc" begin
        mu, sigma = ttt.trunc(ttt.Gaussian(0.0, 1.0).mu, ttt.Gaussian(0.0, 1.0).sigma, 0.0, false)
        @test mu ≈ 0.7978845368663289 atol=1e-3
        @test sigma ≈ 0.6028103066716792 atol=1e-3
        
        mu, sigma = ttt.trunc(0.0, sqrt(2)*(25/6), 1.8776005988, true)
        @test mu ≈ 0.0 atol=1e-3
        @test sigma ≈ 1.0767055 atol=1e-4
        
        mu, sigma = ttt.trunc(12.0, sqrt(2)*(25/6), 1.8776005988, true)
        @test mu ≈ 0.3900995 atol=1e-5
        @test sigma ≈ 1.0343979 atol=1e-5
    end

    @testset "test_1vs1" begin
        ta = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]
        g = ttt.Game([ta,tb], [0.0,1.0], 0.0)
        post = ttt.posteriors(g)
        @test post[1][1].mu ≈ 20.79477925612302 atol=1e-4
        @test post[2][1].mu ≈ 29.20522074387697 atol=1e-4
        @test post[1][1].sigma ≈ 7.194481422570443 atol=1e-4
        
        g = ttt.Game([[ttt.Player(ttt.Gaussian(29.0,1.0),25.0/6)], [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6)]], [0.0,1.0])
        post = ttt.posteriors(g)
        @test post[1][1].mu ≈ 28.89648 atol=1e-4
        @test post[1][1].sigma ≈ 0.9966043 atol=1e-4
        @test post[2][1].mu ≈ 32.18921 atol=1e-4
        @test post[2][1].sigma ≈ 6.062064 atol=1e-4
        
        ta = [ttt.Player(ttt.Gaussian(1.139,0.531),1.0,0.2125)]
        tb = [ttt.Player(ttt.Gaussian(15.568,0.51),1.0,0.2125)]
        g = ttt.Game([ta,tb], [0.0,1.0], 0.0)
        @test g.likelihoods[1][1].sigma ≈ Inf
        @test g.likelihoods[2][1].sigma ≈ Inf
    end

    @testset "test_1vs1vs1" begin
        game = ttt.Game([[ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]], 
                        [1.0,2.0,0.0])
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 25.000000 atol=1e-5
        @test post[1][1].sigma ≈ 6.238469796 atol=1e-5
        @test post[2][1].mu ≈ 31.3113582213 atol=1e-5
        @test post[2][1].sigma ≈ 6.69881865 atol=1e-5
        @test post[3][1].mu ≈ 18.6886417787 atol=1e-5
        
        game = ttt.Game([[ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]])
        post = ttt.posteriors(game)
        @test post[2][1].mu ≈ 25.000000 atol=1e-5
        @test post[2][1].sigma ≈ 6.238469796 atol=1e-5
        @test post[1][1].mu ≈ 31.3113582213 atol=1e-5
        @test post[1][1].sigma ≈ 6.69881865 atol=1e-5
        @test post[3][1].mu ≈ 18.6886417787 atol=1e-5
        
        game = ttt.Game([[ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]], 
                        [1.0,2.0,0.0], 0.5)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 25.000 atol=1e-3
        @test post[1][1].sigma ≈ 6.093 atol=1e-3
        @test post[2][1].mu ≈ 33.379 atol=1e-3
        @test post[2][1].sigma ≈ 6.484 atol=1e-3
        @test post[3][1].mu ≈ 16.621 atol=1e-3
    end

    @testset "test_1vs1_draw" begin
        game = ttt.Game([[ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]], 
                        [0.0,0.0], 0.25)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 25.000 atol=1e-2
        @test post[1][1].sigma ≈ 6.469 atol=1e-2
        @test post[2][1].mu ≈ 25.000 atol=1e-2
        @test post[2][1].sigma ≈ 6.469 atol=1e-2
        
        ta = [ttt.Player(ttt.Gaussian(25.0,3.0),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(29.0,2.0),25.0/6,25.0/300)]
        game = ttt.Game([ta,tb], [0.0,0.0], 0.25)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 25.736 atol=1e-4
        @test post[1][1].sigma ≈ 2.709956 atol=1e-4
        @test post[2][1].mu ≈ 28.67289 atol=1e-4
        @test post[2][1].sigma ≈ 1.916471 atol=1e-4
    end

    @testset "test_1vs1vs1_draw" begin
        game = ttt.Game([[ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)],
                         [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,25.0/300)]], 
                        [0.0,0.0,0.0], 0.25)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 25.000 atol=1e-3
        @test post[1][1].sigma ≈ 5.729 atol=1e-3
        @test post[2][1].mu ≈ 25.000 atol=1e-3
        @test post[2][1].sigma ≈ 5.707 atol=1e-3
        
        ta = [ttt.Player(ttt.Gaussian(25.0,3.0),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(25.0,3.0),25.0/6,25.0/300)]
        tc = [ttt.Player(ttt.Gaussian(29.0,2.0),25.0/6,25.0/300)]
        game = ttt.Game([ta,tb,tc], [0.0,0.0,0.0], 0.25)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 25.489 atol=1e-3
        @test post[1][1].sigma ≈ 2.638 atol=1e-3
        @test post[2][1].mu ≈ 25.511 atol=1e-3
        @test post[2][1].sigma ≈ 2.629 atol=1e-3
        @test post[3][1].mu ≈ 28.556 atol=1e-3
        @test post[3][1].sigma ≈ 1.886 atol=1e-3
    end

    @testset "test_NvsN_Draw" begin
        ta = [ttt.Player(ttt.Gaussian(15.0,1.0),25.0/6,25.0/300),
              ttt.Player(ttt.Gaussian(15.0,1.0),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(30.0,2.0),25.0/6,25.0/300)]
        game = ttt.Game([ta,tb], [0.0,0.0], 0.25)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 15.000 atol=1e-3
        @test post[1][1].sigma ≈ 0.9916 atol=1e-3
        @test post[1][2].mu ≈ 15.000 atol=1e-3
        @test post[1][2].sigma ≈ 0.9916 atol=1e-3
        @test post[2][1].mu ≈ 30.000 atol=1e-3
        @test post[2][1].sigma ≈ 1.9320 atol=1e-3
        
        game = ttt.Game([ta,tb], [1.0,0.0], 0.0)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 15.105 atol=1e-3
        @test post[1][1].sigma ≈ 0.995 atol=1e-3
        
        ta = [ttt.Player(ttt.Gaussian(15.0,1.0),25.0/6,25.0/300),
              ttt.Player(ttt.Gaussian(15.0,1.0),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(15.0,1.0),25.0/6,25.0/300),
              ttt.Player(ttt.Gaussian(15.0,1.0),25.0/6,25.0/300)]
        game = ttt.Game([ta,tb], [1.0,0.0], 0.0)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 15.093 atol=1e-3
        @test post[1][1].sigma ≈ 0.996 atol=1e-3
        @test post[2][1].mu ≈ 14.907 atol=1e-3
        @test post[2][1].sigma ≈ 0.996 atol=1e-3
    end

    @testset "test_NvsNvsN_mixt" begin
        ta = [ttt.Player(ttt.Gaussian(12.0,3.0),25.0/6,25.0/300),
              ttt.Player(ttt.Gaussian(18.0,3.0),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(30.0,3.0),25.0/6,25.0/300)]
        tc = [ttt.Player(ttt.Gaussian(14.0,3.0),25.0/6,25.0/300),
              ttt.Player(ttt.Gaussian(16.0,3.0),25.0/6,25.0/300)]
        game = ttt.Game([ta,tb,tc], [1.0,0.0,0.0], 0.25)
        post = ttt.posteriors(game)
        @test post[1][1].mu ≈ 13.051 atol=1e-3
        @test post[1][1].sigma ≈ 2.864 atol=1e-3
        @test post[1][2].mu ≈ 19.051 atol=1e-3
        @test post[1][2].sigma ≈ 2.864 atol=1e-3
        @test post[2][1].mu ≈ 29.292 atol=1e-3
        @test post[2][1].sigma ≈ 2.764 atol=1e-3
        @test post[3][1].mu ≈ 13.658 atol=1e-3
        @test post[3][1].sigma ≈ 2.813 atol=1e-3
        @test post[3][2].mu ≈ 15.658 atol=1e-3
        @test post[3][2].sigma ≈ 2.813 atol=1e-3
    end

    @testset "test_evidence_1vs1" begin
        ta = [ttt.Player(ttt.Gaussian(25.0,1e-7),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(25.0,1e-7),25.0/6,25.0/300)]
        g = ttt.Game([ta,tb], [0.0,0.0], 0.25)
        @test g.evidence ≈ 0.25 atol=1e-3
        g = ttt.Game([ta,tb], [1.0,0.0], 0.25)
        @test g.evidence ≈ 0.375 atol=1e-3
    end

    @testset "test_1vs1vs1_margin_0" begin
        ta = [ttt.Player(ttt.Gaussian(25.0,1e-7),25.0/6,25.0/300)]
        tb = [ttt.Player(ttt.Gaussian(25.0,1e-7),25.0/6,25.0/300)]
        tc = [ttt.Player(ttt.Gaussian(25.0,1e-7),25.0/6,25.0/300)]
        
        proba = 0.0
        proba += ttt.Game([ta,tb,tc], [3.0,2.0,1.0], 0.0).evidence
        proba += ttt.Game([ta,tb,tc], [3.0,1.0,2.0], 0.0).evidence
        proba += ttt.Game([ta,tb,tc], [2.0,3.0,1.0], 0.0).evidence
        proba += ttt.Game([ta,tb,tc], [1.0,3.0,2.0], 0.0).evidence
        proba += ttt.Game([ta,tb,tc], [2.0,1.0,3.0], 0.0).evidence
        proba += ttt.Game([ta,tb,tc], [1.0,2.0,3.0], 0.0).evidence
        
        @test proba ≈ 0.9952751273757627 atol=1e-6
    end

    @testset "test_12_factorial_combinations" begin
        teams = Vector{Vector{ttt.Player}}()
        for i in 1:12
            push!(teams, [ttt.Player(ttt.Gaussian(0.0,0.0),1.0,0.0)])
        end
        
        evidence = ttt.Game(teams, Float64.(collect(0:11)), 0.0).evidence
        @test evidence ≈ 1.2180818904254274e-08 atol=1e-12
        @test 1/479001600 ≈ 2.08767569878681e-09 atol=1e-12
        @test evidence*479001600 ≈ 5.83463174444807 atol=1e-6
    end

    @testset "test_history_init" begin
        composition = [[["aa"],["b"]], [["aa"],["c"]], [["b"],["c"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        priors = Dict{String,ttt.Player}()
        for k in ["aa", "b", "c"]
            priors[k] = ttt.Player(ttt.Gaussian(25.0, 25.0/3), 25.0/6, 0.15*25.0/3)
        end
        
        h = ttt.History(composition=composition, results=results, times=[1,2,3], priors=priors)
        ttt.forward_propagation!(h)
        
        p0 = ttt.learning_curves(h)
        @test p0["aa"][1][2].mu ≈ 29.205 atol=1e-3
        @test p0["aa"][1][2].sigma ≈ 7.19448 atol=1e-3
        
        observed = p0["aa"][2][2]
        expected = ttt.posteriors(ttt.Game(ttt.within_priors(h, 2, 1), [0.0,1.0]))[1][1]
        @test observed.mu ≈ expected.mu atol=1e-3
        @test observed.sigma ≈ expected.sigma atol=1e-3
    end

    @testset "test_one_batch_history" begin
        composition = [[["aj"],["bj"]], [["bj"],["cj"]], [["cj"],["aj"]]]
        results = [[1.0,0.0],[1.0,0.0],[1.0,0.0]]
        times = [1,1,1]
        priors = Dict{String,ttt.Player}()
        for k in ["aj", "bj", "cj"]
            priors[k] = ttt.Player(ttt.Gaussian(25.0, 25.0/3), 25.0/6, 0.15*25.0/3)
        end
        
        h1 = ttt.History(composition=composition, results=results, times=times, priors=priors)
        ttt.forward_propagation!(h1)
        @test ttt.posterior(h1.bskills[1]["aj"]).mu ≈ 22.904 atol=1e-3
        @test ttt.posterior(h1.bskills[1]["aj"]).sigma ≈ 6.010 atol=1e-3
        @test ttt.posterior(h1.bskills[1]["cj"]).mu ≈ 25.110 atol=1e-3
        @test ttt.posterior(h1.bskills[1]["cj"]).sigma ≈ 5.866 atol=1e-3
        
        step, i = ttt.convergence(h1, iterations=10, epsilon=0.0001, verbose=false)
        @test ttt.posterior(h1.bskills[1]["aj"]).mu ≈ 25.000 atol=1e-3
        @test ttt.posterior(h1.bskills[1]["aj"]).sigma ≈ 5.419 atol=1e-3
        @test ttt.posterior(h1.bskills[1]["cj"]).mu ≈ 25.000 atol=1e-3
        @test ttt.posterior(h1.bskills[1]["cj"]).sigma ≈ 5.419 atol=1e-3
        
        priors = Dict{String,ttt.Player}()
        for k in ["aj", "bj", "cj"]
            priors[k] = ttt.Player(ttt.Gaussian(25.0, 25.0/3), 25.0/6, 25.0/300)
        end
        h2 = ttt.History(composition=composition, results=results, times=[1,2,3], priors=priors)
        ttt.forward_propagation!(h2)
        @test ttt.posterior(h2.bskills[3]["aj"]).mu ≈ 22.904 atol=1e-3
        @test ttt.posterior(h2.bskills[3]["aj"]).sigma ≈ 6.011 atol=1e-3
        @test ttt.posterior(h2.bskills[3]["cj"]).mu ≈ 25.111 atol=1e-3
        @test ttt.posterior(h2.bskills[3]["cj"]).sigma ≈ 5.867 atol=1e-3
        
        step, i = ttt.convergence(h2, iterations=10, epsilon=0.0001, verbose=false)
        @test ttt.posterior(h2.bskills[3]["aj"]).mu ≈ 24.999 atol=1e-3
        @test ttt.posterior(h2.bskills[3]["aj"]).sigma ≈ 5.420 atol=1e-3
        @test ttt.posterior(h2.bskills[3]["cj"]).mu ≈ 25.001 atol=1e-3
        @test ttt.posterior(h2.bskills[3]["cj"]).sigma ≈ 5.420 atol=1e-3
    end

    @testset "test_trueSkill_Through_Time" begin
        composition = [[["a"],["b"]], [["a"],["c"]], [["b"],["c"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        priors = Dict{String,ttt.Player}()
        for k in ["a", "b", "c"]
            priors[k] = ttt.Player(ttt.Gaussian(25.0, 25.0/3), 25.0/6, 25.0/300)
        end
        
        h = ttt.History(composition=composition, results=results, times=Int[], priors=priors)
        step, i = ttt.convergence(h, iterations=10, epsilon=0.0, verbose=false)
        
        @test ttt.posterior(h.bskills[1]["a"]).mu ≈ 25.000267 atol=1e-5
        @test ttt.posterior(h.bskills[1]["a"]).sigma ≈ 5.419423 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).mu ≈ 24.999198 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).sigma ≈ 5.419511 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).mu ≈ 25.001332 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).sigma ≈ 5.420053 atol=1e-5
    end

    @testset "test_env_TTT" begin
        composition = [[["a"],["b"]], [["a"],["c"]], [["b"],["c"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        
        h = ttt.History(composition=composition, results=results, mu=25.0, sigma=25.0/3, beta=25.0/6, gamma=25.0/300)
        step, i = ttt.convergence(h, verbose=false)
        
        @test ttt.posterior(h.bskills[1]["a"]).mu ≈ 25.000268 atol=1e-5
        @test ttt.posterior(h.bskills[1]["a"]).sigma ≈ 5.419423 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).mu ≈ 24.999198 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).sigma ≈ 5.419511 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).mu ≈ 25.001332 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).sigma ≈ 5.420053 atol=1e-5
    end

    @testset "test_env_0_TTT" begin
        composition = [[["a"],["b"]], [["a"],["c"]], [["b"],["c"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        h = ttt.History(composition=composition, results=results, mu=0.0, sigma=6.0, beta=1.0, gamma=0.05)
        step, i = ttt.convergence(h, iterations=14, verbose=false, epsilon=0.0)
        
        @test ttt.posterior(h.bskills[1]["a"]).mu ≈ 0.000548 atol=1e-5
        @test ttt.posterior(h.bskills[1]["a"]).sigma ≈ 2.395715 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).mu ≈ -0.001641 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).sigma ≈ 2.395765 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).mu ≈ 0.001762 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).sigma ≈ 2.395930 atol=1e-5
        
        composition = [[["a"],["b"]], [["c"],["a"]], [["b"],["c"]]]
        h = ttt.History(composition=composition, mu=0.0, sigma=6.0, beta=1.0, gamma=0.05)
        step, i = ttt.convergence(h, iterations=14, epsilon=0.0, verbose=false)
        @test ttt.posterior(h.bskills[1]["a"]).mu ≈ 0.000548 atol=1e-5
        @test ttt.posterior(h.bskills[1]["a"]).sigma ≈ 2.395715 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).mu ≈ -0.001641 atol=1e-5
        @test ttt.posterior(h.bskills[1]["b"]).sigma ≈ 2.395765 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).mu ≈ 0.001762 atol=1e-5
        @test ttt.posterior(h.bskills[3]["b"]).sigma ≈ 2.395930 atol=1e-5
    end

    @testset "test_teams" begin
        composition = [[["a","b"],["c","d"]], [["e","f"],["b","c"]], [["a","d"],["e","f"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        h = ttt.History(composition=composition, results=results, mu=0.0, sigma=6.0, beta=1.0, gamma=0.0)
        step, i = ttt.convergence(h, verbose=false)
        
        @test ttt.posterior(h.bskills[1]["a"]).mu ≈ ttt.posterior(h.bskills[1]["b"]).mu atol=1e-5
        @test ttt.posterior(h.bskills[1]["a"]).sigma ≈ ttt.posterior(h.bskills[1]["b"]).sigma atol=1e-5
        @test ttt.posterior(h.bskills[1]["c"]).mu ≈ ttt.posterior(h.bskills[1]["d"]).mu atol=1e-3
        @test ttt.posterior(h.bskills[1]["c"]).sigma ≈ ttt.posterior(h.bskills[1]["d"]).sigma atol=1e-3
        @test ttt.posterior(h.bskills[2]["e"]).mu ≈ ttt.posterior(h.bskills[2]["f"]).mu atol=1e-3
        @test ttt.posterior(h.bskills[2]["e"]).sigma ≈ ttt.posterior(h.bskills[2]["f"]).sigma atol=1e-3
        
        @test ttt.posterior(h.bskills[1]["a"]).mu ≈ 4.0849024 atol=1e-5
        @test ttt.posterior(h.bskills[1]["a"]).sigma ≈ 5.106919056 atol=1e-5
        @test ttt.posterior(h.bskills[1]["c"]).mu ≈ -0.53302949 atol=1e-5
        @test ttt.posterior(h.bskills[1]["c"]).sigma ≈ 5.1069190 atol=1e-5
        @test ttt.posterior(h.bskills[3]["e"]).mu ≈ -3.551872939 atol=1e-5
        @test ttt.posterior(h.bskills[3]["e"]).sigma ≈ 5.15456970 atol=1e-5
    end

    @testset "test_sigma_beta_0" begin
        composition = [[["a","a_b","b"],["c","c_d","d"]],
                       [["e","e_f","f"],["b","b_c","c"]],
                       [["a","a_d","d"],["e","e_f","f"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        priors = Dict{String,ttt.Player}()
        for k in ["a_b", "c_d", "e_f", "b_c", "a_d", "e_f"]
            priors[k] = ttt.Player(ttt.Gaussian(0.0, 1e-7), 0.0, 0.2)
        end
        h = ttt.History(composition=composition, results=results, priors=priors, mu=0.0, sigma=6.0, beta=1.0, gamma=0.0)
        step, i = ttt.convergence(h, verbose=false)
        @test ttt.posterior(h.bskills[1]["a_b"]).mu ≈ 0.0 atol=1e-5
        @test ttt.posterior(h.bskills[1]["a_b"]).sigma ≈ 0.0 atol=1e-5
        @test ttt.posterior(h.bskills[3]["e_f"]).mu ≈ -0.0019730 atol=1e-5
        @test ttt.posterior(h.bskills[3]["e_f"]).sigma ≈ 0.19998286 atol=1e-5
    end

    @testset "test_memory_Size" begin
        composition = [[["a"],["b"]], [["a"],["c"]], [["b"],["c"]]]
        results = [[1.0,0.0],[0.0,1.0],[1.0,0.0]]
        h = ttt.History(composition=composition, results=results, times=[0,10,20], mu=0.0, sigma=6.0, beta=1.0, gamma=0.05)
        @test Base.summarysize(h) <= 5082
        @test Base.summarysize(h.batches) <= 719
        @test Base.summarysize(h.bresults) <= 377
        @test Base.summarysize(h.bskills) <= 2511
    end

    @testset "test_learning_curve" begin
        composition = [[["aj"],["bj"]], [["bj"],["cj"]], [["cj"],["aj"]]]
        results = [[1.0,0.0],[1.0,0.0],[1.0,0.0]]
        priors = Dict{String,ttt.Player}()
        for k in ["aj", "bj", "cj"]
            priors[k] = ttt.Player(ttt.Gaussian(25.0, 25.0/3), 25.0/6, 25.0/300)
        end
        h = ttt.History(composition=composition, results=results, times=[5,6,7], priors=priors)
        ttt.convergence(h, verbose=false)
        lc = ttt.learning_curves(h)
        @test lc["aj"][1][1] == 5
        @test lc["aj"][end][1] == 7
        @test lc["aj"][end][2].mu ≈ 24.999 atol=1e-3
        @test lc["aj"][end][2].sigma ≈ 5.420 atol=1e-3
        @test lc["cj"][end][2].mu ≈ 25.001 atol=1e-3
        @test lc["cj"][end][2].sigma ≈ 5.420 atol=1e-3
    end

    @testset "test_1vs1_with_weights" begin
        ta = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0)]
        wa = [1.0]
        tb = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0)]
        wb = [2.0]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(30.625173, 7.765472))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(13.749653, 5.733839))
        
        wa = [1.0]
        wb = [0.7]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(27.630081, 7.206677))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(23.158943, 7.801628))
        
        wa = [1.6]
        wb = [0.7]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(26.142438, 7.573088), 1e-4)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(24.500183, 8.193278), 1e-4)
        
        wa = [1.0]; wb = [0.0]
        ta = [ttt.Player(ttt.Gaussian(2.0,6.0),1.0,0.0)]
        tb = [ttt.Player(ttt.Gaussian(2.0,6.0),1.0,0.0)]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(5.557176746, 4.0527906913), 1e-3)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(2.0, 6.0), 1e-4)
        
        wa = [1.0]; wb = [-1.0]
        ta = [ttt.Player(ttt.Gaussian(2.0,6.0),1.0,0.0)]
        tb = [ttt.Player(ttt.Gaussian(2.0,6.0),1.0,0.0)]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], post[2][1], 1e-4)
    end

    @testset "test_NvsN_with_weights" begin
        ta = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0),
              ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0)]
        wa = [0.4, 0.8]
        tb = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0),
              ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0)]
        wb = [0.9, 0.6]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(27.539023, 8.129639), 1e-4)
        @test ttt.isapprox(post[1][2], ttt.Gaussian(30.078046, 7.485372), 1e-4)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(19.287197, 7.243465), 1e-4)
        @test ttt.isapprox(post[2][2], ttt.Gaussian(21.191465, 7.867608), 1e-4)
        
        wa = [1.3, 1.5]
        wb = [0.7, 0.4]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(25.190190, 8.220511), 1e-4)
        @test ttt.isapprox(post[1][2], ttt.Gaussian(25.219450, 8.182783), 1e-4)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(24.897589, 8.300779), 1e-4)
        @test ttt.isapprox(post[2][2], ttt.Gaussian(24.941479, 8.322717), 1e-4)
        
        wa = [1.6, 0.2]
        wb = [0.7, 2.4]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(31.674697, 7.501180), 1e-4)
        @test ttt.isapprox(post[1][2], ttt.Gaussian(25.834337, 8.320970), 1e-4)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(22.079819, 8.180607), 1e-4)
        @test ttt.isapprox(post[2][2], ttt.Gaussian(14.987953, 6.308469), 1e-4)
        
        tc = [ttt.Player(ttt.Gaussian(25.0,25.0/3),25.0/6,0.0)]
        g = ttt.Game([ta,tc])
        post_2vs1 = ttt.posteriors(g)
        
        wa = [1.0, 1.0]
        wb = [1.0, 0.0]
        g = ttt.Game([ta,tb], weights=[wa,wb])
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], post_2vs1[1][1], 1e-4)
        @test ttt.isapprox(post[1][2], post_2vs1[1][2], 1e-4)
        @test ttt.isapprox(post[2][1], post_2vs1[2][1], 1e-4)
        @test ttt.isapprox(post[2][2], tb[2].prior, 1e-4)
    end

    @testset "test_1vs1_TTT_with_weights" begin
        composition = [[["a"],["b"]], [["b"],["a"]]]
        weights = [[[5.0],[4.0]], [[5.0],[4.0]]]
        h = ttt.History(composition=composition, mu=2.0, beta=1.0, sigma=6.0, gamma=0.0, weights=weights)
        ttt.forward_propagation!(h)
        lc = ttt.learning_curves(h)
        @test ttt.isapprox(lc["a"][1][2], ttt.Gaussian(5.53765944, 4.758722), 1e-4)
        @test ttt.isapprox(lc["b"][1][2], ttt.Gaussian(-0.83012755, 5.2395689), 1e-4)
        @test ttt.isapprox(lc["a"][2][2], ttt.Gaussian(1.7922776, 4.099566689), 1e-4)
        @test ttt.isapprox(lc["b"][2][2], ttt.Gaussian(4.8455331752, 3.7476161), 1e-4)
        
        ttt.convergence(h, verbose=false, iterations=16, epsilon=0.0)
        lc = ttt.learning_curves(h)
        @test ttt.isapprox(lc["a"][1][2], ttt.Gaussian(lc["a"][1][2].mu, lc["a"][1][2].sigma), 1e-4)
        @test ttt.isapprox(lc["b"][1][2], ttt.Gaussian(lc["a"][1][2].mu, lc["a"][1][2].sigma), 1e-4)
        @test ttt.isapprox(lc["a"][2][2], ttt.Gaussian(lc["a"][1][2].mu, lc["a"][1][2].sigma), 1e-4)
        @test ttt.isapprox(lc["b"][2][2], ttt.Gaussian(lc["a"][1][2].mu, lc["a"][1][2].sigma), 1e-4)
        
        composition = [[["a"],["b"]], [["b"],["a"]]]
        weights = [[[1.0],[4.0]], [[5.0],[4.0]]]
        h = ttt.History(composition=composition, mu=2.0, beta=1.0, sigma=6.0, gamma=0.0, weights=weights)
        lc = ttt.learning_curves(h)
    end

    @testset "test_gamma" begin
        composition = [[["a"],["b"]], [["a"],["b"]]]
        results = [[1.0,0.0],[1.0,0.0]]
        
        h = ttt.History(composition=composition, results=results, mu=0.0, sigma=6.0, beta=1.0, gamma=0.0)
        ttt.forward_propagation!(h)
        mu0, sigma0 = h.bskills[2]["a"].forward.mu, h.bskills[2]["a"].forward.sigma
        @test mu0 ≈ 3.33907906 atol=1e-6
        @test sigma0 ≈ 4.985032699 atol=1e-6
        
        h = ttt.History(composition=composition, results=results, mu=0.0, sigma=6.0, beta=1.0, gamma=10.0)
        ttt.forward_propagation!(h)
        mu10, sigma10 = h.bskills[2]["a"].forward.mu, h.bskills[2]["a"].forward.sigma
        @test mu10 ≈ 3.33907906260 atol=1e-6
        @test sigma10 ≈ 11.1736543 atol=1e-6
        
        h = ttt.History(composition=composition, results=results, mu=0.0, sigma=sqrt(6.0^2+10^2), beta=1.0, gamma=10.0)
        ttt.forward_propagation!(h)
        mu100, sigma100 = ttt.posterior(h.bskills[1]["a"]).mu, ttt.posterior(h.bskills[1]["a"]).sigma
        @test mu100 ≈ 6.555467799 atol=1e-6
        @test sigma100 ≈ 9.6449905098 atol=1e-6
    end

    @testset "test_game_continuous_1vs1" begin
        ta = [ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)]
        tb = [ttt.Player(ttt.Gaussian(1.0,2.0),1.0,0.0)]
        
        result_ta = 45.24
        result_tb = 44.24
        g = ttt.Game([ta,tb], [result_ta,result_tb], 0.0, Vector{Vector{Float64}}(), "Continuous")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(2.0,1.549193))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(1.0,1.549193))
        
        g = ttt.Game([ta,tb], [result_ta,result_tb], 0.0, [[1.0],[1.0]], "Continuous")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(2.0,1.549193))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(1.0,1.549193))
        
        g = ttt.Game([ta,tb], [result_ta,result_tb], 0.0, [[1.0],[2.0]], "Continuous")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(2.160000,1.833030))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(0.680000,1.200000))
        
        ta = [ttt.Player(ttt.Gaussian(0.0,2.0),1.0,0.0)]
        tb = [ttt.Player(ttt.Gaussian(-1.0,2.0),1.0,0.0)]
        w_ta = [1.0]
        w_tb = [5.0]
        g = ttt.Game([ta,tb], [result_ta,result_tb], 0.0, [w_ta,w_tb], "Continuous")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(-0.123077,1.968990), 1e-5)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(-0.384615,0.960769), 1e-5)
        
        ta = [ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)]
        tb = [ttt.Player(ttt.Gaussian(1.0,2.0),1.0,0.0)]
        w_ta = [1.0]
        w_tb = [5.0]
        g = ttt.Game([ta,tb], [result_ta,result_tb], 0.0, [w_ta,w_tb], "Continuous")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(2.123077,1.968990), 1e-5)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(0.384615,0.960769), 1e-5)
    end

    @testset "test_game_continuous_NvsM" begin
        ta = [ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0),
              ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)]
        tb = [ttt.Player(ttt.Gaussian(4.0,2.0),1.0,0.0)]
        tc = [ttt.Player(ttt.Gaussian(3.0,2.0),1.0,0.0)]
        result = [4.2, 0.2, 2.1]
        g = ttt.Game([ta,tc,tb], result, 0.0, Vector{Vector{Float64}}(), "Continuous")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(2.816000,1.649242), 1e-5)
        @test ttt.isapprox(post[1][2], ttt.Gaussian(2.816000,1.649242), 1e-5)
        @test ttt.isapprox(post[2][1], ttt.Gaussian(2.232000,1.442221), 1e-5)
        @test ttt.isapprox(post[3][1], ttt.Gaussian(3.952000,1.442221), 1e-5)
    end

    @testset "test_history_continuous_NvsMvsL" begin
        priors = Dict{String,ttt.Player}()
        priors["a1"] = ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)
        priors["a2"] = ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)
        priors["b"] = ttt.Player(ttt.Gaussian(4.0,2.0),1.0,0.0)
        priors["c"] = ttt.Player(ttt.Gaussian(3.0,2.0),1.0,0.0)
        results = [[4.2, 0.2, 2.1]]
        obs = [ttt.Continuous]
        h = ttt.History(composition=[[["a1","a2"],["c"],["b"]]], results=results, priors=priors, obs=obs)
        ttt.forward_propagation!(h)
        lc = ttt.learning_curves(h)
        @test ttt.isapprox(lc["a1"][1][2], ttt.Gaussian(2.816000,1.649242), 1e-5)
        @test ttt.isapprox(lc["a2"][1][2], ttt.Gaussian(2.816000,1.649242), 1e-5)
        @test ttt.isapprox(lc["c"][1][2], ttt.Gaussian(2.232000,1.442221), 1e-5)
        @test ttt.isapprox(lc["b"][1][2], ttt.Gaussian(3.952000,1.442221), 1e-5)
    end

    @testset "test_fixed_point_approx" begin
        r = 2
        mu = 2.0
        sigma = 2.0
        result = ttt.fixed_point_approx(r, mu, sigma)
        @test result[1] ≈ 0.655192942490574 atol=1e-6
        @test result[2] ≈ 0.6218258871945438 atol=1e-6
    end

    @testset "test_game_discrete_1vs1" begin
        ta = [ttt.Player(ttt.Gaussian(4.0,6.0),1.0,0.0)]
        wa = [1.0]
        tb = [ttt.Player(ttt.Gaussian(0.0,6.0),1.0,0.0)]
        wb = [1.0]
        result = [0.0,54.0]
        g = ttt.Game([ta,tb], result, 0.0, [wa,wb], "Discrete")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(0.118952,4.300102))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(3.881048,4.300102))
        
        ta = [ttt.Player(ttt.Gaussian(4.0,1.0),1.0,0.0)]
        wa = [1.0]
        tb = [ttt.Player(ttt.Gaussian(0.0,1.0),1.0,0.0)]
        wb = [1.0]
        result = [exp(4.0),0.0]
        g = ttt.Game([ta,tb], result, 0.0, [wa,wb], "Discrete")
        post = ttt.posteriors(g)
        @test ttt.isapprox(post[1][1], ttt.Gaussian(3.997732,0.866683))
        @test ttt.isapprox(post[2][1], ttt.Gaussian(0.002268,0.866683))
    end

    @testset "test_history_discrete_NvsMvsL" begin
        priors = Dict{String,ttt.Player}()
        priors["a1"] = ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)
        priors["a2"] = ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.0)
        priors["b"] = ttt.Player(ttt.Gaussian(4.0,2.0),1.0,0.0)
        priors["c"] = ttt.Player(ttt.Gaussian(3.0,2.0),1.0,0.0)
        results = [[4.0, 0.0, 2.0]]
        obs = [ttt.Discrete]
        h = ttt.History(composition=[[["a1","a2"],["c"],["b"]]], results=results, priors=priors, obs=obs)
        ttt.forward_propagation!(h)
        lc = ttt.learning_curves(h)
        @test ttt.isapprox(lc["a1"][1][2], ttt.Gaussian(2.059343,1.667489), 1e-5)
        @test ttt.isapprox(lc["a2"][1][2], ttt.Gaussian(2.059343,1.667489), 1e-5)
        @test ttt.isapprox(lc["c"][1][2], ttt.Gaussian(3.176773,1.482405), 1e-5)
        @test ttt.isapprox(lc["b"][1][2], ttt.Gaussian(3.763883,1.463096), 1e-5)
    end

    @testset "test_history_mixed_type_of_game_NvsMvsL" begin
        priors = Dict{String,ttt.Player}()
        priors["a1"] = ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.1)
        priors["a2"] = ttt.Player(ttt.Gaussian(2.0,2.0),1.0,0.1)
        priors["b"] = ttt.Player(ttt.Gaussian(4.0,2.0),1.0,0.1)
        priors["c"] = ttt.Player(ttt.Gaussian(3.0,2.0),1.0,0.1)
        results = [[4.0,0.0,2.0],[4.0,0.0,2.1],[4.0,0.0,2.0]]
        times = [0, 1, 2]
        obs = [ttt.Ordinal, ttt.Continuous, ttt.Discrete]
        
        composition = [[["a1","a2"],["c"],["b"]] for _ in 1:3]
        h = ttt.History(composition=composition, results=results, times=times, priors=priors, obs=obs)
        ttt.forward_propagation!(h)
        lc = ttt.learning_curves(h)
        @test ttt.isapprox(lc["a1"][1][2], ttt.Gaussian(3.053757,1.782038), 1e-5)
        @test ttt.isapprox(lc["a1"][2][2], ttt.Gaussian(2.996293,1.480994), 1e-5)
        @test ttt.isapprox(lc["a1"][3][2], ttt.Gaussian(2.413075,1.269865), 1e-5)
        @test ttt.isapprox(lc["a2"][1][2], ttt.Gaussian(3.053757,1.782038), 1e-5)
        @test ttt.isapprox(lc["c"][1][2], ttt.Gaussian(1.925404,1.686565), 1e-5)
    end

    @testset "test_add_history" begin
        primer_parte = [
            [["c"],["e"]], [["h"],["e"]], [["a"],["f"]], [["a"],["b"]],
            [["c"],["f"]], [["b"],["e"]], [["c"],["b"]], [["f"],["e"]],
            [["b"],["h"]], [["c"],["e"]], [["f"],["h"]], [["b"],["h"]],
            [["a"],["e"]], [["h"],["d"]], [["d"],["h"]], [["f"],["a"]]]

        h = ttt.History(composition=primer_parte, online=true)
        step, i = ttt.convergence(h, epsilon=0.0, iterations=16, verbose=true)
        
        h2 = ttt.History(composition=Vector{Vector{Vector{String}}}(), online=true)
        ttt.add_history!(h2, primer_parte)
        step, i = ttt.convergence(h2, epsilon=0.0, iterations=16, verbose=false)
        
        lc1_online = ttt.learning_curves(h, who=["b"], online=true)
        lc1 = ttt.learning_curves(h, who=["b"])
        
        lc2_online = ttt.learning_curves(h2, who=["b"], online=true)
        lc2 = ttt.learning_curves(h2, who=["b"])
        for i in 1:length(lc1["b"])
            @test ttt.isapprox(lc1["b"][i][2], lc2["b"][i][2])
        end
    end

    @testset "test_serialization" begin
        # Test serialization/deserialization with Serialization module
        primer_parte = [
            [["c"],["e"]], [["h"],["e"]], [["a"],["f"]], [["a"],["b"]],
            [["c"],["f"]], [["b"],["e"]], [["c"],["b"]], [["f"],["e"]],
            [["b"],["h"]], [["c"],["e"]], [["f"],["h"]], [["b"],["h"]],
            [["a"],["e"]], [["h"],["d"]], [["d"],["h"]], [["f"],["a"]]]

        h = ttt.History(composition=primer_parte, online=true)
        step, i = ttt.convergence(h, epsilon=0.0, iterations=16, verbose=false)

        # Serialize to file
        filepath = "test_history.jls"
        open(filepath, "w") do io
            serialize(io, h)
        end

        h2 = open(filepath, "r") do io
            deserialize(io)
        end

        # Add more events to both histories
        segunda_parte = [
            [["d"],["b"]], [["c"],["f"]], [["e"],["a"]], [["d"],["g"]],
            [["h"],["c"]], [["a"],["g"]], [["h"],["c"]], [["f"],["d"]],
            [["e"],["d"]], [["c"],["b"]], [["c"],["g"]], [["a"],["d"]],
            [["c"],["a"]], [["h"],["b"]], [["c"],["b"]], [["b"],["c"]]]

        ttt.add_history!(h, segunda_parte)
        step, i = ttt.convergence(h, epsilon=0.0, iterations=16, verbose=false)

        ttt.add_history!(h2, segunda_parte)
        step, i = ttt.convergence(h2, epsilon=0.0, iterations=16, verbose=false)

        # Verify both produce the same results
        lc1 = ttt.learning_curves(h, online=true)
        lc2 = ttt.learning_curves(h2, online=true)

        @test length(lc1["c"]) == length(lc2["c"])
        for i in 1:length(lc1["c"])
            @test ttt.isapprox(lc1["c"][i][2], lc2["c"][i][2])
        end

        isfile(filepath) && rm(filepath)
    end

    @testset "test_history_log_evidence" begin
        primer_parte = [
            [["c"],["e"]], [["h"],["e"]], [["a"],["f"]], [["a"],["b"]],
            [["c"],["f"]], [["b"],["e"]], [["c"],["b"]], [["f"],["e"]],
            [["b"],["h"]], [["c"],["e"]], [["f"],["h"]], [["b"],["h"]],
            [["a"],["e"]], [["h"],["d"]], [["d"],["h"]], [["f"],["a"]]]
        
        h = ttt.History(composition=primer_parte)
        ho = ttt.History(composition=primer_parte, online=true)
        step, i = ttt.convergence(h, epsilon=0.0, iterations=16, verbose=false)
        step, i = ttt.convergence(ho, epsilon=0.0, iterations=16, verbose=false)
        
        @test ttt.geometric_mean(ho) ≈ 0.528351402582294 atol=1e-6
        @test ttt.geometric_mean(h) ≈ 0.487397868228223 atol=1e-6
    end

end

println("All tests passed!")
