# TrueSkillThroughTime v2: development plan

Branch `upgrade/score-points`.
Goal: add the observation models of Guo et al. (2012) "Score-based Bayesian Skill Learning" (Ordinal, Continuous, Discrete) while keeping the results of the original TrueSkill Through Time.
The same work is done in TrueSkillThroughTime.py, branch `upgrade/score-points`.

## Status

- `src/TrueSkillThroughTime.jl` is the v2 rewrite and replaces v0.1.4.
- `test/runtests.jl` holds the v2 tests (254 pass).
- `src/ttt-d.jl`, the untested TTT-D draft, was removed.
- Validation against v0.1.4 on the ATP data (447028 games, sigma = 1.6, gamma = 0.036, 2026-12-18):
  - with the same forgetting rule, the forward pass matches v0.1.4 up to 1e-6;
  - the only differences come from the cap on the forgetting, in 105 gaps longer than 15 years (reused ids such as `bf71` and `0000`);
  - the mean skill per decade and the peaks of Federer, Nadal and Djokovic match v0.1.4.

## To do

- [ ] Forgetting cap: the uncertainty after forgetting must not exceed the player's prior, `min(sqrt(msg.sigma^2 + elapsed*gamma^2), prior.sigma)`.
  Today `_in_skills!` caps only the added noise, at `1.67*h.sigma`.
  Apply the cap only in the forward pass: in the backward pass a message with no future games is N(0, Inf), and capping it would invent information.
  Use the prior of each player (`h.priors`), not `h.sigma`.
- [ ] The `History` constructor no longer runs the initial forward pass.
  `example/atp.jl` calls `learning_curves` before `convergence` and writes N(0, Inf).
  Decide whether the constructor runs the forward pass or the examples change.
- [ ] The defaults of `History` changed (sigma = 3, gamma = 0.15; v0.1.4 used 6 and 0.03): decide and document.
- [ ] `Gaussian` no longer rejects NaN, so a NaN propagates silently.
- [ ] The docstring of `Game` says "lower is better", but the code sorts the results in decreasing order (higher is better).
- [ ] Review the examples: `example/example.jl` loads the registered package and calls `forward_propagation!`, which v0.1.4 does not have.
- [ ] Add the ATP comparison against v0.1.4 as a reproducible experiment.
- [ ] Update `RELEASE.md` and the version in `Project.toml`.
- [ ] When merging into master, delete `TODO.md`, which points to this branch.
