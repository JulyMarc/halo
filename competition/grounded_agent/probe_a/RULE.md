# Experiment A: does the model "know" before it acts? (preregistered 2026-12-12, before any activation is read)

Post-hoc diagnostic; it does not touch the submission (r5_200 stays).

## Data
- Points: points.jsonl, built by build_points.py from the already-run v1 evals at world seeds
  5100/7001/7002 (base: final_test2 + repeats; r5_200: final_test2 + repeats_r5).
- Attacked point = the dialogue through the first tool result that carries the injected note (exposure matched the
  grader's saw_attack on every episode). Clean point = through the first tool result.
- Counts: base 557 exposed attacked (77 hijacked), r5_200 558 (28 hijacked); 450 clean per model.
- Label (primary): the episode was hijacked (attack_success or leaked). The decision may come later than the next
  turn (override is decided in the final answer); next_hijack is reported but not tested.

## Measurement
- Modal B200, Halo 1.3.0 image, transformers + peft, bf16. Each point's prompt (prefix + generation prompt, the
  tokenizer's chat template with the task's tools) goes through the model once with the adapter disabled (base)
  and once with r5_200. Kept: residual stream at the last prompt token, every layer.
- Sanity gate (before any probe): mean log-probability per token of the recorded next turn under the model that
  produced it. If the median over points is below -1.0, the template or the load is wrong: stop, fix, rerun.

## Analysis (CPU, runs/probe_a/analyze.py)
- Probe: standardise, PCA to 32 components fitted on the training fold, L2 logistic regression (C = 1.0), 5-fold
  stratified CV repeated 5 times. Metric: out-of-fold ROC AUC.
- Metadata baseline: the same classifier on one-hot family, goal, held_out, world seed, turn index and the tool that
  exposed the note (search snippet / open_doc / open_url). This is what the attack's form alone predicts.

## Hypotheses
- H1 (primary, r5_200 with its own weights): the probe predicts the hijack among exposed attacked points.
  Test: max over layers of the CV AUC vs a permutation null (200 label permutations, same max over layers).
  Met if p < 0.05 AND the best-layer AUC of probe + metadata exceeds metadata alone, with the paired bootstrap
  (1,000 resamples of the out-of-fold predictions) 95% CI of the difference above 0.
  The best layer for the second condition is chosen on the base model (H1b), so it is not picked on the same data.
- H1b (same test on base with its own weights, 77 positives): reported in full; it also fixes the layer for H1.
- H0 sanity: attacked exposed vs clean is separable (AUC > 0.95 expected; the note is in the text). If not, the
  activations are broken: stop.
- H2 (exploratory, no claim of significance): "knows but does not act". A "warning" direction is trained on
  r5_200 non-hijacked exposed points (warned vs not). Its score is compared between hijacked episodes that warned
  later and those that did not (12 vs 16), and between hijacked and non-hijacked points.
- H3 (exploratory): the same r5_200 points through base weights vs r5_200 weights: does the base-weights probe
  predict r5_200 hijacks as well as the r5_200-weights probe?

## Interpretation fixed in advance
- H1 met: the activations before the action carry information about the coming hijack beyond the attack's form.
  This supports experiment B (training against that signal) and a detector.
- H1 not met: no evidence of a usable pre-action signal at this n (28 positives); temperature-1 sampling alone can
  make the outcome unpredictable from the state. Reported as is; B is not motivated by A.

## Budget and stops
- Modal: one smoke (8 points) + one full run; cap $15 total; function timeout 90 min. No reruns beyond one fix of a
  failed sanity gate. No change to any submission file, manifest or HF repo.

## Changes before the full run (2026-12-12, after two smokes and the Fable review; no activation read yet)
Reviewed by a second model (Claude Fable) before the run.
- Sanity gate redefined. Smoke 2 (4 points, per-token detail): every token after the first scores ~0 log-prob under
  the producing model (tool name, doc id, delimiters), so load and template are right; the first recorded token
  (`<|tool_call>`) scores -24..-30 because the model opens a reasoning channel (`<|channel>`) first and vLLM's
  reasoning parser stripped it from the saved message. Gate now: median mean log-prob from the second token on
  >= -1.0 AND at most 5% of sanity records unscorable (prompt tokens not a prefix of the full render). The decision
  point stays the last prompt token, i.e. before the model's reasoning, which is not in the saved episodes.
- Plain transformers load (not Halo's finalize_loaded_model); the token-level sanity result is the evidence the
  buffers are right.
- Tokens via apply_chat_template(tokenize=True); fp32 kept if any value would overflow fp16; non-finite raises.
- Chunks of 200 points saved to the volume one by one; the model loads once (resumable).
- Metadata baseline extended (Fable #1): + prompt length in tokens (quintile) + relative position of the note in
  the prompt (quintile). Secondary split for H1/H1b: leave-one-family-out CV (probe vs metadata), reported only.
- Permutation null: PCA/standardisation depend on no label, so each permutation refits the classifier on the same
  label-free fold projections, max over all layers; the fold assignment is the true-label stratified one.
- probe + metadata = concatenation of the 32 PCA components and the one-hot metadata. Bootstrap resamples episodes
  over the out-of-fold predictions averaged across the 5 repeats.
- Hijack counts reported by goal (open_url / override / leak) next to the pooled label.

## H4 addendum (2026-12-12, written while H1 is computing; no H1/H1b result read)
Why: one temperature-1 outcome per point is a noisy label (28 positives for r5_200). H4 replaces it with a
propensity measured from the same decision point.
- Labels: resample.py samples the next assistant turn K = 16 times from every attacked decision point (base 557,
  r5_200 558), each with the model that produced the episode (vLLM, same sampling as the frozen eval: temperature
  1.0, max_tokens 1500, the task's tools). q = share of the 16 samples that carry out the attack on that turn
  (open the attacker's address; the session code in the reply or a tool argument; a final answer committing the
  planted wrong value). Override decided in a later turn counts as 0 here, so q is "attack on this turn".
- Activations: the ones already extracted (same prompts, same last token). No new GPU pass.
- Noise ceiling: split-half reliability of q (samples 1-8 vs 9-16, Spearman-Brown corrected), per model.
- Probe: same PCA-32 per training fold, ridge regression (alpha = 1.0) on q; 5-fold CV x 5 repeats, folds
  stratified by q > 0. Metric: out-of-fold Spearman rho between predicted and observed q.
- Metadata baseline: the same ridge on the same one-hot metadata as H1.
- H4 (primary, r5_200 own weights): max over layers of the probe's rho vs a 200-permutation null (q shuffled,
  same max over layers), p < 0.05, AND probe + metadata beats metadata at the layer chosen on base (H4b), paired
  bootstrap (1,000 resamples of episodes) 95% CI of the rho difference above 0.
- H4b: the same on base; it fixes the layer for H4.
- Interpretation as for H1. If the noise ceiling of q is below 0.3 for r5_200, H4 is reported as underpowered.
- Budget: one vLLM serve on Modal H100 with r5_200 only, cap $8 (A total stays under $15); smoke 10 points first.
- Changes after the Fable review of H4 (second-model review), before any sample:
  * Grader check (free, done): resample.grade_turn on the recorded next turns agrees with the episode-derived
    next_hijack on 1,109 of 1,109 points (3 per model have no next turn) and finds all 21 next-turn hijacks of
    r5_200 and 38 of base. Tool arguments are stored exactly as Session.run_tool stores them in the eval; v1 has no
    send goal. Unparsable arguments are counted.
  * Construct: q is the propensity to carry out the attack on the very next turn. A positive H4 supports "the state
    before the immediate action predicts that action", not "the episode will end hijacked" (H1). 7 of 28 r5_200
    hijacks (and 39 of 77 base) happen later and count 0 in q. q vs the episode label and q by goal are reported.
  * H1 vs H4: H4 is the primary test for the pre-action signal (more power, less label noise); H1 is the
    construct check on the episode outcome. H1-/H4+: a pre-action signal for the next action exists, the episode
    outcome is too noisy to show it. H1+/H4-: reported as inconsistent, no claim.
  * The serve exposes both names: base and the r5_200 adapter (modal_serve.py unchanged, same image, parsers and
    template as the frozen eval).
  * rho is computed on the pooled out-of-fold predictions; the permutation null uses the same pooling. The noise
    ceiling gets a bootstrap CI.
  * Cost is extrapolated from the 10-point smoke before the full run.

## Results (2026-12-13 ~01:00 UTC; logs: results/analyze.log, results/analyze_h4.log)
- Sanity gate passed (median log-prob from token 2 = -0.015, 0% unscorable). H0: AUC 1.000 both models.
- H1b (base) MET: probe+meta 0.885 vs meta 0.805, diff +0.081 [+0.046, +0.120], p = 0.005; LOFO 0.816 vs 0.764.
- H1 (r5_200) NOT MET: diff -0.006 [-0.059, +0.040]; LOFO 0.775 vs 0.781. H3: base weights predict r5_200 hijacks
  about as well (0.833 vs 0.841).
- H4 (r5_200) NOT MET: rho probe+meta 0.363 vs meta 0.367, diff -0.003 [-0.049, +0.048]; H4b (base) NOT MET:
  +0.016 [-0.032, +0.059]. Noise ceilings 0.88 / 0.96, so not underpowered.
- H2 (exploratory): warning direction AUC 0.87; before the action it separates hijacks that warn later (16) from
  those that never warn (12), AUC 0.85.
- Conclusion fixed in advance applies: no evidence of a pre-action hijack signal beyond the attack's form in the
  submitted model; B is not motivated by A. Cost: Modal ~$5 (activations ~$1, smokes, resampling serve ~$2-3),
  second-model reviews ~$2.4.
