# GRPO demo on MG-GPT: design

Status: approved 2026-12-09 and built. Results: `docs/RL_CASE_STUDY.md`. Built as designed, except the
held-out evaluation used all 143 + 36 questions at the live bot's sampling settings.

## Intent and why

The owner is applying for roles close to model training, many of which use reinforcement
learning (RL) rather than supervised learning. MG-GPT so far is supervised only: next-word
prediction on general English, then on MG forum text and Q&A. The judge only grades after
training; it never changes the model.

Goal: **understand and show the RL loop**, for job applications. The deliverable is a small,
readable GRPO (Group Relative Policy Optimisation) loop in plain PyTorch on the existing GPT,
plus an honest before/after write-up. Understanding every line matters more than the result.

## Goals

- A from-scratch GRPO loop the owner can read end to end (~150-250 lines, no RL library).
- One narrow, checkable behaviour improved: **stay on topic, and reply cleanly**.
- Evidence that separates "the reward went up" from "the replies got better": the model is
  trained on one measure and checked on measures it never saw.
- Comparison against run-to-run noise (the repo's existing seed-spread idea), plus a control
  run with a scrambled reward, so a real effect can be told from wobble.
- A short write-up (`docs/RL_CASE_STUDY.md`) in the style of `docs/EVAL_CASE_STUDY.md`.

## Non-goals

- Deploying anything. The live bot stays v10 / Lambda v23. No change to `lambda/`, `terraform/`.
- Teaching the model MG facts. RL sharpens behaviour; it cannot add knowledge.
- Beating v10 on the AI judge. A null or negative result is a valid, publishable outcome.
- A general RL framework (no config system, no abstract classes, no distributed anything).

## Anti-goals (a failure even if it "works")

- Claiming an improvement from a single run.
- Training on the held-out eval questions, or on the judge's score.
- Editing the frozen gate lexicon (`evals/topics.py`) or gate thresholds.
- A reward the model can max by saying almost nothing, unless we are deliberately showing it
  as a labelled reward-hacking example.

## How the loop works (what the code does)

1. Pick a batch of training questions. Prompt = `USER: {q}\nASSISTANT:` (the training format).
2. For each question, sample **G = 8** replies from the current model (temperature 1.0, top-k 50).
3. Score each reply with the reward function.
4. Advantage of each reply = (its reward - group mean) / group std. Better than its siblings
   gets pushed up, worse gets pushed down.
5. Loss = -advantage x log-probability of the reply's tokens, plus **beta x KL** against a
   frozen copy of v10 (the "leash" that stops it drifting into gibberish).
6. One optimiser step, repeat for ~200-300 steps, log reward / KL / reply length each step.

## Constraints

- Local run on the Mac (MPS). 51M model, ~120 new tokens, G = 8. Speed is untested; the
  existing `GPT.generate()` is batch-1 with no KV cache, so the loop needs its own batched
  sampler (inside the RL script; `model/gpt.py` is not edited).
- Corpus is scraped forum text: the PII step is unchanged and checkpoints are not published.
- Project scope rules (CLAUDE.md): a function where a function will do; proportionate.

## Approaches considered

1. **Hand-written GRPO in plain PyTorch (chosen).** Matches the from-scratch spirit; owner
   understands every line; fits the interview story. Costs: we write batched sampling and
   log-prob code ourselves.
2. TRL library. Less code, but needs HF-format conversion and hides the loop. Rejected.
3. DPO on existing judge pairs. Cheap, but offline preference tuning, not the RL loop. Rejected.

The owner picked 1 on 2026-12-09.

## The reward (my proposal; exact numbers are the builder's to tune, and the owner's to veto)

Per reply, with `topic` = the question's own topic and the **strict** word list from
`evals/lexicon_check.py` (it fixes the gate list's known misfires; the gate list is untouched):

- **On topic:** +0.5 if the reply mentions the question's own topic.
- **No leaking:** -0.5 for each *other* topic the reply mentions.
- **Clean:** -1.0 if empty or under 10 words; -0.5 if outside a 15-150 word band; -0.5 if more
  than 30% of its 4-grams are repeats.

Both the on-topic bonus and the length band exist because "say as little as possible" would
otherwise be the easy way to a high score.

## Data

- **Training questions:** the `USER:` lines from the training corpora
  (`data/corpus_synth_qa*`, `data/corpus_mech_qa`), labelled with the strict-list
  `primary_topic`; unlabelled or tied ones are dropped. Known limitation: the model saw these
  questions in supervised training, so it may partly recite remembered answers. Documented, not fixed.
- **Held-out evaluation (never trained on):** `data/eval/balanced_questions.jsonl` (143) and
  `symptom_questions.jsonl` (36).

## Measurement

Reward and training-set leakage are the *trained-on* numbers. The *independent* checks, run on
the held-out sets with the existing tooling:

- Leakage on the held-out sets (`evals/topic_report`, strict list via `lexicon_check`).
- AI judge, pairwise vs v10 (`evals/pairwise_judge.py`); indicative only, since Qwen's kappa
  against hand scores was 0.29.
- Owner hand scores, if the remaining ones are finished.
- Drift checks: val loss, empty-reply rate, mean length, distinct-n-gram diversity.
- Noise: 3 RL seeds from v10, compared against the existing v10 / seedB / seedC spread
  (`evals/seed_spread.py`).
- Control: the same loop with the reward **shuffled across replies**. If the controls move the
  numbers as much as the real run, the real run proved nothing.
- Reward-hacking watch: read a sample of top-reward replies by eye and quote what we find.

## Files (new; README project-structure tree and CHANGELOG updated when it ships)

- `rl/reward.py`: reward function (pure, unit-tested in `tests/test_rl_reward.py`).
- `rl/grpo.py`: the loop; flags for seed, steps, G, beta, `--shuffle-reward` for the control.
- `rl/README` is not needed; `docs/RL_CASE_STUDY.md` carries the explanation.
- Outputs under `checkpoints/rl_*` and `eval_runs/rl_*` (not committed).

## Left to the builder (my calls, marked as such)

- Learning rate, beta, steps, batch size: start near lr 1e-5, beta 0.04, 200-300 steps; tune
  on a short pilot so the KL stays small and reward rises.
- Starting checkpoint: the v10 weights that are live (`checkpoints/v10_mech/ckpt_best.pt`),
  to be confirmed against Lambda v23's weights before the run.
- Whether sampling needs a hand-rolled KV cache; only if a pilot shows it is too slow.

## Risks

- Reward hacking (expected, and part of the story).
- A null result because the model is small. We report it as such.
- Speed on MPS: if too slow, shrink G or max length before anything else.
- Training questions overlap the supervised data (see Data).
