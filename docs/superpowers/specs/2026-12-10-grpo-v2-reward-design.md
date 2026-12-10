# GRPO round 2: an answer-matching reward, a longer run, judged along the way

Status: approved by the owner 2026-12-10. Build in progress (`rl/reward2.py` not yet written at the time of this commit).
Builds on `docs/RL_CASE_STUDY.md` and `docs/superpowers/specs/2026-12-09-grpo-demo-design.md`.

## Why

Round 1 showed the loop works but the keyword reward was gamed: leakage fell to 14-16%, answers
were not better (judge: 23-46% of decided pairs vs v10; one seed copied the question's words,
59% overlap vs 34%). The owner wants (a) a better reward and (b) a longer run, judged at
several points, to see whether reward and real quality come apart over time. Goal for both:
the application story (understand and show it honestly) and, if it falls out, a better bot.

## Goals

- A reward that pays for **saying the facts a good answer contains**, and gives nothing for
  echoing the question or for saying the topic word.
- A **750-step run** (3x round 1) with checkpoints kept, so quality can be judged at several steps.
- The same honesty tools as round 1: a scrambled-reward control, the pairwise judge, v10-reseed noise.
- The round-1 keyword reward becomes a **free side metric**: if the new reward really improves
  answers, leakage may fall without being trained on. If it does not, that is informative too.

## Non-goals / anti-goals

- No deployment; v10 stays live. No change to `evals/topics.py` or gate thresholds.
- Not claiming a better bot unless the judge, not the reward, says so.
- Not training on the eval questions (143 balanced, 36 symptom) or on held-out reference pairs.

## The reward (my call; weights are the builder's to tune)

Each training question has a **reference answer** from the training corpora (`corpus_synth_qa`,
`corpus_synth_qa_extra`, `corpus_mech_qa`: about 13k pairs).

- **Answer match:** F1 between the reply's and the reference's content words, IDF-weighted so
  rare facts (parts, numbers, units, faults) count and common words ("check", "car") barely do.
  Words that appear in the question are removed from both sides first, so echoing earns zero.
  Light normalisation (lowercase, plurals); stop words dropped; numbers kept. Reward = 2 x F1.
- **Kept from round 1:** -1.0 for empty or under 10 words, -0.5 outside 15-150 words, -0.5 for
  >30% repeated 4-grams.
- **New anti-echo:** -0.5 if more than 60% of the reply's content words come from the question.
- Dropped from training: the keyword topic bonus and leak penalty.

Known weakness, stated up front: the model has studied these pairs in supervised training, so
the reward partly pays for **recalling memorised answers**. The test of whether that
generalises is the held-out set below. A reference-match reward cannot reward a correct answer
phrased with different words; that is a ceiling, not a bug.

## Data

- **Training pairs:** as above, **excluding** held-out (val) threads from
  `data/v7_mgonly/meta.json` (`val_threads`), the eval questions' threads and exact text.
  This also fixes a round-1 bug: the loader read `data/meta.json`, which has no `val_threads`,
  so 18 of its 5,275 training questions came from held-out threads. Eval sets were excluded
  correctly, so round-1 results stand; the case study gets a correction line.
- **Held-out reference set:** the 454 pairs in `corpus_synth_qa` for val threads, minus any that
  are eval questions. Never trained on, by SL or RL.

## Run plan

| run | steps | checkpoints | judged |
|---|---|---|---|
| `rl2_s0` (new reward) | 750 | every 150 | steps 150, 300, 450, 600, 750 vs v10 |
| `rl2_ctrl_s0` (scrambled reward) | 750 | every 150 | final only (and step 300 if time) |

All else as round 1: start from v10, G = 8, 4 questions per step, lr 1e-5, beta 0.04, KL leash
to the frozen v10 (the leash stays fixed to v10 throughout, not to the latest checkpoint).
Estimated 3-4 hours per run, about 2.5 hours of judging for the real run, about 10-11 hours in
all. Memory was the failure last time: Lightroom and other heavy apps should be closed, and the
queue runs under `caffeinate`.

## Measurement

Trained-on: the new reward. Independent of it, at each judged checkpoint (3 sampling seeds,
live settings):

- pairwise judge vs v10 on the 143 + 36 questions (indicative; kappa 0.29 for the 1-5 judge,
  82% agreement with the owner for the pairwise one on decided pairs)
- answer-match F1 on the held-out reference set (a metric, not trained on those questions)
- keyword leakage and own-topic rate (round-1 reward, now a side metric), question-word echo
  rate, length, distinct-words, val loss
- v10 reseeds and the control give the noise and no-signal baselines

Expected shape, to compare the outcome against: the reward and held-out F1 rise early then
flatten; the judge is flat or falls if the reward is still a proxy; the control stays near zero.

## Files

`rl/reward2.py` (reward, tested in `tests/test_rl_reward2.py`), `rl/grpo.py` gains
`--reward answer`, `--save-every`, and the loader fix; outputs in `checkpoints/rl2_*` and
`eval_runs/*rl2_*` (not committed). Round-1 `rl/reward.py` is unchanged and stays the default.

## Left to the builder

IDF source and stop-word list; the F1 weight; whether the length band should scale with the
reference's length; sampling the 454-pair held-out check (about 100 questions, G = 2 every 50 steps).
