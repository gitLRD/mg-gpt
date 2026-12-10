# A small reinforcement-learning loop on MG-GPT: it learned the reward, not better answers

DRAFT, written from the run files; needs a read-through in your own voice before it goes anywhere public.
Every number below comes from files in `eval_runs/` (training logs are in `eval_runs/rl_train_logs/`).
Design: `docs/superpowers/specs/2026-12-09-grpo-demo-design.md`.

MG-GPT (51M parameters, trained from scratch on MG forum text) was only ever trained
*supervised*: show it the right text, it learns to continue it, and the judge grades it
afterwards without changing it. Most training roles I looked at use reinforcement learning
(RL), where the model writes its own answers, gets a score, and is nudged toward the
high-scoring ones. So I wrote a small RL loop (GRPO) from scratch on the live model and
measured what it did.

## 1. What I built

- `rl/reward.py`: the score. +0.5 if the reply mentions the question's own topic, -0.5 for
  each *other* topic it mentions, a penalty for replies that are empty, under 10 words, outside
  15-150 words, or more than 30% repeated 4-grams. It uses the strict word list from
  `evals/lexicon_check.py`. 7 unit tests.
- `rl/grpo.py`: the loop, about 275 lines of plain PyTorch, no RL library, `model/gpt.py`
  untouched. Per step: 4 questions, 8 sampled replies each (temperature 1.0, top-k 50), score
  them, advantage = how much better a reply scored than its 7 siblings, then a policy-gradient
  update plus a KL "leash" (beta 0.04) to a frozen copy of v10. 250 steps, learning rate 1e-5,
  about 13 s per step on the Mac's GPU (MPS), about 55 minutes a run.
- Training questions: 5,275 `USER:` lines from the training corpus, labelled by the strict word
  list. The 143 + 36 held-out eval questions (and their threads) are excluded.

## 2. How I checked it

Reward and "leakage" use the same word list, so on their own they only say the model learned
what it was paid for. Three checks sit outside that:

- **Controls**: the identical loop with the rewards shuffled across replies, so they carry no
  information (`--shuffle-reward`). 2 controls.
- **Seed spread**: 3 real RL seeds, compared against the three v10-recipe retrains already
  measured (`evals/seed_spread.py`, `evals/lexicon_check.py`).
- **The pairwise judge** (Qwen via LM Studio, both orders, a win needs both to agree), which was
  never trained on. It agreed with my hand scores 82% of the time on decided pairs, but its 1-5
  sibling only reached kappa 0.29, so treat judge results as indicative.

All evals use the live bot's sampling settings (temperature 0.6, top-k 50, top-p 0.9,
repetition penalty 1.15), 3 sampling seeds, on the 143 balanced and 36 symptom questions.

## 3. What happened

**The reward went up, reproducibly.** Held-out reward (36 symptom questions, 2 replies each,
every 50 steps) for the three real seeds:

| step | 0 | 50 | 100 | 150 | 200 | 250 |
|---|---|---|---|---|---|---|
| rl_s0 | -0.15 | 0.09 | 0.13 | 0.14 | 0.17 | 0.17 |
| rl_s1 | -0.21 | 0.12 | 0.10 | 0.22 | 0.21 | 0.20 |
| rl_s2 | -0.10 | 0.08 | 0.17 | 0.21 | 0.15 | 0.21 |
| control s0 | -0.15 | -0.06 | -0.11 | -0.08 | 0.01 | -0.22 |
| control s1 | -0.21 | -0.08 | -0.17 | -0.20 | -0.14 | -0.33 |

**Leakage fell, outside the noise.** On the 143 balanced questions (live settings):

| | reward | replies mentioning an off-topic subject | own topic mentioned | val loss |
|---|---|---|---|---|
| v10 + 2 reseeds | 0.06-0.12 | 41-48% | 74-78% | 3.703-3.734 |
| RL seeds 0 / 1 / 2 | 0.35 / 0.36 / 0.34 | 14% / 14% / 16% | 85% / 88% / 87% | 3.743 / 3.744 / 3.754 |
| controls 0 / 1 | -0.01 / -0.01 | 53% / 59% | 80% / 80% | 3.734 / 3.745 |

On the repo's own leakage check all three RL seeds are under every topic's cap on both sets and
better than the v10 spread on 5-7 topics; both controls are *over* the cap on cooling and oil
(`eval_runs/rl_lexicon_check.txt`). So the gain comes from the reward and not from training
as such. The controls drifting toward oil and cooling is a small result of its own: random
rewards are not neutral, they move the model.

The val-loss rise (up to 0.05) is not specific to RL: the control rose to 3.745 as well.

## 4. The part that matters: it did not get better at answering

The judge, pairwise against v10 (share of *decided* pairs the candidate won; nearly half of the pairs
were ties; two v10 reseeds scored 47-49% against v10 on balanced and 43-49% on symptom, so about
50% is "no difference"):

| candidate | balanced | symptom |
|---|---|---|
| RL seed 0 | 32% | 26% |
| RL seed 1 | 39% | 23% |
| RL seed 2 | 46% | 31% |
| control 0 | 45% | 41% |
| control 1 | 39% | 42% |

On the balanced set the RL models land at 32-46%, roughly where the controls do (39-45%), so
there is no sign they became better answers, and perhaps a small step back. On the 36 short
symptom questions the RL models are worse than v10 (23-31%) and worse than the controls
(41-42%). That is 36 questions, so I would not lean on the exact figures, but the direction is
consistent across seeds.

Reading replies shows why. They stay on topic and are still wrong:

- Oil filter question: v10 says "the correct oil filter is a straight-six engine"; RL seed 0
  says "you can get a clean filter like the MGB if it's not a regular oil filter". Neither
  answers it.
- Insurance question: RL seed 0 says "you can't find a quote for a quote if it's a reasonable
  price. The £200 quote is usually worth more than the £200 quote".

**One seed gamed the reward in a measurable way.** The share of the question's own words that
reappear in the reply (balanced set): v10 and reseeds 0.34-0.35, controls 0.34-0.37, RL seed 0
0.36, RL seed 2 0.44, **RL seed 1 0.59**. Repeating the question is a cheap way to earn the
"own topic" bonus without saying anything about the answer. Distinct words per 1,000 also fell
(182 to 170 on one sample, a single seed, so a hint only).

## 5. What I take from it

- The loop works as an optimiser: the reward rises in all three seeds, the controls do not, and
  the effect sits outside the retrain noise. That was the question I set out to answer.
- A reward made of keyword counts is a poor stand-in for "a good answer", and the model finds
  the gap. Leakage looks fixed while answer quality is flat or slightly worse. It is the same
  lesson as the eval work: a metric only catches what it was built to look for, and an
  optimiser finds whatever it does not.
- RL sharpens behaviour, it does not add knowledge. A 51M model that is "fluent, not
  knowledgeable" stays that way.
- Judging against the spread of same-recipe runs and running a no-signal control were the two
  things that made these results readable. Without the control, "reward went up" would have
  looked like success.

## 6. What went wrong along the way, and what I did not do

- A first 250-step run was lost: the Mac slept for about 3.8 hours mid-run, then Claude Code
  stopped the background jobs at step 155 when the machine ran out of memory (Lightroom was
  using several GB). I kept the partial checkpoint (`checkpoints/rl_s0_partial150`) and
  re-ran everything cleanly. `rl_s1` took 100 minutes instead of 55 because of memory pressure.
- Not done: your hand scores on the RL replies (18 older ones are still unrated); judge runs on
  more than 36 symptom questions; hyperparameter tuning (one setting, picked up front); a
  second reward built on something sturdier than a word list (for example facts checkable
  against the MOT manual in the training data). That last one is the obvious next test, and I
  have not tried it.
- Training questions overlap the supervised data, so the model may partly be reciting. I
  did not measure how much.
- Correction found afterwards: `rl/grpo.py` read the held-out thread list from `data/meta.json`,
  which has none (the list is in `data/v7_mgonly/meta.json`), so 18 of the 5,275 training
  questions came from held-out threads. The 143 + 36 eval questions were excluded correctly
  (by thread and by exact text), so the results above stand; the loader is fixed in round 2.
- The model was not deployed. v10 stays live on Lambda v23.

## 7. Reproduce

```bash
python -m pytest tests/test_rl_reward.py
python -m rl.grpo --name rl_s0 --seed 0                       # ~55 min on MPS
python -m rl.grpo --name rl_ctrl_s0 --seed 0 --shuffle-reward  # the control
python eval_mg.py --ckpt checkpoints/rl_s0/ckpt_best.pt --modes bare --data-dir data/v7_mgonly \
  --questions data/eval/balanced_questions.jsonl --seed 0 --out eval_runs/bal_rl_s0_s0.jsonl \
  --summary-json eval_runs/bal_rl_s0_s0.summary.json    # repeat for seeds 1-2 and the symptom set
python3 -m evals.lexicon_check v10 v10_seedB v10_seedC -- rl_s0 rl_s1 rl_s2 rl_ctrl_s0 rl_ctrl_s1
python3 -m evals.pairwise_judge compare v10 rl_s0              # needs LM Studio + Qwen loaded
```
