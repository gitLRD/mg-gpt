# Evaluating a tiny from-scratch LLM: what the evals caught, and what they could not

Every number here comes from files in `eval_runs/`, and `CHANGELOG.md` has the history.

MG-GPT is a 51M-parameter GPT I trained from scratch on classic-MG forum text.
It's served live from a CPU-only AWS Lambda (https://mg-gpt.desforgeslabs.com).
`WRITEUP.md` covers how I built it. This note is about how I decided whether a
new version was better than the live one, and where that process broke.

## 1. What I was trying to catch

My own testing showed v7 loved fuel and nothing else: unrelated questions got
fuel talk back. Val loss couldn't see that, and neither could a 1-5 "does this
make sense" score from an LLM. So I measured it directly with a keyword list per
topic, and called the problem **topic leakage**: a topic showing up in replies
to questions about other topics. On a balanced question set the fuel hunch
didn't reproduce (5% of off-topic replies mention fuel). Cooling and oil looked
like the biggest leakers, but section 6 shows the oil part was mostly a flaw in
my word list.

## 2. What I built to measure it

- **Topic word list and intrusion rate** (`evals/topics.py`): nine topics. The
  intrusion rate of a topic is the share of replies to questions about other
  topics that mention it. The cap is 1.5x that topic's share of the questions,
  and a topic over its cap is leaking. The word list is crude, and I fixed it
  before I had any candidate data. Section 6 is about where it misfires.
- **Release gate** (`evals/release_gate.py`): I wrote the thresholds down before
  any candidate data existed. Leakage under the cap for every topic, at most 5%
  empty replies, val loss at most 0.05 worse than the live model, three seeds
  per version, and a judge check that is only "indicative" if the judge
  disagrees with me too much.
- **Checking the judge against me.** I scored 32 answers by hand. The 1-5 Qwen
  judge agreed with me at Cohen's kappa 0.29 and Haiku at 0.26 (my bar was 0.6).
  So the 1-5 judge isn't allowed to decide anything.
- **Pairwise judge** (`evals/pairwise_judge.py`): it's asked "which of these two
  is better" in both A/B orders. A win needs both orders to agree, otherwise
  it's a tie. On pairs where my hand scores differed, it agreed with me 82% of
  the time (33 of 40 decided pairs; 80 of 120 were ties). I fixed the 70% bar
  first. The first version of its prompt always answered "A", so I rewrote the
  prompt once, and `CHANGELOG.md` says so.

## 3. What the evals found

| Experiment | Result | Where |
|---|---|---|
| Leaky validation split (found earlier) | val loss 3.14 measured memory, not generalisation; fixed by splitting on thread | `WRITEUP.md` |
| 82M model instead of 51M | val 3.708 vs 3.703; leakage not fixed (3 topics over cap vs 2 on the gate's word list; 2 vs 1 on the stricter list of section 6) | `eval_runs/gate_*_mid82_vs_v7.txt` |
| v10: +5,088 grounded car-mechanics Q&A | leakage lower on the symptom set, answers not better (pairwise tie with v7) | `eval_runs/pairwise_*_v7_vs_v10.json` |
| v12: +1,408 topic-focused Q&A | worse: val 3.813; v10 beats it 127-91 and 48-23; electrical (balanced) and body (symptom) leak more, oil does not (section 6) | `eval_runs/gate_*_v12_vs_v10.txt` |
| v13: end-of-text tokens + answer-only loss | worse: v10 beats it 137-61 and 57-23 | `eval_runs/gate_*_v13_eot_vs_v10.txt` |

Common thread: more parameters did nothing. "Give it more text about the weak
topics" (v12 added oil, brakes, electrical and body) raised leakage of electrical
and body beyond the run-to-run range, did nothing for oil and brakes, and made
answers worse overall. I first read that as "the model says a topic more when it
sees more of it". The oil half of that story was my word list (section 6), so
the lesson is weaker than I first wrote it.

## 4. The control I should have run first: how noisy is one training run?

Every version above was a single training run. The three seeds in the gate only
change the sampling when the model generates, not the training. So I re-trained
v10 with a different seed, same data and same recipe:

| | v10 | v10, new seed |
|---|---|---|
| Val loss | 3.703 | 3.713 |
| Pairwise wins, balanced set | 113 | 109 (207 ties) |
| Pairwise wins, symptom set | 37 | 35 (36 ties) |
| Oil leakage vs cap, balanced (gate's word list) | 12% (under) | 16% vs 16% cap |
| Oil leakage vs cap, symptom (gate's word list) | 18% (over, cap 17%) | 20% (over) |
| Same two, without the word "seal(s)" (section 6) | 10% / 9% | 11% / 7% |

What I took from it:
- Answer quality and val loss mostly reproduce (section 5 adds a third seed).
  Gaps under about 0.03 val loss, or a pairwise split near 50/50, are noise.
- On the gate's word list, oil leakage sits on the cap and flips with the seed,
  so my earlier claim that v10 "fixed" leakage was inside the run-to-run noise.
  Section 6 finds the flip came from one ambiguous word, "seal(s)" (door and
  boot seals). Without it oil is 7-11% for both trainings, well under the cap.
  What I can honestly say is that v10 is no worse than v7 and may leak a little
  less.
- The decisions I made before this control (deploy v10, reject v12 and v13) hold
  up. v12 and v13 lost by margins far outside the noise. The v10-over-v7 call
  doesn't: it was a coin flip that happened to go the right way.

## 5. A third seed

| | v10 | seed B | seed C |
|---|---|---|---|
| Val loss | 3.703 | 3.713 | 3.734 |
| Pairwise vs v10 (balanced, decided pairs won) | - | 109 vs 113 | 108 vs 123 |
| Pairwise vs v10 (symptom) | - | 35 vs 37 | 32 vs 43 |
| Balanced leakage check (gate's word list) | pass | fail (oil 16% on a 16% cap) | pass |
| Symptom leakage check (gate's word list) | fail (oil, electrical) | fail (oil 20%) | fail (cooling 21%, oil 19%) |
| Balanced / symptom, stricter word list (section 6) | pass / pass | pass / pass | pass / fail (cooling 21%) |

- Same recipe, three trainings: val loss spans 0.03, and the pairwise judge calls
  every pair a near tie. Seed C is slightly behind v10 but within what B shows.
- On the gate's word list the balanced-set verdict flips between pass and fail
  depending on the seed, and the symptom set fails every time with oil among the
  failures. That "always oil" is mostly the word "seal(s)". On the stricter list
  v10 and seed B pass both sets, and seed C fails the symptom set on cooling
  alone (21% against a 17% cap, on 36 questions).
- So the gate's leakage check can't separate v10 from its own re-trains, topic
  by topic. It can catch big changes (v12, v13). On the stricter list no topic
  fails on every v10-recipe run, so I no longer claim a "persistent habit" for
  the v10 recipe.
- The rule I took from this: judge a candidate against the spread of several
  same-recipe seeds, not against one run of the live model.

### Measuring against the spread (`evals/seed_spread.py`)

The three v10-recipe trainings give a range for each number. A candidate only
gets flagged when it lands outside that range by more than a small margin (val
loss 0.01, 1-5 judge 0.05, leakage 2 points). The margin is there because three
runs understate the true noise. `release_gate.py` and its thresholds are
untouched. This is a second look, run after the gate.

| Candidate | Val loss | 1-5 judge (balanced) | Leakage outside the spread, balanced | Leakage outside the spread, symptom |
|---|---|---|---|---|
| v7 (previous live) | inside | worse (2.68 vs 2.74-2.83) | electrical worse | fuel, oil, body, gearbox, susp, price worse |
| v12 (topic rebalance) | worse (3.813) | inside | none | electrical better; body, gearbox worse |
| v13 (EOT + loss mask) | not comparable | worse (2.39) | body, gearbox worse | fuel, gearbox better; susp worse |
| 82M model | inside | inside | electrical, gearbox worse | electrical, oil worse; susp, price better |

How I read it:
- v12 and v13 are worse by more than the noise on several measures, as before.
- v7 sits outside the v10 spread on symptom-set leakage for six topics (five on
  the stricter list of section 6, where price drops out). So "the v10 recipe
  leaks less than v7" holds up against the noise better than I first thought.
  Two caveats: v7 is one training run, so I don't know its own spread, and
  answer quality (pairwise) is still a tie.
- This table uses the gate's word list. On the stricter list (section 6) the
  gearbox flags on the balanced set (v13, 82M) disappear, most likely because
  they came from the word "different".
- The 82M model is inside the spread on val loss and the judge. Size still does
  nothing.
- Several single-topic flags sit on 1-3 point gaps with about 100 questions
  behind them. Read a flag as "look closer", not as a verdict.

## 6. A flaw in my word list (the oil leak was mostly door seals)

When I sat down to write up which topics leaked most, I listed the words that
actually produced the hits. I should have done that before freezing the list.
Several of them are ordinary English in a car-forum reply, not topic talk.
`evals/lexicon_check.py` re-scores every run with those words removed and prints
both lists side by side (`eval_runs/lexicon_sensitivity.txt`).

| Topic | Gate's word | What it mostly matched | Leakage, gate list -> stricter (avg of 7 runs): balanced / symptom |
|---|---|---|---|
| oil | seal, seals | door, boot and caliper seals | 13.9% -> 9.3% / 19.8% -> 9.7% |
| gearbox | `diff\w*` | "different", "difficult", "difference" (50, 10 and 6 hits on the balanced set, four runs pooled; a real "diff" or "differential" is kept) | 10.8% -> 5.6% / 7.7% -> 6.7% |
| electrical | points | "mounting points", "failure points": 219 of 229 two-word matches; one was "contact points", the real ignition kind | 9.4% -> 4.0% / 14.6% -> 7.3% |
| price | worth | "worth checking", "worth considering" (6 examples read) | 8.8% -> 4.9% / 2.1% -> 1.2% |
| brakes | master cylinder | often the clutch's master cylinder (6 examples read) | 5.2% -> 2.6% / 9.5% -> 5.4% |

The evidence is strong for the first three (I counted them) and weak for the
last two (I only read a handful of examples). I left the borderline words alone
(body, floor, cost, value, handling, head gasket), so the stricter list isn't
clean either. Treat it as a second opinion, not a corrected list. I haven't
changed `evals/topics.py` or the gate's thresholds.

Topics over their cap, gate's list -> stricter list:

| Run | Balanced | Symptom |
|---|---|---|
| v7 | oil -> none | oil, body -> body |
| v10 | none -> none | electrical, oil -> none |
| v10 seed B | oil -> none | oil -> none |
| v10 seed C | none -> none | cooling, oil -> cooling |
| v12 | oil -> none | oil, body -> body |
| v13 | body -> body | cooling, oil -> cooling |
| 82M | none -> none | cooling, electrical, oil -> cooling, electrical |

What survives and what doesn't:
- **Oil as "the leaker" doesn't survive.** It was over its cap in all seven
  symptom-set runs on the gate's list and in none on the stricter list (7-14%
  against a 17% cap).
- **Cooling (v10 seed C, v13, 82M), body (v7, v12, v13) and electrical (82M)
  stay over their caps on both lists**, at 17-21% against a 15-19% cap. That's
  1-3 points over, and the symptom set has only 36 questions. Body still
  contains "body" and "floor", so I wouldn't lean on it.
- **v12 "raised oil leakage" doesn't survive** (9.6% -> 10.2% balanced, 9.4% ->
  9.4% symptom, inside the v10 retrains' 7-11%). Its electrical and body flags do.
- **v7 against the v10 spread mostly survives.** On the symptom set v7 is still
  outside the spread for fuel, oil, body, gearbox and susp (price drops out).
  The oil gap is small (12.5% against 7.3-9.4%). One side effect: removing the
  noise tightens the spread, so the stricter list also adds a flag (v12
  electrical, balanced: 6% against 2-3%).
- **Every run's average leakage across the nine topics falls by 2-3 points**
  (v10 balanced 8.2% -> 6.2%). The ends of the ranking hold (v7 and the 82M
  model are highest on the symptom set), but the middle shuffles, so a gap of a
  point or two between runs isn't worth reading.

One caveat I want to be upfront about: I chose which words to drop after seeing
which ones led the hits. Dropping words can only lower rates, so this can remove
flags but never invent them, but it does lean towards fewer flags. Every removal
is listed and tested (`tests/test_lexicon_check.py`), and the gate's list is
reported next to it. The proper check is the one I used on the judge: hand-label
a sample of replies by topic and compare. I haven't done that yet.

## 7. A fix that needs no retraining, and how much of its score to believe

The idea: while the model writes a reply, push down the words of car topics the
question didn't mention. It's a nudge on the word scores, not a ban. I fixed two
strengths (1.0 and 2.0) before running, and ran them on the live v10 weights,
three seeds each (`evals/topic_bias.py`, `eval_mg.py --topic-penalty`).

| | v10 (3 trainings) | penalty 1.0 | penalty 2.0 |
|---|---|---|---|
| Gate (gate's list), balanced / symptom | pass, flips / fail | pass / pass | pass / pass |
| Oil leakage, balanced (gate's list) | 12%, 16%, 12% | 8% | 7% |
| Oil leakage, symptom (gate's list; cap 17%) | 18%, 20%, 19% | 8% | 5% |
| Oil leakage, stricter list, balanced / symptom | 8-11% / 7-9% | 6% / 5% | 5% / 1% |
| Pairwise vs v10, balanced (decided pairs won) | - | 96 vs 89 | 109 vs 95 |
| Pairwise vs v10, symptom | - | 34 vs 39 | 36 vs 34 |
| 1-5 judge, balanced / symptom | 2.74-2.83 / 2.90-3.05 | 2.79 / 3.03 | 2.80 / 3.19 |

On the gate's list this is the first run to pass the symptom set. On the
stricter list v10 and seed B already pass it, so most of that is the word "seal"
again. I also don't trust the oil numbers on their own, because I wrote the
penalty word list from the same lexicon that measures leakage. It has the same
ordinary-word problem too: it pushes down "seal", "spring", "floor", "worth" and
"cost" in questions that don't mention that topic, so a question about door
seals gets oil, and with it "seals", pushed down. Three checks that don't share
that bias:

- **Unpenalised words only** (`evals/penalty_check.py`): I counted only the
  lexicon matches that aren't on the penalty list. Leakage is 3.8-4.4%
  (balanced) for the penalty runs against 3.6-4.5% for the v10 retrains. It
  hasn't risen, so the model isn't swapping in synonyms, and it hasn't fallen
  either, so the effect is the penalised words and nothing wider. This check
  can't test oil or price, whose lexicons are almost entirely penalised words.
- **Does it still talk about the right topic?** The share of replies that
  mention the question's own topic is 78-80% against 76-79% (balanced). On the
  symptom set strength 2.0 is 68% against 71-82%, but that's about 4 questions
  per topic, so I can't call it.
- **Is the answer better?** The pairwise judge says tie at both strengths (52%
  and 53% of decided pairs on balanced, 47% and 51% on symptom).

What I conclude: the penalty removes mentions of the words it was given (some of
them ordinary words, see above) and costs nothing I can measure. It doesn't make
answers better, and it can't touch cooling, whose leaking words are mostly
several tokens long (cooling leakage stays 9-13%). Val loss is identical to v10
by construction, because the penalty only acts while generating, so the gate's
val-loss line says nothing here. I haven't deployed it: it would change
`lambda/handler.py` for a cosmetic gain.

## 8. Limits

- I only have 143 balanced and 36 symptom questions, and the symptom set is
  small.
- The leakage measure is a keyword list, not a reader. Section 6 shows it
  counted door seals as oil and "different" as gearbox. The stricter list fixes
  the worst cases I found, but I chose it after the fact, and I haven't
  hand-labelled a sample of replies to check either list.
- There's one hand-scorer (me) and 32 scored answers for the judge check.
- The pairwise judge is a local 30B model that also wrote the synthetic
  training data, so it may favour that style.
- v13 changed four things at once, so I can't say which one hurt.
  `v13_eot` val loss (4.244) isn't comparable: the validation set includes
  question text the masked model never trained on.
- Training and eval ran on one laptop, with one seed per version apart from the
  noise runs above.

## 9. What I'd do differently

- Run the same-recipe-new-seed control before the first comparison, not after the
  fifth. It would have told me which differences to ignore from the start.
- Before freezing a word list, print the words that actually produce the hits on
  real replies, and read them. Freezing the list before I saw any data kept the
  thresholds honest, but it also froze "seal" and "different" in. The first
  headline finding ("oil leaks, and more topic data makes it worse") came from
  that, and the oil half doesn't hold up without "seal".
