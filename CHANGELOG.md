# Changelog

A running log of notable changes to MG-GPT. Newest first.

Each entry is one shipped change with a short *why*. For deeper detail, follow
the file refs. README.md tracks the current state; this file tracks the
journey.

---

## In progress

- **Lambda runtime: Python 3.11 -> 3.15 (Amazon Linux 2023), torch 2.1.2 -> 2.16.0 (CPU-only wheels), numpy 1.26.4 -> 2.6.0, tiktoken 0.5.1 -> 0.14.0; GPT-2 encoding now baked into the image (`lambda/Dockerfile`, `lambda/requirements.txt`; NOT DEPLOYED).** Why: the 3.11 base is on end-of-life Amazon Linux 2, the versions only work moved together, and cold starts no longer need to download the tokeniser.
- **Small GRPO reinforcement-learning loop on v10, tested, NOT DEPLOYED (`rl/reward.py`, `rl/grpo.py`, `tests/test_rl_reward.py`, `docs/RL_CASE_STUDY.md`, `GUIDE.md` Part 14, `docs/superpowers/specs/2026-12-09-grpo-demo-design.md`; runs in `checkpoints/rl_*`, `eval_runs/*rl_*`).** 3 real seeds + 2 scrambled-reward controls, 250 steps each. Reward rose in all real seeds (held-out -0.15 to about +0.2) and not in the controls; balanced-set leakage fell from 41-48% to 14-16% of replies and no topic is over its cap (the controls go over on cooling and oil). The pairwise judge did not prefer them to v10: balanced 32/39/46% of decided pairs, symptom 26/23/31% (controls 39-45% and 41-42%, v10 reseeds about 50%). Seed 1 copied the question's words (59% overlap vs 34% for v10). Why: learn and show the RL loop; result is that a keyword reward moved the metric without improving answers. First run was lost to a Mac sleep and an out-of-memory stop; kept as `checkpoints/rl_s0_partial150` and re-run clean. v10 stays live.
- **Eval case study published (`docs/EVAL_CASE_STUDY.md`; HTML copy and shortened summary on the portfolio, `work/mg-gpt-evals.html` and `work/mg-gpt.html`).** Why: the evals, the noise control and the word-list flaw are the interesting part of this project, and they were only scattered across this file and `LEARNINGS.md`.
- **Lexicon sensitivity check: some leakage words are ordinary English (`evals/lexicon_check.py`, `tests/test_lexicon_check.py`, `eval_runs/lexicon_sensitivity.txt`, `docs/EVAL_CASE_STUDY.md` section 6; 56 tests).** Re-scores every run without "seal(s)" (oil), `diff\w*` matching "different" (gearbox), "points" (electrical; 219 of 229 two-word hits were mounting/failure points), "worth" (price) and "master cylinder" (brakes). Oil over its cap in all 7 symptom runs on the gate's list, in none on the stricter list (7-14% vs a 17% cap); v12's "oil leakage up" and the "persistent oil habit" do not survive; v7 vs the v10 spread mostly does (5 of 6 symptom topics). Why: the gate's list was frozen before data, which also froze these words in. `evals/topics.py` and the gate thresholds are NOT changed; this is a sensitivity check next to the gate, and it was chosen after seeing results (it can only remove flags). Corrects the oil figures in the v12 and v7-baseline entries below.
- **Topic penalty at generation time, tested, NOT deployed (`model/gpt.py` `logit_bias`, `evals/topic_bias.py`, `evals/penalty_check.py`, `eval_mg.py --topic-penalty`; `eval_runs/*v10lp1*`, `*v10lp2*`).** Pushes down words of topics the question does not mention; strengths 1.0 and 2.0 fixed before running, live v10 weights, 3 seeds. Both pass the gate on both sets (first time the symptom set passes: oil leakage 18-20% -> 8% and 5%), pairwise vs v10 is a tie (52%/53% balanced, 47%/51% symptom), val loss identical by construction. Why not trust the pass: the penalty list and the leakage lexicon overlap, so I re-scored on lexicon words NOT penalised: 3.8-4.4% vs 3.6-4.5% for v10 retrains, i.e. no synonym swapping but no wider gain either; own-topic mention rate unchanged on balanced (78-80% vs 76-79%). Cooling leakage (multi-token words) untouched. Why not deployed: cosmetic gain, needs a handler change, answers are no better.
- **Eval tooling round (`evals/seed_spread.py`, `make_manifest.py`, `pull_qlog.py`, `live_canary.py`, `release_gate.py`, `docs/EVAL_CASE_STUDY.md`; 39 tests).** `seed_spread` compares a candidate with the range of the three v10-recipe trainings (val 3.703-3.734) and flags it only when it is outside by more than a small margin; `release_gate` thresholds are untouched. Against that spread, v12 and v13 are clearly worse, the 82M model is inside, and v7 sits outside on symptom-set leakage for six topics (v7 is one run, so its own noise is unknown). `release_gate` manifests may now carry `val_summary` so the symptom-set gate reads val loss from the balanced summaries (same val.bin); `make_manifest` writes them. `pull_qlog` found only 1 logged question in CloudWatch, so a real-question eval is not possible yet; `live_canary` is the post-release smoke check in its place; first run against live v10 (Lambda v23, 2026-12-01): 36 sampled questions, 0% empty, median 68 words, median 8.7 s / p90 14 s per reply (`eval_runs/canary_*.jsonl`). Why: the noise control showed single-run comparisons were not trustworthy, and the scratchpad scripts that built manifests had vanished. Case study draft is not yet reviewed by the owner.
- **Review fixes + v13 experiment code (`model/gpt.py`, `train.py`, `data/prepare.py`; runs in progress).** Attention now uses PyTorch's fused `scaled_dot_product_attention` (same outputs as before to ~1e-5, checked on the v10 weights); `train.py` gets `--seed`, `--mask-questions` (learn only from answer tokens) and `--no-decay-embeddings`; `prepare.py --eot` puts end-of-text tokens between training docs and writes `train_mask.bin` (val.bin stays byte-identical so val loss is comparable), `--skip-extra` rebuilds the v10 mix, `meta.json` now records the extra train folders. README parameter counts fixed (nano 7.3M, small 30M, were wrong). Why: an outside review; the loss-mask and EOT change is the one aimed at answer quality. Results (2026-11-30): **`v10_seedB` (same recipe, new seed) is a dead heat with v10**: pairwise 113-109 (balanced) and 37-35 (symptom), val 3.713 vs 3.703, but oil leakage lands right on its cap (16% vs 16%; 20% vs 17% on symptom), so v10's leakage "pass" is within run-to-run noise. **`v13_eot` is worse**: pairwise v10 beats v13 137-61 (balanced) and 57-23 (symptom), 1-5 judge 2.39 vs 2.74, body/cooling/oil over cap. Its val loss (4.244) is NOT comparable: val.bin includes question text the masked model never trained on. Not deployed; v10 stays live. (Files: `eval_runs/*v10_seedB*`, `*v13_eot*`, `gate_*_v13_eot_vs_v10.txt`.)
- **v10: 51M fine-tune + 5,088 grounded car-mechanics Q&A (`data/synthesize_mech_qa.py`, `data/prepare.py`, `checkpoints/v10_mech/`; DEPLOYED 2026-11-28 as Lambda v23).** Why: test whether new car text cuts topic leakage. Result: val 3.703 vs v7 3.731; every topic under its leakage cap on the 143-question set (v7 broke oil), judge a tie (2.74 vs 2.68, indicative only). On the 36 symptom questions electrical and oil are 1 point over the cap (n small). Gate files: `eval_runs/gate_*_v10_vs_v7.txt`. Answers still often blame the wrong part. Deployed by hand (terraform still fails on Cloudflare auth); weights-only copy of the checkpoint baked into the image; v7 weights kept at `checkpoints/v7_live_weights.pt` for rollback (`checkpoints/v7_finetune/ckpt_best.pt` has the full v7 checkpoint).
- **Judge validated badly (`eval_runs/handscores_32.json`).** Qwen vs owner kappa 0.29, Haiku 0.26; `MIN_KAPPA` set to 0.6 so judge results are "indicative only". Why: pre-registered bar, fixed before any candidate.
- **v12: topic rebalancing, 1,408 extra grounded Q&A on oil/brakes/electrical/body (`data/synthesize_topic_qa.py`, `data/prepare.py`, `eval_runs/gate_*_v12_vs_v10.txt`; NOT DEPLOYED, worse than v10).** Val 3.813 vs v10 3.703 (gate fails, max +0.05); oil leakage rose 12% -> 16% (balanced) and 18% -> 21% (symptom) [on the gate's list; without "seal(s)" it does not rise, see Lexicon sensitivity entry]; pairwise judge: v10 beats v12 127-91 (balanced) and 48-23 (symptom), v7 beats v12 104-90 and 54-30. Why we tried: oil/brakes were thin in the training Q&A. Lesson: adding more topic-focused text made the model say that topic MORE, not less; the leakage is a habit, not a shortage. v10 stays live.
- **Pairwise "which is better" judge (`evals/pairwise_judge.py`, `eval_runs/pairwise_*`).** Each pair is asked in both orders; a win needs both to agree. Validated on your hand scores: 82% agreement on the 40 pairs it decided (80 of 120 were ties); bar 70% fixed first, but the prompt was changed once after a failed first try (it always said "A"). v7 vs v10: balanced 109 vs 107 (213 ties), symptom 36 vs 36 (36 ties), so a dead heat. Why: the 1-5 judge only reached kappa 0.29; this one is usable. Meaning: v10 cuts leakage but is not better at answering.
- **82M size comparison done (`mid` config in `model/config.py`, `eval_runs/gate_*_mid82_vs_v7.txt`; NOT DEPLOYED).** Pretrain val 3.62 (51M: 3.75), fine-tune stopped early at step 3,250. Gate-measure val 3.708 (v10 3.703, v7 3.731); balanced set no topic over cap, judge tie (2.75 vs 2.68, indicative); symptom set cooling/electrical/oil over cap (v7 and v10 had 2 over, 82M 3), judge tie. Why: a fair size test; size alone did not fix leakage, data (v10) did as well. 124M run dropped.
- **"log questions for training and eval" tick box (ticked by default), DEPLOYED as Lambda v22 (`frontend/index.html`, `lambda/handler.py`).** When ticked, the question text only (no connection id) is printed to CloudWatch as `QLOG {...}`. Why: the site kept no questions, so we couldn't see what real users ask. Deployed by hand (docker push, `update-function-code`, S3, CloudFront invalidation) because `terraform apply` still fails on the Cloudflare token; live test logged a `QLOG` line.
- **v7 on 36 short symptom questions (`data/eval/symptom_questions.jsonl`, `eval_runs/sym_v7_*`).** No fuel dominance (13.5%), but answers reuse engine-bay parts (thermostat, head gasket, air filter) whatever the symptom, e.g. steering wander blamed on the thermostat.

- **Topic evals built (`evals/`: topics, topic_report, questions, label_questions, release_gate; 30 tests).** Why: val loss and the judge never noticed a topic problem; these measure it directly. Gate thresholds committed (`a9e0993`) before any baseline existed.
- **Balanced question set: 143 questions, 13-18 per topic (`data/eval/balanced_questions.jsonl`).** Held-out threads supply most; brakes (8 clean) and oil (7) were topped up with 19 hand-written questions (`source: written`). Labels come from Qwen once, then are saved (keyword labeller was ~77-83% right on spot-checks, Qwen 28/30).
- **Live v7 baseline, 3 seeds (`eval_runs/bal_v7_*`).** Cooling words leak into 16.7% of replies to other topics and oil into 16.4% (oil is over its 15.7% cap; 11.5% without "seal(s)", see Lexicon sensitivity entry). Fuel does NOT: 5.4%, versus the ~23% earlier figure. See LEARNINGS.
- **Qwen judge scores for the v7 baseline (`eval_runs/bal_judge_v7_s*.jsonl`).** Mean 2.68/5 (seeds 2.60, 2.72, 2.71; stdev 0.07). Why: the gate's judge check needs a "previous" score. NOT validated against hand scores (owner skipped it, 2026-11-26), so indicative only.

- **Car-specific data fetched, not yet used** (`data/fetch_mot_manual.py`, `data/fetch_wikipedia_mechanics.py`, `data/corpus_mot_manual/`, `data/corpus_wikipedia_mechanics/`).
  UK MOT inspection manual (OGL v3.0, text only, ~47K tokens) + 119 Wikipedia mechanics articles (CC BY-SA 4.0, ~0.5M tokens), aimed at brakes/suspension/electrical/body. Why: the MG corpus (~2.9M tokens) is the knowledge ceiling and v7 under-produces those topics; Internet Archive has no reuse-licensed MG manuals. Raw text only, Q&A not yet generated.
- **More car text fetched: US Army TM 9-8000 + 111 more Wikipedia articles** (`data/extract_tm9_8000.py`, `data/corpus_tm9_8000/`, `data/fetch_wikipedia_mechanics.py --batch b`, `data/corpus_wikipedia_mechanics_b/`).
  TM 9-8000 (US government work, ~207K tokens after dropping diesel/turbine/tracked/trailer chapters) and a hand-picked classic-era Wikipedia batch (CC BY-SA, ~264K tokens, 8 duplicates + 8 off-topic removed). Why: textbook coverage of brakes, suspension, steering, electrics and gearboxes that v7 under-produces. Total new car text now ~1.0M tokens (+35% on the MG set). Gutenberg books still pending (site down).
- **Topic-collapse analysis + size-comparison design** (`LEARNINGS.md`, `docs/superpowers/specs/2026-11-26-size-comparison-eval-design.md`).
  v7 says fuel/cooling words ~2-3x more than its training data does (not data-skew; same in v6-v9); 124M timing measured at 5.5 s/step (~24 h total). Why: the existing metrics missed the collapse the owner saw live, so the next evals need a topic-spread check before any bigger model is trained. Design awaiting approval; nothing built.
- **Longer pretrain + v9 fine-tune: no gain** (not deployed). Resumed the pretrain 12K -> 24K steps
  (`checkpoints/v7b_pretrain`, general-English val 3.75 -> ~3.55; corrected 2026-11-26: the first 12K
  steps already read ~196M tokens, about one pass, since a step is 4 x 4 x 1024 = 16,384 tokens, so this
  second 12K was a second pass, not a first full one), then fine-tuned on `data/v8_augmented`: val 3.72 (v7 3.69, v8 3.65).
  Judge, 3 seeds x 2 prompts x 2 judges: v9 2.36/2.29 (vl), 2.53/2.41 (coder) vs v7 2.70/2.58, 2.68/2.66.
  Lower on all four, so general-English pretraining gains don't carry to MG answers; the 120M model
  run was dropped. v7 stays live. Runs in `eval_runs/v9_*`, `judge3_*`.
- **v8 fine-tune on augmented data** (`data/v8_augmented`: +2,713 extra forum Q&A, 53 Wikipedia
  articles, 671 wiki Q&A; train 2.44M -> 2.93M tokens, val identical). Best val 3.65 @3000 vs v7 3.69.
  Judge, 3 seeds x 2 prompts x 2 judges (qwen3-vl, qwen3-coder): v8 vs v7 = 2.76/2.54 vs 2.75/2.56
  (vl), 2.80/2.58 vs 2.70/2.67 (coder). No reliable gain, so v8 is not deployed. 14 threads were
  skipped (HTTP 400 from the model server). Runs in `eval_runs/v8_aug_*`, `v7_ft_*`, `judge2_*`.
- **More MG text, licence-checked** (research 2026-11-06). Not usable: workshop manuals and
  reprints (commercial, copyrighted), MG Car Club *Safety Fast!* (permission needed, members only),
  Chicagoland MG Club pages (all rights reserved), Stack Exchange (terms exclude AI training), NC
  open textbooks, US Army TM 9-8000 (public-domain status not stated by the host; skipped), Gutenberg
  1907-15 motoring books (public domain but dated and low value). Usable: English Wikipedia MG
  articles, CC BY-SA 4.0 (attribution + share-alike; the terms don't mention AI training either way).
- **`data/fetch_wikipedia_mg.py`**: 53 MG-related Wikipedia articles (~98K tokens) via the API,
  serial 1.2 s apart, `maxlag`, gzip, User-Agent with a contact address, per Wikimedia's etiquette
  (they ask bulk users not to crawl). `manifest.json` records title, URL and revision id for attribution.
  Modern SAIC-era models and a town article were dropped as off-topic for a classic-MG bot.
- **`data/synthesize_wiki_qa.py`**: grounded Q&A from those articles (answers only from the text, local Qwen).
- **`data/synthesize_qa_extra.py`**: second-pass Q&A on forum threads >= 3000 chars (first pass averaged
  3.4 pairs/thread vs a 3-8 target); val threads skipped.
- **`data/prepare.py` `EXTRA_TRAIN_DIRS`**: new sources are train-only and added after the original
  shuffles, so val is unchanged and v7 numbers stay comparable.
- **Deployed: persona priming removed from the live prompt** (`lambda/handler.py`, Lambda version 21).
  Plain prompt scored equal or better in 4/4 runs and cuts ~500 prompt tokens; persona is now the greeting only.
  Live probe: 5/5 non-empty. Done by hand (`docker push` + `aws lambda update-function-code`) as the
  Cloudflare token still fails `terraform apply`.
- **Persona-priming test** (`eval_mg.py` new `short_nospace` mode; runs in `eval_runs/priming_*`):
  fine-tuned model, 30 Qs x 4 runs (3 personas, 2 seeds for one). Judge mean: plain 2.70,
  full priming (live) 2.51, one-pair priming 2.56. Plain >= full priming in 4/4 runs, but gaps
  (~0.2) are about the size of the seed-to-seed swing (plain 2.73 vs 2.60), so: lean, not proof.
  Live handler unchanged.
- **Deployed v7 to Lambda** (2026-11-06): fine-tuned model (iter 3750, val 3.69) plus the
  trailing-space handler fix. Live probe: 5/5 replies non-empty (v6 was ~67% empty). Slim
  `checkpoints/ckpt_best.pt` = weights + config only (228 MB). Previous image kept in ECR as
  `v6-rollback` (the repo lifecycle policy expires untagged images after 1 day).
  `deploy.sh` stopped at `terraform apply` (Cloudflare token rejected, status 400), so the Lambda
  was updated by hand with `aws lambda update-function-code`; fix the token before the next full deploy.
- **v7 plan: general-English pretrain → MG fine-tune** (tracked in Notion: "MG-GPT v7").
  MG-only data (2.7M tokens) can't teach English *and* MG to a 51M model; v6
  overfit ~68 epochs (val 3.14 @ iter 3000 → 3.79 @ 10000).
- **Val split fixed to be by thread** (`data/prepare.py`). The old split cut by
  token position, so val was 100% synth Q&A while 1,588/1,625 of those threads
  were also in train as raw dialogue. v6's 3.14 is not comparable to new numbers.
  New data goes to `data/v7_*/` (gitignored); old bins untouched.
- **`train.py` flags**: `--data-dir --checkpoint-dir --max-iters --lr --dropout
  --patience --init-from` (weights-only init for fine-tuning).
- **`eval_mg.py`**: val loss + 20 fixed MG prompts + held-out questions, reports
  empty-reply rate and cheap coherence proxies; raw generations saved to `eval_runs/`.
- **`data/prepare_pretrain.py`**: streams a license-filtered slice of Common Pile
  (public-domain / CC only) with an attribution manifest. Smoke-tested at 2M tokens;
  full 200M run not yet launched.
- **MG-only baseline on the clean split** (from scratch, early stopped): best val
  **4.26** @ iter 1750, vs v6's leaked 3.14. Memorises fast (train 2.82, val ~4.3).
  Checkpoint + log in `checkpoints/v7_mgonly/`, `data/logs/train_v7_mgonly.log`.
- **Pretrain done** (2026-11-06): 196M-token Common Pile slice (`data/v7_pretrain/`,
  manifest.json = licence record), 12K iters, ~8.7h. General val 3.75 best, no overfit.
  `train.py --save-interval` added to keep checkpoint disk use sane.
- **MG fine-tune from the pretrain** (`checkpoints/v7_finetune/`, lr 1e-4, dropout 0.1):
  best val **3.69** @ 3750 vs 4.26 for MG-only (same held-out threads; full-sweep 3.73 vs 4.33).
  Keyword-hit 95% (bare) / 75% (handler) vs 85% / 60%.
- **`judge_mg.py`**: blind 1-5 "makes sense" scoring of `eval_mg.py` replies by a local
  Qwen (LM Studio). Bare prompt mean: v6 2.80, MG-only 2.30, fine-tuned 2.70; handler
  prompt: 1.97 / 2.37 / 2.43. On the 20 fixed questions the fine-tune leads (3.05 v6 2.85
  MG-only 2.45); v6 only wins on held-out Qs it trained on. n=30, one judge, noisy.
- **Found: live empty replies come from the prompt's trailing space**
  (`lambda/handler.py`, `"ASSISTANT: "`). BPE attaches the space to the next word, so
  the model sees an off-distribution token. v6 ckpt: 0/30 empty without the space,
  13/20 with it. Fix pending, not deployed.

- **TransformerLens exploration notebook** (`notebooks/transformer_lens_explore.ipynb`).
  Loads `ckpt_best.pt` into a `HookedTransformer` via the built-in
  `convert_nanogpt_weights` adapter (our state-dict layout already matches
  nanoGPT exactly). Includes activation cache, per-head attention pattern
  viz via CircuitsVis, and a logit-lens cell. Pulled in
  `transformer_lens`, `circuitsvis`, `ipywidgets`; pip resolver pinned
  torch back from 2.12.0 → 2.7.1 to stay inside TransformerLens 3.4's
  range. Doesn't touch Lambda — the deploy image keeps its own torch pin.

## v6 — TOS-clean rebuild, live again *(shipped)*

- **Trained `medium` config (51.5M params) on the PH-only corpus**
  (`train.py`). 2.4M train / 267K val tokens, 10K iters target. Best val
  loss **3.14** at iter 3000 (vs v5's 3.08 on a larger but TOS-tainted
  corpus) — small regression on the loss metric, but the corpus is
  qualitatively richer (case-study Q&A on classic MG + MG Rover era).
  Memory pressure on MPS reduced via `batch_size=4`, `grad_accum=4` —
  same effective batch (16), ~4× less activation memory.
- **`weights_only=False` on checkpoint resume** (`train.py:117`). PyTorch
  2.6 flipped the `torch.load` default and refused to unpickle our
  `GPTConfig` object. We wrote the checkpoint ourselves, so explicit
  opt-in is the right fix.
- **Lambda handler, Dockerfile, requirements, and frontend restored**
  from the v5.1 baseline + new ckpt baked into the image. Holding page
  removed; chat UI is live again at https://mg-gpt.desforgeslabs.com.

## v6 prep — TOS-clean corpus rebuild *(shipped)*

- **Phase 1 — PistonHeads scrape.** New scraper
  (`data/scrape_pistonheads.py`, `data/discover_and_scrape_pistonheads.py`)
  walks the dedicated MG sub-forum (f=81) and the Rover sub-forum (f=54).
  Every fetch is gated through `urllib.robotparser` against PH's
  `robots.txt`. 2,864 topics scraped in ~45 min → 16,500 posts, ~8MB raw.
  An early extraction bug (block-element word-junctions like "block?Head")
  was caught in smoke test and fixed by padding block elements with
  whitespace before flattening.
- **PII redaction** (`data/strip_pii.py`). Same regex sweep as v3:
  1,944 URLs, 3,836 names, 88 phones, 62 emails, 88 ZIPs, 45 postcodes,
  11 addresses.
- **Phase 2 — case-study Q&A synthesis.** Rewrote the `synthesize_qa.py`
  system prompt to extract symptom → cause → check → fix case studies as
  natural prose (3–6 sentences per answer), expanded the persona to cover
  MG Rover era (ZR/ZS/ZT, K-series). 1,625 eligible threads processed via
  local Qwen3-VL-30B-A3B-Instruct-MLX (LM Studio); 1,622 successful pairs
  saved (3 from a smoke test). 2.6M input + 769K output tokens, 7 hours,
  $0. Output quality is markedly more diagnostic than the prior bare-Q&A
  format — answers reference specific parts (Samco hose, Mikalor clamps)
  and concrete checks where the thread surfaced them.
- **Tokenisation** (`data/prepare.py`). Merged PH dialogue + synth Q&A
  into a single 2.67M-token training set (2.4M train / 267K val).
  Comparable in volume to the withdrawn v5 corpus, materially higher
  signal-to-noise.



## v5.2 — Withdrawn pending clean-corpus rebuild *(shipped)*

- **Model withdrawn.** A robots.txt re-read showed mgexp.com (and
  mg-rover.org) explicitly disallow `anthropic-ai`, `ClaudeBot`, `GPTBot`,
  etc. — clear "no AI training" intent. v5 was trained on that corpus.
  Strict reading: don't keep serving it.
- **Lambda handler replaced with a stub** (`lambda/handler.py`,
  `lambda/Dockerfile`, `lambda/requirements.txt`). New image ships no model
  code, no checkpoint, and no torch. The WS lifecycle wiring (`$connect`,
  `$disconnect`, `$default`) stays valid so infra holds; any user message
  gets a static "closed for refit" reply. v6 deploy restores the real
  handler.
- **Frontend replaced with a holding page** (`frontend/index.html`). Same
  Workshop Manual aesthetic — octagon, EB Garamond, cream paper — no chat
  UI. Explains the rebuild in two sentences.
- **mgexp corpus & v5 checkpoints archived** (`data/_archive_mgexp/`,
  `checkpoints/_archive_v5/`). Kept on disk for reference; removed from
  the training and deploy paths. Also archived `discover_and_scrape.py`
  and `bulk_scrape.py` since they were mgexp-specific.

## v5.1 — Reply polish *(shipped)*

- **Capitalise first letter of replies** (`lambda/handler.py`). The model
  often emits a lowercase continuation token first because the forum corpus
  is full of mid-thread starts. Post-processing fixes it so answers read
  cleanly without retraining.
- **Trim dangling tail to last sentence boundary** (`lambda/handler.py`).
  If a reply ends without `.!?` and there's ≥40 chars of clean text before
  the last terminator, cut back to it. Avoids leaving half-thoughts on
  screen when the token budget runs out mid-sentence.
- **Slower warmup cycle** (`frontend/index.html`). Whittisims now rotate
  every 10s instead of every 1s — feels less frantic, gives each line time
  to read.

## v5 — Mixed-corpus training *(shipped)*

- **Multi-directory corpus loading** (`data/prepare.py`). Concatenates files
  from `data/corpus_qa/` (forum format) and `data/corpus_synth_qa/` (LLM
  extracted) so the model learns voice from one and specificity from the
  other. Skips missing directories silently — works fine with just one.
- **Retrained small config on the mixed 2.9M-token corpus.** Best val loss
  **3.08** (iter 9000, perplexity ~22) — clearly best result yet, vs v3's
  4.38 (iter 4000) on the 2.5M synth-free corpus. Mixed signal both
  improved generalisation *and* delayed overfitting by ~5K iterations.
  Train/val gap stayed healthy throughout (2.69 / 3.08 at the best ckpt).

## v4.1 — Synthetic Q&A via local Qwen *(shipped)*

- **Local-LLM extraction pipeline** (`data/synthesize_qa.py --lm-studio`).
  Added an OpenAI-compatible LM Studio backend alongside the Anthropic one,
  with `/no_think` appended for Qwen3 (skip reasoning trace), retry+backoff,
  `<think>` block stripping, and a connectivity preflight that fails fast
  if the server isn't up.
- **Full Q&A synthesis on 893 threads via Qwen3-VL-30B-A3B-Instruct (MLX
  Q4).** Ran locally on M-series via LM Studio. 883/883 success rate.
  Output: **7,014 clean Q&A pairs**, 2.25M input tokens, 356K output tokens.
  5 hours elapsed, $0 cost. Quality vastly better than the alternating-posts
  format — specific questions, grounded answers with real values, no
  chitchat. `data/corpus_synth_qa/` now exists ready for v5 training.

---

## v4 — Inference & frontend pass *(in progress)*

- **Workshop-manual frontend** (`frontend/index.html`). Cream paper, EB
  Garamond serif, navy ink, MG octagon SVG, FIG.-style message labels. Much
  more on-theme than the generic blue-gradient v3.
- **MG-themed warmup whittisims.** While the backend warms up, an italic
  cycling bubble shows lines like *"Pulling the choke..."*, *"Priming the
  carbs..."*. New every 1s. Replaces the silent multi-second "Thinking..."
  wait so the cold start *feels* like a feature.
- **Smarter inference sampling** (`model/gpt.py`, `lambda/handler.py`).
  Added repetition penalty (1.15), nucleus top-p (0.9), and explicit stop
  token sequences (`\nUSER:`, `\nASSISTANT:`, `\n\n`). Kills the `!!!!`
  mode-collapse loop and lets replies end cleanly mid-budget. Local A/B
  showed clearly better output without retraining.

---

## v3 — Bigger corpus, cleaner data, real personas

- **PII redaction** (`data/strip_pii.py`). Regex-based Macie-style sweep
  before training: 10,676 names, 4,439 URLs, 3,453 forum usernames, 945
  emails, 653 phones, 297 addresses/ZIPs/postcodes. Necessary given the
  chatbot is publicly live and the model can regurgitate training data.
- **Stronger persona priming + opening greetings.** Each persona's priming
  went from 2 example turns (~100 tokens) to 4 turns (~300 tokens), with
  much more distinctive voice. Each persona now also greets the user with
  a hand-written opener on session start — picked from 3 alternatives.
- **Thread discovery + bulk scrape** (`data/discover_and_scrape.py`). Walks
  forum index pages, finds canonical thread URLs, skips ones already in the
  corpus. 968 new threads scraped → **21,380 posts across 1,010 threads**
  (up from 3,578 / 42 threads in v2).
- **Retrained `small` config on the bigger corpus.** Best val loss 4.38
  (iter 4000) vs 6.11 in v2 — first run where the model actually
  generalised instead of just memorising. Trained on PII-stripped,
  Q&A-formatted 2.5M-token corpus.

## v2 — Q&A format, decoding fixes, config-from-checkpoint

- **Q&A reformat** (`data/format_qa.py`). Converts each thread file from
  raw alternating posts to `USER:`/`ASSISTANT:` dialogue so the from-scratch
  GPT learns the chat pattern, not just forum prose. Strips boilerplate
  ("Reply Was this post helpful...", attachment lines, "In reply to #..."
  quote headers) along the way.
- **Config read from checkpoint** (`lambda/handler.py`). Stopped hardcoding
  `small_config()` — the handler now reads block_size/n_layer/n_embd from
  `checkpoint["config"]` so any nano/small/medium ckpt loads correctly.
  Avoids the shape-mismatch class of bugs entirely.
- **Decoding & truncation fixes.** Slice generated tokens by index (not
  decoded-prompt char length — BPE round-trips aren't exact), strip leading
  punctuation noise, truncate prompts cleanly when `block_size` is small.
- **Stable scraper filenames** (`data/bulk_scrape.py`). Switched from
  timestamp-based filenames to URL-slug-based so re-runs overwrite rather
  than dupe.

## v1 — Initial deploy

- **Lambda WebSocket async self-invoke pattern** (`lambda/handler.py`,
  `terraform/main.tf`). API Gateway WS integrations cap at 29s; the
  handler now splits into a fast ack path (DynamoDB write + "thinking"
  message) and an async self-invoked worker that runs the slow generation
  and posts back via apigatewaymanagementapi. No SQS, no extra cost.
- **PyTorch bump 2.0.1 → 2.1.2** (`lambda/requirements.txt`). Fixed
  `LayerNorm.__init__() got an unexpected keyword argument 'bias'` —
  the `bias` kwarg landed in torch 2.1.0.
- **Cloudflare token loader in `deploy.sh`.** Reads from
  `~/.config/cloudflare/token` if `CLOUDFLARE_API_TOKEN` isn't set in env,
  so Terraform's Cloudflare provider can run unattended. Token stays out
  of git.
- **Forum scraper pagination fix** (`data/scrape_forums.py`). CSS-style
  selectors like `a[rel='next']` were being naively split into invalid
  XPath (`//a[rel='next']` instead of `//a[@rel='next']`), silently
  matching nothing. Switched to explicit XPath. ~7.5× more posts per
  scrape afterwards.
- **First deploy.** Lambda + DynamoDB + S3 + CloudFront + API Gateway WS
  + Cloudflare DNS, all via Terraform. Live at mg-gpt.desforgeslabs.com.
