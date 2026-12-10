"""
grpo.py — a small, readable GRPO loop on the MG-GPT model. Plain PyTorch, no RL library.

Design: docs/superpowers/specs/2026-12-09-grpo-demo-design.md. Reward: rl/reward.py.

One step of the loop:
  1. take Q training questions
  2. for each, sample G replies from the CURRENT model            (sample_group)
  3. score every reply with the reward function                    (rl/reward.py)
  4. advantage = (reward - group mean) / group std                 -> "better than its siblings?"
  5. loss = -advantage * log-prob(reply tokens)  +  beta * KL(model || frozen start model)
  6. one optimiser step

Because the replies are sampled by the model being trained and used once, no ratio clipping is
needed (that is for re-using a batch several times).

    python -m rl.grpo --name rl_s0 --seed 0
    python -m rl.grpo --name rl_ctrl_s0 --seed 0 --shuffle-reward     # control: reward scrambled
    python -m rl.grpo --name pilot --steps 6 --eval-every 3            # quick speed / sanity check
"""
import argparse
import copy
import glob
import json
import os
import random
import re
import time

import tiktoken
import torch
import torch.nn.functional as F

from model.config import GPTConfig
from model.gpt import GPT
from rl.reward import label_topic, reward

enc = tiktoken.get_encoding("gpt2")
STOP = [enc.encode("\nUSER:"), enc.encode("\nASSISTANT:"), enc.encode("\n\n")]   # same stops as the live bot


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(path, device):
    with torch.serialization.safe_globals([GPTConfig]):
        ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    cfg.dropout = 0.0                       # no dropout: sampling and scoring must see the same model
    m = GPT(cfg)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


# --- data -----------------------------------------------------------------

def eval_threads_and_questions():
    """Thread stems + exact question text of the held-out eval sets: never trained on."""
    stems, qs = set(), set()
    for p in ("data/eval/balanced_questions.jsonl", "data/eval/symptom_questions.jsonl"):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            stems.add(r.get("thread"))
            qs.add(r["q"].strip())
    stems |= set(json.load(open("data/meta.json")).get("val_threads", []))
    return stems, qs


def load_train_questions():
    """(question, topic) from the USER: lines of the training corpora, topic by the strict word list."""
    skip_stems, skip_qs = eval_threads_and_questions()
    seen, out = set(), []
    for d in ("corpus_synth_qa", "corpus_synth_qa_extra", "corpus_mech_qa"):
        for p in sorted(glob.glob(f"data/{d}/*.txt")):
            if os.path.splitext(os.path.basename(p))[0] in skip_stems:
                continue
            for q in re.findall(r"^USER:\s*(.+?)\s*$", open(p, encoding="utf-8").read(), re.M):
                if 40 <= len(q) <= 300 and q not in seen and q not in skip_qs:
                    seen.add(q)
                    t = label_topic(q)
                    if t:
                        out.append((q, t))
    return out


def load_eval_questions(path="data/eval/symptom_questions.jsonl"):
    return [(r["q"], r["topic"]) for r in map(json.loads, open(path, encoding="utf-8"))]


# --- the model, seen from the RL side ---------------------------------------

def hidden(model, idx):
    """Final hidden states at every position (GPT.forward only returns the last one)."""
    pos = torch.arange(idx.size(1), device=idx.device)
    x = model.transformer.wte(idx) + model.transformer.wpe(pos)
    for block in model.transformer.h:
        x = block(x)
    return model.transformer.ln_f(x)


@torch.no_grad()
def sample_group(model, prompt, G, max_new, temperature, top_k):
    """G replies to one prompt, sampled in parallel (same prompt => same length => no padding).

    Returns tokens (G, P+steps), the prompt length P, and n_act (G,): how many tokens after the
    prompt each reply used, INCLUDING the stop sequence that ended it (so RL can shape endings).
    Anything after n_act is ignored garbage. texts: the reply with the stop sequence removed.
    """
    dev = prompt.device
    idx = prompt.repeat(G, 1)
    P = idx.size(1)
    n_act = torch.full((G,), max_new, dtype=torch.long)
    cut = torch.zeros(G, dtype=torch.long)          # stop-sequence length to strip from the text
    done = [False] * G
    for t in range(max_new):
        logits, _ = model(idx)                      # (G, 1, V): last position only
        logits = logits[:, -1, :] / temperature
        if top_k:
            v, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < v[:, [-1]], -float("inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)
        tail = idx[:, -5:].tolist()
        for i in range(G):
            if done[i]:
                continue
            for s in STOP:
                if tail[i][-len(s):] == s:
                    done[i], n_act[i], cut[i] = True, t + 1, len(s)
                    break
        if all(done):
            break
    texts = []
    for i in range(G):
        toks = idx[i, P:P + int(n_act[i]) - int(cut[i])].tolist()
        texts.append(enc.decode(toks).strip())
    return idx, P, n_act.to(dev), texts


def token_logprobs(model, idx, P, n_act):
    """Log-prob the model gives each reply token (G, Lmax), plus a 0/1 mask of the real ones."""
    L = int(n_act.max())
    h = hidden(model, idx[:, :P + L - 1])[:, P - 1:]            # states that predict reply tokens
    logp = F.log_softmax(model.lm_head(h).float(), dim=-1)
    lp = logp.gather(-1, idx[:, P:P + L].unsqueeze(-1)).squeeze(-1)
    mask = (torch.arange(L, device=idx.device)[None, :] < n_act[:, None]).float()
    return lp, mask


def prompt_ids(q, device):
    return torch.tensor(enc.encode(f"USER: {q}\nASSISTANT:"), dtype=torch.long, device=device)[None]


# --- evaluation on questions the model is never trained on -------------------

def held_out_check(model, qs, args, device, G=2):
    rs, leaks, words, empty = [], 0, 0, 0
    n = 0
    for q, topic in qs:
        _, _, _, texts = sample_group(model, prompt_ids(q, device), G, args.max_new, args.temp, args.top_k)
        for t in texts:
            rs.append(reward(topic, t))
            w = len(t.split())
            words += w
            empty += w < 10
            n += 1
    return {"reward": sum(rs) / n, "words": words / n, "short_rate": empty / n}


# --- the loop ---------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/v10_mech/ckpt_best.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--q-per-step", type=int, default=4)
    ap.add_argument("--G", type=int, default=8, help="replies sampled per question")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="strength of the KL leash to the start model")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--shuffle-reward", action="store_true",
                    help="control: scramble rewards across replies, so they carry no information")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    model, ck = load_model(args.init, device)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    train_qs = load_train_questions()
    eval_qs = load_eval_questions()
    random.shuffle(train_qs)
    print(f"device {device} | {len(train_qs)} training questions | {len(eval_qs)} held-out | init {args.init}")

    out_dir = f"checkpoints/{args.name}"
    os.makedirs(out_dir, exist_ok=True)
    log = open(f"{out_dir}/log.jsonl", "w")

    def save():
        torch.save({"model": model.state_dict(), "config": model.config, "iter_num": step,
                    "best_val_loss": ck.get("best_val_loss")}, f"{out_dir}/ckpt_best.pt")

    step = 0
    t0 = time.time()
    r = held_out_check(model, eval_qs, args, device)
    print(f"step 0 held-out {r}")
    log.write(json.dumps({"step": 0, "held_out": r}) + "\n")

    for step in range(1, args.steps + 1):
        batch = [train_qs[((step - 1) * args.q_per_step + i) % len(train_qs)] for i in range(args.q_per_step)]

        # 1-2. sample G replies per question (no gradients needed yet)
        groups = []
        for q, topic in batch:
            idx, P, n_act, texts = sample_group(model, prompt_ids(q, device), args.G,
                                                args.max_new, args.temp, args.top_k)
            groups.append((topic, idx, P, n_act, texts))

        # 3. score
        rewards = [[reward(g[0], t) for t in g[4]] for g in groups]
        if args.shuffle_reward:                      # control: same reward values, wrong replies
            flat = [x for rs in rewards for x in rs]
            random.shuffle(flat)
            rewards = [flat[i * args.G:(i + 1) * args.G] for i in range(len(groups))]

        # 4-5. advantage, loss, gradients (one question at a time to keep memory small)
        opt.zero_grad()
        kl_sum, kl_n, used = 0.0, 0.0, 0
        for (topic, idx, P, n_act, texts), rs in zip(groups, rewards):
            rt = torch.tensor(rs, device=device)
            if rt.std() < 1e-6:                      # every reply scored the same: nothing to learn from
                continue
            adv = ((rt - rt.mean()) / (rt.std() + 1e-4))[:, None]
            lp, mask = token_logprobs(model, idx, P, n_act)
            with torch.no_grad():
                ref_lp, _ = token_logprobs(ref, idx, P, n_act)
            d = ref_lp - lp
            kl = torch.exp(d) - d - 1                # per-token estimate of KL(model || start model)
            tok_loss = -adv * lp + args.beta * kl
            loss = ((tok_loss * mask).sum(1) / n_act).mean() / len(groups)
            loss.backward()
            kl_sum += float((kl * mask).sum()); kl_n += float(mask.sum()); used += 1
        if used:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # 6. log
        flat_r = [x for rs in rewards for x in rs]
        words = [len(t.split()) for g in groups for t in g[4]]
        row = {"step": step, "reward": sum(flat_r) / len(flat_r), "kl": kl_sum / max(kl_n, 1),
               "words": sum(words) / len(words), "questions_used": used, "secs": round(time.time() - t0)}
        if step % args.eval_every == 0 or step == args.steps:
            row["held_out"] = held_out_check(model, eval_qs, args, device)
            save()
        log.write(json.dumps(row) + "\n"); log.flush()
        print(row)

    save()
    print(f"saved {out_dir}/ckpt_best.pt")


if __name__ == "__main__":
    main()
