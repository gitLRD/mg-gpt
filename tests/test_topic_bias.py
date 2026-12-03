import tiktoken
import torch

from evals.penalty_check import hits
from evals.topic_bias import bias_for, topic_token_ids
from model.config import GPTConfig
from model.gpt import GPT

ENC = tiktoken.get_encoding("gpt2")
IDS = topic_token_ids(ENC)


def test_penalises_other_topics_not_the_questions_own():
    b = bias_for("My brakes feel spongy, what should I check?", 2.0, IDS)
    assert all(b[i] == -2.0 for i in IDS["oil"])        # oil is not in the question
    assert all(b[i] == 0.0 for i in IDS["brakes"])      # brakes is
    assert b.min() == -2.0 and b.max() == 0.0


def test_zero_penalty_is_all_zeros():
    assert not bias_for("My brakes feel spongy", 0.0, IDS).any()


def test_only_single_token_words_are_listed():
    for ids in IDS.values():
        for i in ids:
            assert len(ENC.encode(ENC.decode([i]))) == 1


def test_generate_logit_bias_bans_a_token():
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=16, vocab_size=50257, n_layer=1, n_head=1, n_embd=8)
    m = GPT(cfg).eval()
    bias = torch.zeros(50257)
    out = m.generate(torch.tensor([[1, 2, 3]]), 40, logit_bias=bias)
    seen = set(out[0, 3:].tolist())
    bias[list(seen)] = -1e9
    out2 = m.generate(torch.tensor([[1, 2, 3]]), 40, logit_bias=bias)
    assert not (set(out2[0, 3:].tolist()) & seen)


def test_penalty_check_ignores_penalised_words():
    assert hits("oil", "check the oil and the sump", only_unpenalised=False) == 2
    assert hits("oil", "check the oil and the sump", only_unpenalised=True) == 0
    assert hits("oil", "use 20w grade", only_unpenalised=True) == 1
