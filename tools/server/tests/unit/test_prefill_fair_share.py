import json
import re
import threading
import time

import pytest
from utils import *

# LLAMA_PREFILL_FAIR_SHARE: with LLAMA_PREFILL_ISOLATE=1 a prompt owns every step until it is read, so a client that is
# generating gets no token while another client's long prompt is read. With the share, the generating slots get a
# decode step after every prompt ubatch (and more, up to the share of the time). Every client's bytes stay the same.

server: ServerProcess

N_UBATCH = 32
# about 1300 tokens with the test model: about 40 ubatches of 32 tokens
LONG_PROMPT = "Once upon a time there was a little girl who liked to play in the park with her dog and her friends. " * 30
SHORT_PROMPT = "Once upon a time"
N_GEN_A = 1024 # long enough to still be generating while the long prompt is read
# B reads its prompt and samples one token from it, so it never decodes next to A: the CPU backend's matrix
# kernels are not batch-invariant (a step of two sequences may round differently from a step of one), which the
# CUDA backend is with GGML_CUDA_BATCH_INVARIANT=1. B's bytes are then its first token and its top probabilities,
# which come from the prompt ubatches alone. A therefore decodes alone in every step, so its byte check here does not
# cover decode steps shared by several sequences: that proof is the CUDA canary's.
N_GEN_B = 1
N_PROBS_B = 10

LOG_RE = re.compile(r"prefill fair log: batch of (\d+) tokens: (\d+) prompt, (\d+) generating slots")
SUMMARY_RE = re.compile(r"prefill fair share: (\d+) prompt ubatches \((\d+) tokens, ([0-9.]+) s\), (\d+) decode steps \(([0-9.]+) s\)")


@pytest.fixture(autouse=True)
def create_server(tmp_path, monkeypatch):
    global server
    server = ServerPreset.tinyllama2()
    server.n_ctx = 8192
    server.n_slots = 2
    server.n_batch = N_UBATCH
    server.n_ubatch = N_UBATCH
    server.n_predict = -1
    server.temperature = 0.0
    server.server_continuous_batching = True
    server.server_slots = True
    server.log_path = str(tmp_path / "server.log")
    monkeypatch.setenv("LLAMA_PREFILL_ISOLATE", "1")
    monkeypatch.setenv("LLAMA_PREFILL_FAIR_LOG", "1")
    monkeypatch.delenv("LLAMA_PREFILL_FAIR_SHARE", raising=False)
    monkeypatch.delenv("LLAMA_PREFILL_SLICE_LAYERS", raising=False)


def complete(prompt, n_predict, id_slot, n_probs=0):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "ignore_eos": True,
        "temperature": 0.0,
        "cache_prompt": False,
        "id_slot": id_slot,
        "n_probs": n_probs,
    }, timeout=300)
    assert res.status_code == 200
    return res.body


def run_pair():
    """A starts generating, then B's long prompt is read while A generates. Returns (A, B, batches)."""
    out = {}

    def run_a():
        out["a"] = complete(SHORT_PROMPT, N_GEN_A, 0)

    ta = threading.Thread(target=run_a)
    ta.start()
    # B arrives once A has started generating
    deadline = time.time() + 60
    while time.time() < deadline:
        slots = server.make_request("GET", "/slots").body
        a = next(s for s in slots if s["id"] == 0)
        if a["is_processing"] and a["next_token"][0]["n_decoded"] > 0:
            break
        time.sleep(0.001)
    out["b"] = complete(LONG_PROMPT, N_GEN_B, 1, N_PROBS_B)
    ta.join()
    return out["a"], out["b"], read_batches()


def read_batches():
    with open(server.log_path) as f:
        return [tuple(int(x) for x in m.groups()) for m in map(LOG_RE.search, f) if m]


def prompt_window(batches):
    """The batches from B's first prompt ubatch to its last one (B's ubatches are full: N_UBATCH prompt tokens)."""
    idx = [i for i, (n, p, g) in enumerate(batches) if p == N_UBATCH]
    assert len(idx) >= 10, f"B's prompt should take many ubatches, got {len(idx)}"
    return batches[idx[0]:idx[-1] + 1]


def b_bytes(b):
    # the first token and its top probabilities, read from the prompt's last logits
    return json.dumps([b["content"], b["completion_probabilities"]], sort_keys=True)


def test_fair_share_off_starves_the_generating_slot():
    # the knob off (production today): B's prompt ubatches run back to back, A's answer stops meanwhile
    global server
    server.start()
    a, b, batches = run_pair()
    win = prompt_window(batches)
    assert all(p > 0 and g == 0 for (n, p, g) in win), "with the knob off a prompt owns every step until it is read"
    # A was generating before B's prompt and still is after it: it waited the whole read
    i0 = batches.index(win[0])
    assert any(g > 0 for (n, p, g) in batches[:i0])
    assert any(g > 0 for (n, p, g) in batches[i0 + len(win):])
    assert a["tokens_predicted"] == N_GEN_A
    assert b["tokens_predicted"] == N_GEN_B


@pytest.mark.parametrize("share", ["0.01", "0.5", "0.75"])
def test_fair_share_decodes_between_prompt_ubatches_same_bytes(share, monkeypatch):
    global server
    # reference: knob off, the same pair, and each request alone
    server.start()
    a_off, b_off, _ = run_pair()
    a_solo = complete(SHORT_PROMPT, N_GEN_A, 0)["content"]
    b_solo = b_bytes(complete(LONG_PROMPT, N_GEN_B, 1, N_PROBS_B))
    server.stop()

    monkeypatch.setenv("LLAMA_PREFILL_FAIR_SHARE", share)
    server.start()
    a_on, b_on, batches = run_pair()
    win = prompt_window(batches)

    n_prompt = sum(1 for (n, p, g) in win if p > 0)
    n_decode = sum(1 for (n, p, g) in win if p == 0 and g > 0)
    # a prompt batch never carries a decode token (isolation is kept) ...
    assert all(g == 0 for (n, p, g) in win if p > 0)
    # ... and A gets a decode step after every one of B's prompt ubatches: never two prompt batches in a row
    for (x, y) in zip(win, win[1:]):
        assert not (x[1] > 0 and y[1] > 0), f"two prompt batches in a row: {x} {y}"
    assert n_decode >= n_prompt - 1
    print(f"share {share}: {n_prompt} prompt ubatches, {n_decode} decode steps between them")

    # bytes: every answer equals the knob-off run and the request alone
    assert a_on["content"] == a_off["content"] == a_solo
    assert b_bytes(b_on) == b_bytes(b_off) == b_solo
    assert len(b_on["completion_probabilities"][0]["top_logprobs"]) == N_PROBS_B
    assert a_on["tokens_predicted"] == N_GEN_A and b_on["tokens_predicted"] == N_GEN_B

    # the split follows the share: the decoders get max(s, D/(T+D)) of the time, s itself or, when s is smaller, the
    # one decode step (D) owed after every prompt ubatch (T). The summary line when the turns end has both times.
    with open(server.log_path) as f:
        summaries = [m for m in map(SUMMARY_RE.search, f) if m]
    assert summaries, "the summary line when the turns end"
    n_pp, _, t_pp, n_dec, t_dec = summaries[-1].groups()
    n_pp, n_dec, t_pp, t_dec = int(n_pp), int(n_dec), float(t_pp), float(t_dec)
    T, D = t_pp / n_pp, t_dec / n_dec
    s = float(share)
    frac = t_dec / (t_pp + t_dec)
    expect = max(s, D / (T + D))
    print(f"share {share}: decode time {frac:.3f} of the turns, expected {expect:.3f} (T {T*1e3:.1f} ms, D {D*1e3:.1f} ms)")
    # the decoders stop at most one decode step past the share; the last prompt ubatch has no decode turn after it.
    # 0.02 for timer noise.
    t_all = t_pp + t_dec
    lo, hi = expect - T / t_all - 0.02, expect + D / t_all + 0.02
    assert lo <= frac <= hi, f"decode share {frac:.3f}, expected {expect:.3f} ({lo:.3f}-{hi:.3f})"
    # (0.5 and 0.75 tell a dropped or inverted s/(1-s) factor apart: both would give 0.5)
    if s < 0.8 * D / (T + D):
        # only the owed step: one decode step per prompt ubatch, no more
        assert n_decode <= n_prompt + 1, f"{n_decode} decode steps for {n_prompt} prompt ubatches"
    elif s > 1.25 * D / (T + D):
        # more than the owed step: the share's extra steps
        assert n_decode >= n_prompt + 2, f"{n_decode} decode steps for {n_prompt} prompt ubatches"
