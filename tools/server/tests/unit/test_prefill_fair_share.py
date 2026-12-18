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
# which come from the prompt ubatches alone.
N_GEN_B = 1
N_PROBS_B = 10

LOG_RE = re.compile(r"prefill fair log: batch of (\d+) tokens: (\d+) prompt, (\d+) generating slots")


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


@pytest.mark.parametrize("share", ["0.01", "0.5"])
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

    with open(server.log_path) as f:
        log = f.read()
    assert "prefill fair share: " in log # the summary line when the turns end
