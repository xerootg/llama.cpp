import pytest
from utils import *

# --ctx-per-slot: slots with their own context size, see "Slots with their own context size" in the server README

server = ServerPreset.tinyllama2()

# about 226 tokens
SHORT_TEXT = """
Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.
Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.
Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur.
""".strip()

N_SMALL = 256
N_LARGE = 512


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = None
    server.ctx_per_slot = [N_SMALL, N_LARGE]
    server.ctx_per_slot_headroom = 16
    server.temperature = 0.0
    server.n_predict = -1
    server.server_slots = True


def complete(data, key=None):
    headers = {"Authorization": f"Bearer {key}"} if key else None
    res = server.make_request("POST", "/completion", data=data, headers=headers)
    assert res.status_code == 200
    return res.body


KEY_TOP = "key-top"
KEY_LOW = "key-low"


@pytest.fixture
def client_classes(tmp_path, monkeypatch):
    # two client classes (patch 0055): the top one and a lower one
    path = tmp_path / "classes.txt"
    path.write_text(f"{KEY_TOP} 1 top\n{KEY_LOW} 0 low\n")
    monkeypatch.setenv("LLAMA_CLIENT_CLASSES", str(path))


def test_sizes_reported():
    global server
    server.start()

    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["total_slots"] == 2
    assert res.body["slots_n_ctx"] == [N_SMALL, N_LARGE]
    assert res.body["default_generation_settings"]["n_ctx"] == N_LARGE

    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert [s["n_ctx"] for s in sorted(res.body, key=lambda s: s["id"])] == [N_SMALL, N_LARGE]


def test_even_split_has_no_sizes_list():
    global server
    server.ctx_per_slot = None
    server.n_slots = 2
    server.n_ctx = 2*N_SMALL
    server.start()

    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert "slots_n_ctx" not in res.body
    assert res.body["default_generation_settings"]["n_ctx"] == N_SMALL


def test_smallest_slot_that_fits():
    global server
    server.start()

    # 8 prompt tokens + 32: the small slot
    res = complete({"prompt": "Hi how are you", "n_predict": 32})
    assert res["id_slot"] == 0

    # 226 prompt tokens + 64 does not fit in 256: the large slot
    res = complete({"prompt": SHORT_TEXT, "n_predict": 64})
    assert res["id_slot"] == 1
    assert res["timings"]["predicted_n"] == 64
    assert res["truncated"] is False


def test_move_on_outgrow():
    global server
    # the prompt fits in the small slot with the headroom; the answer fills it, moves to the large slot and goes on
    # until that one is full
    server.start()
    res = complete({"prompt": "Hi how are you", "n_predict": -1})
    assert res["id_slot"] == 1
    assert res["truncated"] is True
    n_prompt = res["timings"]["prompt_n"]
    assert res["timings"]["predicted_n"] == N_LARGE - n_prompt
    content_moved = res["content"]

    # the slot it left holds a copy of the conversation as it was when it moved: the same prompt reuses it there
    res = complete({"prompt": "Hi how are you", "n_predict": 8})
    assert res["id_slot"] == 0
    assert res["timings"]["cache_n"] == n_prompt - 1

    # the same answer as in a slot that was large from the start
    server.stop()
    server.ctx_per_slot = [N_LARGE, N_LARGE]
    server.start()
    res = complete({"prompt": "Hi how are you", "n_predict": -1})
    assert res["content"] == content_moved


def test_no_larger_slot_free():
    global server
    # the large slot is busy for longer than the small one takes to fill: the small one stops at its end, as without
    # --ctx-per-slot
    server.start()
    tasks = [
        (complete, ({"prompt": "Hi how are you", "n_predict": 400, "id_slot": 1},)),
        (complete, ({"prompt": "Hello there", "n_predict": -1},)),
    ]
    res_large, res_small = parallel_function_calls(tasks)
    assert res_large["id_slot"] == 1
    assert res_large["timings"]["predicted_n"] == 400
    assert res_small["id_slot"] == 0
    assert res_small["truncated"] is True
    assert res_small["timings"]["prompt_n"] + res_small["timings"]["predicted_n"] == N_SMALL


def test_prefix_moves_to_larger_slot():
    global server
    server.start()

    # the start of a conversation fits in the small slot
    prefix = SHORT_TEXT[:len(SHORT_TEXT)//2]
    res = complete({"prompt": prefix, "n_predict": 8})
    assert res["id_slot"] == 0
    n_prefix = res["timings"]["prompt_n"]

    # its continuation does not: it goes to the large slot with the prefix copied there, not computed again
    res = complete({"prompt": SHORT_TEXT, "n_predict": 64})
    assert res["id_slot"] == 1
    assert res["timings"]["prompt_n"] <= res["tokens_evaluated"] - n_prefix + 4
    assert res["timings"]["predicted_n"] == 64


def test_parallel_must_match():
    global server
    server.n_slots = 3
    with pytest.raises(Exception):
        server.start(timeout_seconds=10)


def test_single_slot():
    global server
    # one value: one slot of that size, as -c N --parallel 1
    server.ctx_per_slot = [N_SMALL]
    server.start()

    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert res.body["total_slots"] == 1
    assert res.body["slots_n_ctx"] == [N_SMALL]

    res = complete({"prompt": "Hi how are you", "n_predict": -1})
    assert res["id_slot"] == 0
    assert res["truncated"] is True
    assert res["timings"]["prompt_n"] + res["timings"]["predicted_n"] == N_SMALL


def test_move_keeps_reserved_slot(client_classes, monkeypatch):
    global server
    # LLAMA_SLOT_RESERVE=1 keeps the last free slot for the top class: a lower-class conversation that fills its slot
    # does not move into it, it stops as without --ctx-per-slot
    monkeypatch.setenv("LLAMA_SLOT_RESERVE", "1")
    server.start()

    res = complete({"prompt": "Hi how are you", "n_predict": -1}, KEY_LOW)
    assert res["id_slot"] == 0
    assert res["truncated"] is True
    assert res["timings"]["prompt_n"] + res["timings"]["predicted_n"] == N_SMALL

    # the top class moves
    res = complete({"prompt": "Hello there", "n_predict": -1}, KEY_TOP)
    assert res["id_slot"] == 1
    assert res["truncated"] is True
    assert res["timings"]["cache_n"] + res["timings"]["prompt_n"] + res["timings"]["predicted_n"] == N_LARGE


def test_top_class_slot_goes_last(client_classes):
    global server
    # a slot that holds a top-class conversation is taken by a lower class only when no other slot is free, even when
    # it is the smallest that fits (patch 0055)
    server.start()

    res = complete({"prompt": "Hi how are you", "n_predict": 8}, KEY_TOP)
    assert res["id_slot"] == 0

    res = complete({"prompt": "Once upon a time there was a little girl named Lily who loved to play", "n_predict": 8}, KEY_LOW)
    assert res["id_slot"] == 1
