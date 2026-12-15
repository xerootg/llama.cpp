import glob
import os
import struct

import pytest
from utils import *

server = ServerPreset.tinyllama2()

PROMPT_A = "Once upon a time there was a little girl named Lily. She loved to play in the park with her red ball and her dog Max."
PROMPT_B = "The sun was hot and the sky was blue. Tom went to the beach with his mom and dad to build a big sand castle."


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    # the default keeps 20% of the file system free; a CI runner's temp drive can be fuller than that
    # (the Windows runner: about 25 GiB free of 150), then every write is refused and these tests fail
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK_MIN_FREE_PCT", "0")
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.cache_ram = 0  # disk tier only
    server.temperature = 0.0
    server.n_predict = 16


def disk_files(path):
    return sorted(glob.glob(os.path.join(path, "pc-*.bin")))


def complete(prompt):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body


# stream_mib = 0: every state is written from the slot to the file; 1024: the small states are copied to RAM first
@pytest.mark.parametrize("stream_mib", [0, 1024])
def test_prompt_cache_disk_restore(tmp_path, monkeypatch, stream_mib):
    global server
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK", str(tmp_path))
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK_STREAM_MIB", str(stream_mib))
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK_QUEUE", "0")  # write on the caller, so the file is there for the next request
    server.start()

    res_a = complete(PROMPT_A)
    n_prompt = res_a["timings"]["prompt_n"]
    assert disk_files(tmp_path) == []

    # the only slot takes prompt B, prompt A goes to disk
    complete(PROMPT_B)
    assert len(disk_files(tmp_path)) == 1

    # prompt A comes back from disk: the same output, only the last token is evaluated again
    res_a2 = complete(PROMPT_A)
    assert res_a2["timings"]["prompt_n"] < n_prompt
    assert res_a2["content"] == res_a["content"]

    # the restored file is deleted, prompt B is now on disk
    assert len(disk_files(tmp_path)) == 1


def test_prompt_cache_disk_min_free(tmp_path, monkeypatch):
    global server
    # no file system has 100% free: the entry is dropped and the request still succeeds
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK", str(tmp_path))
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK_QUEUE", "0")
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK_MIN_FREE_PCT", "100")
    server.start()

    complete(PROMPT_A)
    complete(PROMPT_B)
    assert disk_files(tmp_path) == []
    assert glob.glob(os.path.join(tmp_path, "pc-*.tmp")) == []


def test_prompt_cache_disk_corrupt(tmp_path, monkeypatch):
    global server
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK", str(tmp_path))
    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK_QUEUE", "0")
    server.start()

    res_a = complete(PROMPT_A)
    complete(PROMPT_B)

    # flip a byte in the state of prompt A: the restore reads it into the slot, then fails on the checksum
    files = disk_files(tmp_path)
    assert len(files) == 1
    with open(files[0], "r+b") as f:
        f.seek(os.path.getsize(files[0]) // 2)
        b = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([b[0] ^ 0x5a]))

    # the slot is cleared and prompt A is evaluated again
    res_a2 = complete(PROMPT_A)
    assert res_a2["timings"]["prompt_n"] == res_a["timings"]["prompt_n"]
    assert res_a2["content"] == res_a["content"]
    assert not os.path.exists(files[0])


def test_prompt_cache_disk_old_format(tmp_path, monkeypatch):
    global server
    # a file of format version 4 ("LPCD", 4), the blob hashes were in the header then
    old = os.path.join(tmp_path, "pc-00000000000000ff.bin")
    with open(old, "wb") as f:
        f.write(struct.pack("<II", 0x4443504c, 4) + bytes(4096 - 8))

    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DISK", str(tmp_path))
    server.start()

    assert not os.path.exists(old)

    res = complete(PROMPT_A)
    assert res["timings"]["prompt_n"] > 1
