// The expert store's two remote tiers, each next to a server without boxes: the logits of a decode step must not depend
// on whether boxes are configured, nor on which of the tiers serves it.
//
// With the split GEMV (LLAMA_EXPERT_STORE_SPLIT=1) a decode step looks each MoE layer's experts up early: those
// already in the bank compute while the misses are read. With boxes configured (LLAMA_EXPERT_STORE_REMOTE_CONFIG) the
// single-token tier, for a step of one token, leaves the misses a box holds out of that read and sends them to the box;
// a row that is not back by the deadline, or not all numbers, is computed locally by the late matmul. A step of N
// tokens (LLAMA_EXPERT_STORE_SPLIT_COLS=1, N from LLAMA_EXPERT_STORE_SPLIT_COLS_MIN up to 8, 8 experts used per token)
// takes the split columns path, and with LLAMA_EXPERT_STORE_REMOTE_COLS=1 the batched tier as well: one request per
// box per layer with the (expert, token) pairs.
//
// Two fixes had no test:
// - "the batched remote tier no longer turns the single-token tier off": LLAMA_EXPERT_STORE_REMOTE_COLS=1 used to
//   mean that a one-token step read every expert locally.
// - "boxes on no longer turn the N-token split off": with boxes configured and that flag unset, a step of several
//   tokens kept the single lookup, its misses read under the decoders.
//
// The test builds the tiny llama MoE of test-moe-bank-invariant with 8 experts used per token (32 experts, 2 layers,
// Q4_K experts, hidden size 768) and its K3XS store. For 1, 2, 3 and 4 sequences it runs a prompt of 6 tokens per
// sequence and 3 greedy steps of one token per sequence: steps of 1, 2, 3, 4 and 6 tokens, every one on the split (a
// step of up to 32 tokens selects at most the 32 experts of a layer, which these banks hold). The bank has 40, 36 or 33
// slots for the 64 experts of the two layers, so the steps have misses. Each bank size gets three runs, each a fresh
// context of the same model with the switches set between them:
//   1. no boxes: the reference,
//   2. a box, LLAMA_EXPERT_STORE_REMOTE_COLS unset: one-token steps use the single-token tier, the others the split
//      with local misses,
//   3. a box, LLAMA_EXPERT_STORE_REMOTE_COLS=1: the steps of several tokens use the batched tier as well.
// The box is a thread of the test process on the loopback interface. It holds every expert, takes every pair it is
// offered and answers every row NaN, so each remote row is refused and computed locally. Every logit vector must equal
// the reference's bytewise, and the references of the three bank sizes must be equal. The cache's log and the box's
// counters must show that the paths ran: the split for every step, no step sent to the prefill bank or the host path, a
// request of one token in runs 2 and 3, requests of several tokens only in run 3 (one per layer step of several tokens,
// with a row for every pair the cache posted), and no late-matmul slot lost.
//
// The prefill bank is off: every step has to fit the decode slots anyway, and on a host with large pages the bank's
// landing area cannot be mapped.
// CI has no GPU and does not run this test (label backend): run it on a CUDA host by hand. It skips without a device
// that registers host banks.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "../src/llama-moe-remote.h" // the wire of the boxes, and the readers of the two files the test writes

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

static const uint32_t N_VOCAB  = 64;
static const uint32_t N_EMBD   = 768; // the experts' input (the K of gate and up) and output (the rows of down)
static const uint32_t N_FF     = 256;
static const uint32_t N_HEAD   = 8;
static const uint32_t N_LAYER  = 2;
static const uint32_t N_EXPERT = 32;
static const uint32_t N_USED   = 8;    // the split columns path needs 8
static const ggml_type EXP_TYPE = GGML_TYPE_Q4_K;
static const size_t   ALIGN    = 4096;

static const int PROMPT_LEN = 6;       // tokens per sequence, one step per sequence
static const int N_DECODE   = 3;       // greedy steps after the prompts, one token per sequence in each
static const int MAX_SEQ    = 4;
static const size_t BANK_SLOTS[] = { 40, 36, 33 };
static const char * const RUN_NAMES[] = { "no boxes", "a box, REMOTE_COLS unset", "a box, REMOTE_COLS=1" };

static void set_env(const char * k, const char * v) { setenv(k, v, 1); }

static uint64_t fnv1a(const void * p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ ((const uint8_t *) p)[i]) * 1099511628211ULL;
    }
    return h;
}

static size_t pad(size_t v, size_t a) { return (v + a - 1) / a * a; }

struct log_capture {
    std::mutex m;
    std::string text;
    bool echo = false;
};
static log_capture g_log;

static void log_cb(ggml_log_level level, const char * text, void *) {
    std::lock_guard<std::mutex> lock(g_log.m);
    g_log.text += text;
    if (g_log.echo || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int g_failures = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        printf("  FAIL: %s\n", what.c_str());
        g_failures++;
    }
}

// the F32 model from random weights, then the routed experts requantized to EXP_TYPE; the store holds those bytes
static void build_model_and_store(const std::filesystem::path & dir, const std::string & gguf_path, const std::string & store_path) {
    const std::string base_path = (dir / "base_f32.gguf").string();
    {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", "llama");
        gguf_set_val_u32(meta.get(), "llama.vocab_size", N_VOCAB);
        gguf_set_val_u32(meta.get(), "llama.context_length", 128);
        gguf_set_val_u32(meta.get(), "llama.embedding_length", N_EMBD);
        gguf_set_val_u32(meta.get(), "llama.feed_forward_length", N_FF);
        gguf_set_val_u32(meta.get(), "llama.block_count", N_LAYER);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count", N_HEAD);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", N_HEAD);
        gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(meta.get(), "llama.expert_count", N_EXPERT);
        gguf_set_val_u32(meta.get(), "llama.expert_used_count", N_USED);
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices = devs;
        auto set_data = [](ggml_tensor * t, void *) {
            std::mt19937 gen((uint32_t) std::hash<std::string>{}(t->name));
            // the router spreads the tokens over the experts; the rest small enough to keep the activations finite
            const bool router = strstr(t->name, "ffn_gate_inp") != nullptr;
            const bool norm   = strstr(t->name, "_norm") != nullptr;
            std::normal_distribution<float> dis(norm ? 1.0f : 0.0f, router ? 0.5f : (norm ? 0.0f : 0.05f));
            std::vector<float> buf(ggml_nelements(t));
            for (float & v : buf) {
                v = dis(gen);
            }
            ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
        };
        llama_model_ptr m(llama_model_init_from_user(meta.get(), set_data, nullptr, mparams));
        GGML_ASSERT(m != nullptr);
        llama_model_save_to_file(m.get(), base_path.c_str());
    }

    ggml_context * raw_ctx = nullptr;
    gguf_context_ptr src_g(gguf_init_from_file(base_path.c_str(), { false, &raw_ctx }));
    ggml_context_ptr src_ctx(raw_ctx);
    GGML_ASSERT(src_g != nullptr && src_ctx != nullptr);

    gguf_context_ptr dst_g(gguf_init_empty());
    gguf_set_kv(dst_g.get(), src_g.get());
    ggml_init_params gp = { (size_t) gguf_get_n_tensors(src_g.get()) * 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr dst_ctx(ggml_init(gp));

    // quantized experts by layer: [0] gate, [1] up, [2] down
    std::vector<std::vector<std::vector<uint8_t>>> q(N_LAYER, std::vector<std::vector<uint8_t>>(3));
    for (int i = 0; i < gguf_get_n_tensors(src_g.get()); ++i) {
        const char * name = gguf_get_tensor_name(src_g.get(), i);
        ggml_tensor * st = ggml_get_tensor(src_ctx.get(), name);
        GGML_ASSERT(st != nullptr);
        int il = -1, part = -1;
        for (uint32_t l = 0; l < N_LAYER && part < 0; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".ffn_";
            if (b + "gate_exps.weight" == name) { il = (int) l; part = 0; }
            if (b + "up_exps.weight"   == name) { il = (int) l; part = 1; }
            if (b + "down_exps.weight" == name) { il = (int) l; part = 2; }
        }
        ggml_tensor * nt = nullptr;
        if (part >= 0) {
            GGML_ASSERT(st->type == GGML_TYPE_F32);
            const int64_t n_per_row = st->ne[0];
            const int64_t nrows     = st->ne[1] * st->ne[2];
            std::vector<uint8_t> & out = q[il][part];
            out.resize(ggml_row_size(EXP_TYPE, n_per_row) * nrows);
            ggml_quantize_chunk(EXP_TYPE, (const float *) st->data, out.data(), 0, nrows, n_per_row, nullptr);
            nt = ggml_new_tensor(dst_ctx.get(), EXP_TYPE, ggml_n_dims(st), st->ne);
            nt->data = out.data();
        } else {
            nt = ggml_new_tensor(dst_ctx.get(), st->type, ggml_n_dims(st), st->ne);
            nt->data = st->data;
        }
        ggml_set_name(nt, name);
        gguf_add_tensor(dst_g.get(), nt);
    }
    GGML_ASSERT(gguf_write_to_file(dst_g.get(), gguf_path.c_str(), false));

    // K3XS v1: header, index at 4096, then per layer n_expert records of gate | up | down, each padded to 4096
    const size_t g_bytes = ggml_row_size(EXP_TYPE, N_EMBD) * N_FF;
    const size_t u_bytes = g_bytes;
    const size_t d_bytes = ggml_row_size(EXP_TYPE, N_FF) * N_EMBD;
    const size_t rec     = pad(g_bytes + u_bytes + d_bytes, ALIGN);
    const size_t recs_off = 2 * ALIGN;
    std::vector<uint8_t> f(recs_off + rec * N_EXPERT * N_LAYER, 0);
    auto put32 = [&](size_t off, uint32_t v) { memcpy(f.data() + off, &v, 4); };
    auto put64 = [&](size_t off, uint64_t v) { memcpy(f.data() + off, &v, 8); };
    memcpy(f.data(), "K3XS", 4);
    put32(4, 1);
    put32(8, N_LAYER);
    put32(12, N_EXPERT);
    put32(16, (uint32_t) ALIGN);
    put32(20, 64);
    put64(24, ALIGN);
    put64(32, recs_off);
    for (uint32_t l = 0; l < N_LAYER; ++l) {
        const size_t e = ALIGN + (size_t) l * 64;
        const size_t base = recs_off + (size_t) l * N_EXPERT * rec;
        put32(e + 0, l);
        put32(e + 4, EXP_TYPE);
        put32(e + 8, EXP_TYPE);
        put32(e + 12, EXP_TYPE);
        put64(e + 16, g_bytes);
        put64(e + 24, u_bytes);
        put64(e + 32, d_bytes);
        put64(e + 40, rec);
        put64(e + 48, base);
        for (uint32_t x = 0; x < N_EXPERT; ++x) {
            uint8_t * r = f.data() + base + (size_t) x * rec;
            memcpy(r,                     q[l][0].data() + (size_t) x * g_bytes, g_bytes);
            memcpy(r + g_bytes,           q[l][1].data() + (size_t) x * u_bytes, u_bytes);
            memcpy(r + g_bytes + u_bytes, q[l][2].data() + (size_t) x * d_bytes, d_bytes);
        }
    }
    std::ofstream out(store_path, std::ios::binary | std::ios::trunc);
    out.write((const char *) f.data(), (std::streamsize) f.size());
    GGML_ASSERT(out.good());
}

static size_t record_bytes() {
    return pad(ggml_row_size(EXP_TYPE, N_EMBD) * N_FF * 2 + ggml_row_size(EXP_TYPE, N_FF) * N_EMBD, ALIGN);
}

static ggml_backend_reg_t gpu_host_bank_reg() {
    for (const char * name : { "CUDA", "ROCm" }) {
        if (ggml_backend_reg_t reg = ggml_backend_reg_by_name(name)) {
            return reg;
        }
    }
    return nullptr;
}

static bool cuda_prefill_bank_available() {
#if defined(__linux__)
    ggml_backend_reg_t reg = gpu_host_bank_reg();
    if (reg == nullptr) {
        return false;
    }
    auto * from_ptr = (ggml_backend_buffer_t (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_bank_buffer_from_ptr");
    auto * pf_ptr   = ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_prefill_bank_buffer_from_ptr");
    if (from_ptr == nullptr || pf_ptr == nullptr) {
        return false;
    }
    const size_t n = 1u << 20;
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return false;
    }
    memset(p, 0, n);
    ggml_backend_buffer_t b = from_ptr(p, n);
    const bool ok = b != nullptr;
    if (b != nullptr) {
        ggml_backend_buffer_free(b);
    }
    munmap(p, n);
    return ok;
#else
    return false;
#endif
}

// the prompt of sequence seq when n_seq sequences run: distinct for every sequence, so they route to other experts
static llama_token prompt_token(int n_seq, int seq, int j) {
    return (llama_token) ((3 + 7*j + 11*seq + 13*n_seq) % (int) N_VOCAB);
}

static llama_token argmax(const std::vector<float> & v) {
    llama_token best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
            best = (llama_token) i;
        }
    }
    return best;
}

static std::vector<std::string> schedule_labels() {
    std::vector<std::string> labels;
    for (int n_seq = 1; n_seq <= MAX_SEQ; ++n_seq) {
        const std::string c = std::to_string(n_seq) + (n_seq == 1 ? " sequence" : " sequences");
        for (int i = 0; i < n_seq; ++i) {
            labels.push_back(c + ", prompt of sequence " + std::to_string(i));
        }
        for (int s = 0; s < N_DECODE; ++s) {
            for (int i = 0; i < n_seq; ++i) {
                labels.push_back(c + ", decode step " + std::to_string(s) + ", sequence " + std::to_string(i));
            }
        }
    }
    return labels;
}

#if defined(__linux__)
// ---------------------------------------------------------------------------------------------------------------------
// the box

static const int BOX_ROWS        = 32;       // pairs per layer it takes at most (the wire's most), so a request carries every token of its step that has a pair
static const int BOX_DEADLINE_US = 50000;
static const int BOX_TRIP        = 1000000;  // a refused reply counts as a missed deadline: the breaker must not trip

struct box_stats {
    uint64_t connects = 0;        // links the engine made
    uint64_t bad      = 0;        // requests that are not the window-nd wire
    uint64_t by_ntok[9] = {};     // requests by the ntok of their header (1..8)
    uint64_t rows_one   = 0;      // rows asked for by the requests of one token: the single-token tier
    uint64_t rows_multi = 0;      // by those of several tokens: the batched tier
    uint64_t requests() const {   // in all
        uint64_t n = 0;
        for (int i = 1; i <= 8; ++i) {
            n += by_ntok[i];
        }
        return n;
    }
    uint64_t multi_token() const { // the requests of several tokens
        uint64_t n = 0;
        for (int i = 2; i <= 8; ++i) {
            n += by_ntok[i];
        }
        return n;
    }
};

// "a.b.c.d:port" of the loopback interface: the box listens there and the engine connects there
static std::string loopback_addr(int port) {
    in_addr a = {};
    a.s_addr = htonl(INADDR_LOOPBACK);
    char buf[INET_ADDRSTRLEN] = {};
    GGML_ASSERT(inet_ntop(AF_INET, &a, buf, sizeof buf) != nullptr);
    return std::string(buf) + ":" + std::to_string(port);
}

// the box holds every expert of every layer: "layer expert" lines
static std::string box_set() {
    std::string text;
    for (uint32_t l = 0; l < N_LAYER; ++l) {
        for (uint32_t e = 0; e < N_EXPERT; ++e) {
            text += std::to_string(l) + " " + std::to_string(e) + "\n";
        }
    }
    return text;
}

static std::string box_config(int port, const std::string & set_path) {
    return "defaults deadline_us=" + std::to_string(BOX_DEADLINE_US) + " trip=" + std::to_string(BOX_TRIP) + "\n"
           "box name=fake addr=" + loopback_addr(port) + " set=" + set_path + " rows=" + std::to_string(BOX_ROWS) + "\n";
}

// The box: a thread of this process with a listening socket on the loopback interface, speaking the window-nd wire of
// src/llama-moe-remote.h. A request is a header of 4 + 2*KND int32 { magic | k, ntok, seq, layer, (gid, tok) x KND },
// then the inputs of its ntok tokens (n_in floats each); the reply is k rows of n_out floats. Every row is NaN, which
// the engine refuses: the expert is read from the store and computed by the late matmul. One link at a time; the
// engine keeps its link for the life of its context.
struct fake_box {
    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> connects{0}; // read by the test while the box runs

    int         lfd  = -1;
    int         port = 0;
    std::thread th;

    // the box thread alone writes these: read them after halt()
    uint64_t rows_one   = 0;       // rows asked for by the requests of one token
    uint64_t rows_multi = 0;       // by those of several tokens
    uint64_t bad        = 0;       // requests that are not the wire above
    uint64_t by_ntok[9] = {};       // requests by the ntok of their header

    void start() {
        lfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        GGML_ASSERT(lfd >= 0);
        sockaddr_in a = {};
        a.sin_family      = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port        = 0; // the system picks a free port and this socket keeps it
        GGML_ASSERT(bind(lfd, (sockaddr *) &a, sizeof a) == 0);
        GGML_ASSERT(listen(lfd, 4) == 0);
        socklen_t len = sizeof a;
        GGML_ASSERT(getsockname(lfd, (sockaddr *) &a, &len) == 0);
        port = ntohs(a.sin_port);
        th = std::thread([this] { serve(); });
    }

    void halt() {
        stop.store(true);
        if (th.joinable()) {
            th.join();
        }
        if (lfd >= 0) {
            close(lfd);
            lfd = -1;
        }
    }
    ~fake_box() { halt(); }

    // the engine's client connects from its own thread: wait for the link (and a moment more, the client marks the
    // box usable right after its connect returns), so that the first step finds the box usable
    bool wait_connected(int ms) {
        for (int i = 0; i < ms && connects.load() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return connects.load() > 0;
    }

    box_stats stats() const {
        box_stats s;
        s.connects  = connects.load();
        s.rows_one  = rows_one;
        s.rows_multi = rows_multi;
        s.bad       = bad;
        for (int i = 0; i < 9; ++i) {
            s.by_ntok[i] = by_ntok[i];
        }
        return s;
    }

private:
    // false when the link is closed or broken. A receive that times out has seen no request yet: it tries again
    // until stop, so an idle link between two steps stays up.
    static bool recv_all(int fd, void * p, size_t n, const std::atomic<bool> & stop) {
        char * c = (char *) p;
        while (n > 0) {
            const ssize_t r = recv(fd, c, n, 0);
            if (r == 0) {
                return false; // the engine closed the link
            }
            if (r < 0) {
                if (errno == EINTR || ((errno == EAGAIN || errno == EWOULDBLOCK) && !stop.load())) {
                    continue;
                }
                return false; // stop was asked, or an error
            }
            c += r;
            n -= (size_t) r;
        }
        return true;
    }

    static bool send_all(int fd, const void * p, size_t n) {
        const char * c = (const char *) p;
        while (n > 0) {
            const ssize_t r = send(fd, c, n, MSG_NOSIGNAL);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                return false; // the engine is gone
            }
            c += r;
            n -= (size_t) r;
        }
        return true;
    }

    void serve() {
        while (!stop.load()) {
            pollfd p = { lfd, POLLIN, 0 };
            if (poll(&p, 1, 20) <= 0) {
                continue;
            }
            const int cfd = accept(lfd, nullptr, nullptr);
            if (cfd < 0) {
                continue;
            }
            connects.fetch_add(1);
            const int one = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            serve_link(cfd);
            close(cfd);
        }
    }

    void serve_link(int fd) {
        // a receive gives up after 100 ms and starts again: so stop is seen on an idle link as well
        const timeval tv = { 0, 100000 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        using remote_client = llama_moe_remote::remote_client;
        int32_t hdr[4 + 2*remote_client::KND];
        std::vector<float> x, reply;
        while (!stop.load()) {
            if (!recv_all(fd, hdr, sizeof hdr, stop)) {
                return; // the engine closed the link: its context is gone
            }
            const uint32_t word0 = (uint32_t) hdr[0];
            const int k     = (int) (word0 & 0xffffu);
            const int ntok  = hdr[1];
            const int layer = hdr[3];
            // the magic names the row order GGML_CUDA_BATCH_INVARIANT=1 computes; a global id is layer*n_expert + expert
            bool ok = (word0 & 0xffff0000u) == remote_client::ND_MAGIC_MOE && k >= 1 && k <= remote_client::KND &&
                      ntok >= 1 && ntok <= 8 && layer >= 0 && layer < (int) N_LAYER;
            for (int r = 0; ok && r < k; ++r) {
                const int32_t gid = hdr[4 + 2*r];
                const int32_t tok = hdr[5 + 2*r];
                ok = gid >= layer*(int32_t) N_EXPERT && gid < (layer + 1)*(int32_t) N_EXPERT && tok >= 0 && tok < ntok;
            }
            if (!ok) {
                bad++; // not the wire above: close the link, as a server does on a request it cannot read
                return;
            }
            x.resize((size_t) ntok*N_EMBD);
            if (!recv_all(fd, x.data(), x.size()*sizeof(float), stop)) {
                bad++; // the link closed inside a request
                return;
            }
            by_ntok[ntok]++;
            if (ntok == 1) {
                rows_one += (uint64_t) k;
            } else {
                rows_multi += (uint64_t) k;
            }
            reply.assign((size_t) k*N_EMBD, std::numeric_limits<float>::quiet_NaN());
            if (!send_all(fd, reply.data(), reply.size()*sizeof(float))) {
                return;
            }
        }
    }
};

// the test owns the store's switches: whatever the environment holds of them is ignored
static void unset_prefix(const char * prefix) {
    std::vector<std::string> names;
    for (char ** e = environ; *e != nullptr; ++e) {
        if (strncmp(*e, prefix, strlen(prefix)) == 0) {
            names.emplace_back(*e, strchr(*e, '='));
        }
    }
    for (const std::string & n : names) {
        unsetenv(n.c_str());
    }
}

static void write_text(const std::string & path, const std::string & text) {
    std::ofstream out(path, std::ios::trunc);
    out << text;
    GGML_ASSERT(out.good());
}

// the unsigned number that follows a key in the cache's log, -1 when the log has no such key or number
static int64_t log_after(const std::string & log, const std::string & key) {
    const size_t p = log.find(key);
    if (p == std::string::npos) {
        return -1;
    }
    size_t i = p + key.size();
    while (i < log.size() && log[i] == ' ') {
        i++;
    }
    if (i >= log.size() || !isdigit((unsigned char) log[i])) {
        return -1;
    }
    return (int64_t) strtoull(log.c_str() + i, nullptr, 10);
}

// the unsigned number that stands right before a key in the cache's log, -1 when there is none
static int64_t log_before(const std::string & log, const std::string & key) {
    const size_t p = log.find(key);
    if (p == std::string::npos) {
        return -1;
    }
    size_t i = p;
    while (i > 0 && isdigit((unsigned char) log[i - 1])) {
        i--;
    }
    if (i == p) {
        return -1;
    }
    return (int64_t) strtoull(log.c_str() + i, nullptr, 10);
}

struct run_result {
    std::vector<std::vector<float>> logits; // in the order of schedule_labels()
    std::string log;                        // the cache's log, load to exit statistics
    box_stats   box;                        // what the box saw; zeros without a box
    bool        box_connected = true;       // the box's link was up before the first step
};

// The schedule on a context, the prompts of every sequence distinct: for 1..MAX_SEQ sequences a prompt of
// PROMPT_LEN tokens per sequence (one step per sequence), then N_DECODE greedy steps of one token per sequence, all
// of them in one step. Returns the logit vectors in the order of schedule_labels(). With 8 experts used per token
// the steps have 1, 2, 3, 4 and PROMPT_LEN tokens.
static std::vector<std::vector<float>> decode_schedule(llama_context * ctx, int n_vocab) {
    std::vector<std::vector<float>> logits;
    auto logits_of = [&](int idx) {
        const float * lg = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(lg != nullptr);
        return std::vector<float>(lg, lg + n_vocab);
    };
    for (int n_seq = 1; n_seq <= MAX_SEQ; ++n_seq) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> next((size_t) n_seq);
        for (int i = 0; i < n_seq; ++i) {
            common_batch b(ctx);
            for (int j = 0; j < PROMPT_LEN; ++j) {
                b.add(prompt_token(n_seq, i, j), j, (llama_seq_id) i, j == PROMPT_LEN - 1);
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            logits.push_back(logits_of(PROMPT_LEN - 1));
            next[i] = argmax(logits.back());
        }
        // the decode steps: one token per sequence
        for (int s = 0; s < N_DECODE; ++s) {
            common_batch d(ctx);
            for (int i = 0; i < n_seq; ++i) {
                d.add(next[i], PROMPT_LEN + s, (llama_seq_id) i, true);
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, d.get()) == 0);
            for (int i = 0; i < n_seq; ++i) {
                logits.push_back(logits_of(i));
                next[i] = argmax(logits.back());
            }
        }
    }
    return logits;
}

// one run: a fresh context on the model and the whole schedule on it; with a box, the config file names this box's
// port and the switches in the environment say which tiers it serves
static run_result run(llama_model * model, size_t n_slots, const std::string & conf_path, const std::string & set_path, fake_box * box) {
    if (box != nullptr) {
        write_text(conf_path, box_config(box->port, set_path));
    }
    {
        std::lock_guard<std::mutex> lock(g_log.m);
        g_log.text.clear();
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 64;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_seq_max = MAX_SEQ;
    // n_slots + 1 records (the zero record) and half a record of slack
    cp.moe_cache_size = record_bytes() * (n_slots + 1) + record_bytes() / 2;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    run_result r;
    if (box != nullptr) {
        r.box_connected = box->wait_connected(10000);
    }
    r.logits = decode_schedule(ctx.get(), llama_vocab_n_tokens(llama_model_get_vocab(model)));
    ctx.reset(); // writes the exit statistics into the log and closes the box's link
    std::lock_guard<std::mutex> lock(g_log.m);
    r.log = g_log.text;
    return r;
}

// what the cache's log says about a run; -1 where the log has no such number
struct run_counts {
    int64_t slots = -1;          // slots of the bank (the zero record's slot)
    int64_t early = -1;          // early lookups in all
    int64_t one_token = -1;      // early lookups of one token
    int64_t cols[9] = {};        // layer steps of N tokens that took the split, N = 2..8
    int64_t slots_lost = -1;     // single-token tier: late-matmul slots a fallback read gave to another expert
    int64_t rows_placed = -1;    // remote rows the cache used
    int64_t nan_rows = -1;       // rows it refused
    int64_t batched_posted = -1; // N-token layer steps for which a request was posted
    int64_t pairs_posted = -1;
    int64_t pairs_late = -1;     // posted pairs computed by the late matmul after their row was refused
    int64_t n_tokens_steps() const {
        int64_t n = 0;
        for (int i = 2; i <= 8; ++i) {
            n += cols[i];
        }
        return n;
    }
};

static run_counts count(const run_result & r) {
    run_counts c;
    c.slots         = log_after(r.log, "the zero record is slot ");
    c.early         = log_after(r.log, "expert store: split GEMV: ");
    for (int n = 2; n <= 8; ++n) {
        c.cols[n] = log_after(r.log, "N" + std::to_string(n) + "=");
    }
    if (c.early >= 0) {
        c.one_token = c.early - c.n_tokens_steps();
    }
    c.slots_lost     = log_before(r.log, " late-matmul slots lost");
    c.rows_placed    = log_after(r.log, " rows per post, ");
    c.nan_rows       = log_after(r.log, " partial replies, ");
    c.batched_posted = log_after(r.log, " N-token layer steps, ");
    c.pairs_posted   = log_after(r.log, " routed pairs, ");
    c.pairs_late     = log_before(r.log, " computed late after a miss");
    return c;
}

// the paths really ran, from the cache's log and the box's counters
static void check_paths(const run_result & r, int run, size_t n_slots, const run_counts & ref) {
    const std::string name = "run " + std::to_string(run + 1) + " (" + RUN_NAMES[run] + ")";
    const std::string tags = " [" + std::to_string(n_slots) + " slots]";
    const auto has = [&](const char * s) { return r.log.find(s) != std::string::npos; };
    const run_counts c = count(r);

    check(has("split expert GEMV on"), name + tags + ": the split GEMV did not turn on");
    check(has("split columns enabled"), name + tags + ": the split columns did not turn on");
    check(!has("go to the prefill bank"), name + tags + ": an ubatch went to the prefill bank instead of the split");
    check(!has("take the host path"), name + tags + ": an ubatch took the host path");
    check(c.slots == (int64_t) n_slots, name + tags + ": the bank has " + std::to_string(c.slots) + " slots, not " + std::to_string(n_slots));
    if (c.early < 0 || c.one_token < 0) {
        check(false, name + tags + ": the cache's exit statistics are missing from the log");
        return;
    }
    // every width of the schedule took the split (the 6-token steps are the prompts)
    check(c.one_token > 0, name + tags + ": no step of one token took the split");
    for (int n = 2; n <= MAX_SEQ; ++n) {
        check(c.cols[n] > 0, name + tags + ": no step of " + std::to_string(n) + " tokens took the split");
    }
    check(c.cols[PROMPT_LEN] > 0, name + tags + ": no step of " + std::to_string(PROMPT_LEN) + " tokens took the split");
    if (run == 0) {
        check(!has("remote box"), name + tags + ": the reference run has a box");
        return;
    }
    // the same steps took the split as in the reference: the boxes turned nothing off
    bool same = c.early == ref.early && c.one_token == ref.one_token;
    for (int n = 2; n <= 8; ++n) {
        same = same && c.cols[n] == ref.cols[n];
    }
    check(same, name + tags + ": not the same steps took the split as without boxes (" + std::to_string(c.early) +
        " early lookups against " + std::to_string(ref.early) + ")");
    // both tiers share the boxes: a one-token step sends its misses whether or not REMOTE_COLS is set
    check(has("remote experts: single-token tier"), name + tags + ": the single-token tier is off");
    check(r.box_connected, name + tags + ": the box's link did not come up before the first step");
    check(r.box.bad == 0 && r.box.by_ntok[1] > 0, name + tags + ": the box received something that is not the window-nd wire, or no request of one token: "
        "the one-token steps read every miss locally");
    // every row the box answered was refused and computed locally
    check(c.rows_placed == 0, name + tags + ": the cache placed " + std::to_string(c.rows_placed) + " of the box's NaN rows");
    check(c.nan_rows > 0, name + tags + ": the cache counted no refused row");
    check(c.slots_lost == 0, name + tags + ": a fallback read took " + std::to_string(c.slots_lost) + " late-matmul slots");
    if (run == 1) {
        // without REMOTE_COLS the steps of several tokens send nothing: their misses are read locally
        check(r.box.multi_token() == 0, name + tags + ": the box received " + std::to_string(r.box.multi_token()) +
            " requests of several tokens without the batched tier");
        return;
    }
    // The batched tier. A layer step of 2, 3 or 4 tokens offers 16, 24 or 32 pairs and the box takes all of them, so
    // each of its requests carries the step's tokens: one per layer step of that width. (A prompt step offers 48: the
    // box takes the first 32, which span 4 to 6 of its columns, so its requests are not told apart by width.)
    check(has("remote experts BATCHED (window nd)"), name + tags + ": the batched tier is off");
    check(r.box.multi_token() > 0, name + tags + ": the box received no request of several tokens");
    for (int n = 2; n <= 3; ++n) {
        check(c.cols[n] > 0 && r.box.by_ntok[n] == (uint64_t) c.cols[n], name + tags + ": the box received " +
            std::to_string(r.box.by_ntok[n]) + " requests of " + std::to_string(n) + " tokens for " +
            std::to_string(c.cols[n]) + " layer steps of that width");
    }
    // what the cache says it posted is what the box got: a request for every layer step of several tokens, a row for
    // every pair (the prompt steps among them, which carry the rest of the pairs)
    check(c.batched_posted == (int64_t) r.box.multi_token(), name + tags + ": the cache posted a request for " +
        std::to_string(c.batched_posted) + " layer steps, the box received " + std::to_string(r.box.multi_token()) +
        " requests of several tokens");
    check(c.pairs_posted == (int64_t) r.box.rows_multi, name + tags + ": the cache posted " + std::to_string(c.pairs_posted) +
        " pairs, the box was asked for " + std::to_string(r.box.rows_multi) + " rows");
    int64_t pairs_decode = 0;
    for (int n = 2; n <= MAX_SEQ; ++n) {
        pairs_decode += c.cols[n] > 0 ? n*c.cols[n] : 0;
    }
    check(c.pairs_posted > pairs_decode, name + tags + ": " + std::to_string(c.pairs_posted) +
        " pairs were posted, the decode steps of several tokens alone have " + std::to_string(pairs_decode) +
        ": the prompt steps posted none");
    check(c.pairs_late == c.pairs_posted, name + tags + ": " + std::to_string(c.pairs_late) + " of " + std::to_string(c.pairs_posted) +
        " posted pairs were computed late after their refused row");
}
#endif

// the logit vectors of b against a's, bytewise; returns the number that differ and says which (the first few)
static int compare_logits(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b,
                          const std::vector<std::string> & labels, const std::string & what) {
    GGML_ASSERT(a.size() == b.size() && a.size() == labels.size());
    int diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) == 0) {
            continue;
        }
        diff++;
        if (diff <= 4) {
            float maxd = 0.0f;
            for (size_t v = 0; v < a[i].size(); ++v) {
                maxd = std::max(maxd, std::fabs(a[i][v] - b[i][v]));
            }
            printf("  MISMATCH %s: %s, max |diff| %g\n", what.c_str(), labels[i].c_str(), (double) maxd);
        }
    }
    if (diff > 4) {
        printf("  MISMATCH %s: %d logit vectors differ in all\n", what.c_str(), diff);
    }
    return diff;
}

static uint64_t digest(const std::vector<std::vector<float>> & logits) {
    uint64_t all = 14695981039346656037ULL;
    for (const std::vector<float> & v : logits) {
        all = fnv1a(v.data(), v.size()*sizeof(float)) ^ (all * 1099511628211ULL);
    }
    return all;
}

int main(int argc, char ** argv) {
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
#if !defined(__linux__)
    printf("test-moe-remote-tiers: the expert store needs Linux, skipping\n");
    return 0;
#else
    g_log.echo = getenv("TEST_MOE_TIERS_VERBOSE") != nullptr;
    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();

    // O_DIRECT reads: the store must not be on tmpfs
    const char * dir_env = getenv("TEST_MOE_TIERS_DIR");
    const std::filesystem::path dir = dir_env != nullptr ? std::filesystem::path(dir_env)
        : std::filesystem::current_path() / ("test-moe-remote-tiers-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const std::string dir_text = dir.string();
    const std::string gguf_path  = (dir / "moe.gguf").string();
    const std::string store_path = (dir / "moe.k3xs").string();
    const std::string set_path   = (dir / "box.set").string();
    const std::string conf_path  = (dir / "boxes.conf").string();
    if (dir_text.find_first_of(" \t") != std::string::npos) {
        printf("test-moe-remote-tiers: FAILED, the test directory must not contain blanks (the box config is blank-separated): %s\n",
            dir_text.c_str());
        return 1;
    }

    // the box's two files, read back with the engine's own readers (so a run without a GPU checks them too)
    write_text(set_path, box_set());
    {
        std::vector<uint64_t> mask((size_t) N_LAYER*N_EXPERT, 0);
        size_t n_added = 0, n_skipped = 0;
        std::string err;
        const bool ok = llama_moe_remote_read_set(set_path, 0, N_LAYER, N_EXPERT, mask, n_added, n_skipped, err) &&
                        n_added == (size_t) N_LAYER*N_EXPERT && n_skipped == 0;
        check(ok, "the box's set file does not read as every expert of every layer: " + err);
    }
    {
        std::vector<llama_moe_remote_box_cfg> boxes;
        std::string err;
        const bool ok = llama_moe_remote_parse_config(box_config(1, set_path), boxes, err) && boxes.size() == 1 &&
                        boxes[0].addr == loopback_addr(1) && boxes[0].set == set_path && boxes[0].rows == BOX_ROWS &&
                        boxes[0].deadline_us == BOX_DEADLINE_US && boxes[0].trip == BOX_TRIP;
        check(ok, "the box's config does not parse as written: " + err);
    }
    if (g_failures != 0) {
        if (dir_env == nullptr) {
            std::filesystem::remove_all(dir);
        }
        printf("test-moe-remote-tiers: FAILED (%d)\n", g_failures);
        return 1;
    }
    printf("test-moe-remote-tiers: the box's config and set files read back as written (one box, %u experts)\n", N_LAYER*N_EXPERT);

    // The expert store fills the bank from a hook that runs when the selected experts reach a lookup in another split
    // than the router's: the GPU computes the spine, the bank serves it. A CPU-only build has one split, the hook never
    // sees the ids and the bank stays empty, so there is nothing to compare without a GPU.
    if (!cuda_prefill_bank_available()) {
        printf("test-moe-remote-tiers: no CUDA/ROCm device that registers host banks, skipping (the expert store needs a GPU split)\n");
        if (dir_env == nullptr) {
            std::filesystem::remove_all(dir);
        }
        return 0;
    }

    // the test owns the store's switches; the CUDA backend reads its own once, before the first graph
    unset_prefix("LLAMA_EXPERT_STORE_");
    set_env("LLAMA_EXPERT_STORE", store_path.c_str());
    set_env("LLAMA_EXPERT_STORE_NO_WARM", "1");
    // no prefill bank: every step of this test has to fit the decode slots (a step that did not would take the host
    // path, which the log check refuses), and the bank's landing area is mapped at an offset aligned only to the
    // record, which fails on a host whose page size is larger than that
    set_env("LLAMA_EXPERT_STORE_PREFILL_BANK", "0");
    set_env("LLAMA_EXPERT_STORE_SPLIT", "1");
    set_env("LLAMA_EXPERT_STORE_SPLIT_COLS", "1");
    set_env("LLAMA_EXPERT_STORE_SPLIT_COLS_MIN", "2");
    set_env("GGML_CUDA_BATCH_INVARIANT", "1");
    // GGML_CUDA_BI_FUSE is left as the environment has it (1 runs the fused one-column variants as well)

    build_model_and_store(dir, gguf_path, store_path);

    llama_model_params mp = llama_model_default_params();
    const llama_model_tensor_buft_override cpu_exps[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    // the routed experts in a plain host buffer (not the CPU repack one): the cache serves only host-resident experts
    mp.tensor_buft_overrides = cpu_exps;
    mp.use_extra_bufts = false;
    mp.n_gpu_layers = 99;
    llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mp));
    GGML_ASSERT(model != nullptr);
    printf("test-moe-remote-tiers: %s, batch-invariant, %u experts (%u used), %s experts, record %zu bytes; prompts of %d tokens, "
        "%d decode steps; steps of 1, 2, 3, 4 and %d tokens\n",
        ggml_backend_reg_name(gpu_host_bank_reg()), N_EXPERT, N_USED, ggml_type_name(EXP_TYPE), record_bytes(), PROMPT_LEN, N_DECODE, PROMPT_LEN);

    const std::vector<std::string> labels = schedule_labels();
    std::vector<run_result> refs;   // the reference of every bank size
    for (size_t n_slots : BANK_SLOTS) {
        printf("bank of %zu slots:\n", n_slots);
        run_result runs[3];
        runs[0] = run(model.get(), n_slots, conf_path, set_path, nullptr);
        set_env("LLAMA_EXPERT_STORE_REMOTE_CONFIG", conf_path.c_str());
        {
            fake_box box;
            box.start();
            runs[1] = run(model.get(), n_slots, conf_path, set_path, &box);
            box.halt();
            runs[1].box = box.stats();
        }
        set_env("LLAMA_EXPERT_STORE_REMOTE_COLS", "1");
        {
            fake_box box;
            box.start();
            runs[2] = run(model.get(), n_slots, conf_path, set_path, &box);
            box.halt();
            runs[2].box = box.stats();
        }
        unsetenv("LLAMA_EXPERT_STORE_REMOTE_COLS");
        unsetenv("LLAMA_EXPERT_STORE_REMOTE_CONFIG");

        const run_counts counts[3] = { count(runs[0]), count(runs[1]), count(runs[2]) };
        for (int k = 0; k < 3; ++k) {
            const run_counts & c = counts[k];
            printf("  run %d, %-28s digest %016" PRIx64 ": split lookups %lld of one token, %lld of 2, %lld of 3, %lld of 4, %lld of %d tokens; "
                "the box got %llu requests (%llu of one token, %llu of several) and answered %llu rows\n",
                k + 1, RUN_NAMES[k], digest(runs[k].logits), (long long) c.one_token, (long long) c.cols[2], (long long) c.cols[3],
                (long long) c.cols[4], (long long) c.cols[PROMPT_LEN], PROMPT_LEN, (unsigned long long) runs[k].box.requests(),
                (unsigned long long) runs[k].box.by_ntok[1], (unsigned long long) runs[k].box.multi_token(),
                (unsigned long long) (runs[k].box.rows_one + runs[k].box.rows_multi));
        }
        for (int k = 0; k < 3; ++k) {
            check_paths(runs[k], k, n_slots, counts[0]);
        }
        // the comparison: every logit vector of each run against the reference's, bytewise
        for (int k = 1; k < 3; ++k) {
            const std::string what = "run " + std::to_string(k + 1) + " against the reference, " + std::to_string(n_slots) + " slots";
            const int diff = compare_logits(runs[0].logits, runs[k].logits, labels, what);
            check(diff == 0, what + ": " + std::to_string(diff) + " of " + std::to_string(labels.size()) + " logit vectors differ");
        }
        // the bank size must not change the reference either
        for (size_t b = 0; b < refs.size(); ++b) {
            const std::string what = std::to_string(n_slots) + " slots against " + std::to_string(BANK_SLOTS[b]) + " slots, both without boxes";
            const int diff = compare_logits(refs[b].logits, runs[0].logits, labels, what);
            check(diff == 0, what + ": " + std::to_string(diff) + " of " + std::to_string(labels.size()) + " logit vectors differ");
        }
        refs.push_back(runs[0]);
    }

    model.reset();
    if (dir_env == nullptr) {
        std::filesystem::remove_all(dir);
    }
    if (g_failures != 0) {
        printf("test-moe-remote-tiers: FAILED (%d)\n", g_failures);
        return 1;
    }
    printf("test-moe-remote-tiers: OK, %zu logit vectors bit-identical without boxes, with the single-token tier, with both tiers, "
        "and at %zu bank sizes\n", labels.size(), sizeof(BANK_SLOTS)/sizeof(BANK_SLOTS[0]));
    return 0;
#endif
}
