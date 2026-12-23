// The expert store's two remote tiers, each next to a server without boxes: when the boxes' rows are refused, the
// logits of a decode step must not depend on whether boxes are configured, nor on which of the tiers serves it; when
// the boxes' rows are accepted, they must reach the output.
//
// With the split GEMV (LLAMA_EXPERT_STORE_SPLIT=1) a decode step looks each MoE layer's experts up early: those
// already in the bank compute while the misses are read. With boxes configured (LLAMA_EXPERT_STORE_REMOTE_CONFIG) the
// single-token tier, for a step of one token, leaves the misses a box holds out of that read and sends them to the box;
// a row that is not back by the deadline, or not all finite, is computed locally by the late matmul. A step of N
// tokens (LLAMA_EXPERT_STORE_SPLIT_COLS=1, N from LLAMA_EXPERT_STORE_SPLIT_COLS_MIN up to 8, 8 experts used per token)
// takes the split columns path with its misses read locally, and with LLAMA_EXPERT_STORE_REMOTE_MULTI=1 the batched
// tier as well: one request per box per layer with the (expert, token) pairs. LLAMA_EXPERT_STORE_REMOTE_COLS=1 is the
// older form of the batched tier, which turns the single-token tier off; this test does not run it.
//
// Three fixes had no test:
// - "boxes on no longer turn the N-token split off": with boxes configured and the batched tier's variable unset, a
//   step of several tokens kept the single lookup, its misses read under the decoders.
// - the batched tier's merge map is by remote row, and the rows of the boxes in all can exceed the experts of a layer
//   (two boxes of 32 rows for 32 experts). It had a row per expert only, so the rows past them were written past its
//   end. The cache now asserts that the map has a row for every remote row: with two boxes that assertion fails on the
//   old size.
// - the remote rows buffer is shared by the tiers. With REMOTE_MULTI=1 the single-token tier writes up to its cap of 8
//   rows into it, and the batched tier's count for one box without a rows field is 4: the buffer had 4 rows, and the
//   writes went past its end (run 8). It now holds the larger of the two (llama_moe_cache_rrows), and the cache
//   asserts that the single-token tier's cap fits: with the old size that assertion fails.
//
// The test builds the tiny llama MoE of test-moe-bank-invariant with 8 experts used per token (32 experts, 2 layers,
// Q4_K experts, hidden size 768) and its K3XS store. For 1, 2, 3 and 4 sequences it runs a prompt of 6 tokens per
// sequence and 3 greedy steps of one token per sequence: steps of 1, 2, 3, 4 and 6 tokens, every one on the split (a
// step of up to 32 tokens selects at most the 32 experts of a layer, which these banks hold). The bank has 40, 36 or 33
// slots for the 64 experts of the two layers, so the steps have misses. Each bank size gets eight runs, each a fresh
// context of the same model with the switches set between them:
//   1. no boxes: the reference;
//   2. a box, LLAMA_EXPERT_STORE_REMOTE_MULTI unset;
//   3. a box, LLAMA_EXPERT_STORE_REMOTE_MULTI=1;
//   4. two boxes (64 rows for the 32 experts of a layer), LLAMA_EXPERT_STORE_REMOTE_MULTI=1;
//   5. two boxes, LLAMA_EXPERT_STORE_REMOTE_MULTI unset, wrong rows;
//   6. two boxes, LLAMA_EXPERT_STORE_REMOTE_MULTI=1, wrong rows, strict;
//   7. as 6, with the capture short an expert: the unrouted check must fire;
//   8. a box without a rows field (the batched tier takes 4 pairs of it per layer step), wrong rows,
//      LLAMA_EXPERT_STORE_REMOTE_MULTI=1: the single-token tier's rows must fit next to the batched tier's.
// The boxes are threads of the test process on the loopback interface. Each holds every expert, takes every pair it
// is offered, checks what it is asked and answers in one of two ways, inside the calls of the schedule only. A call
// lasts until its logits are read: the last lookups of a step are serviced after llama_process has returned, and
// after a prompt the context runs one more pass of one token before its logits are there. So the single-token tier
// serves prompt calls too. The check on what it is asked: the window-nd wire; every input finite and no token's input
// all zero; and in the runs with wrong rows, against what the steps fed that layer and routed to, which the test
// captures through the context's eval callback. Every input of a request must be one token's input of a recent step
// (the last few are kept; an input older than that window is counted separately, not as stale), and every pair's
// expert one its token routed to in that step. So the graph's copy of the input has to be done before the early
// lookup posts: moved after it, the first request of a layer carries the buffer's zeros, and a later one the step
// before's input, which a recent step fed: a window run counts the first separately and may miss the second in the
// step before's routing. The strict runs (run 6, or TEST_MOE_TIERS_STRICT=1) drain the boxes before each step bumps
// and match the step in flight only: an input the step in flight did not feed is stale, which is how the mutation
// check proves the copy's place.
// - Runs 2-4, NaN rows: the cache refuses every row, so each remote expert is computed locally by the late matmul.
//   Every logit vector must equal the reference's bytewise, and the references of the three bank sizes must be equal.
// - Runs 5-7, wrong rows (finite, values no expert computes): the cache places every row. It must count as placed every
//   row the boxes answered, and the logits must differ from the reference: in a one-token step of the single sequence
//   (the single-token tier's rows) and in the schedule's first step, a prompt (the pass of one token that follows it).
//   With the batched tier on as well (runs 6-7) at least three of four posted pairs must be placed (the boxes answer at
//   once under a deadline of seconds; a loaded host can still be late), and the steps of several tokens must have
//   other logits than in run 5 (the batched tier's rows).
// - Run 7 is run 6 with a capture that leaves one expert out of each token's set: the boxes must count the pairs
//   that name it as unrouted, which shows that the routing check fires.
// - Run 8: as runs 5-7 on the logits, and the cache's log must say that the rows buffer holds at least the
//   single-token tier's cap. The box takes 4 pairs of a layer step, so only bounds hold for the batched tier's
//   requests; the largest request of one token is printed, to see that the run reached past the old buffer's end.
// The cache's log and the boxes' counters must also show that the paths ran: the split for every step, no step sent to
// the prefill bank or the host path, a request of one token in every run with boxes, requests of several tokens only
// with LLAMA_EXPERT_STORE_REMOTE_MULTI=1, every box at work in a run of two, no late-matmul slot lost, and a rows
// buffer that holds the single-token tier's cap.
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

// the runs of a bank size: the boxes, the batched tier (LLAMA_EXPERT_STORE_REMOTE_MULTI=1) and the rows the boxes answer
enum {
    RUN_REF = 0,         // no boxes: the reference
    RUN_ONE_NAN,         // a box, NaN rows
    RUN_ONE_NAN_MULTI,    // a box, NaN rows, the batched tier
    RUN_TWO_NAN_MULTI,    // two boxes, NaN rows, the batched tier
    RUN_TWO_WRONG,       // two boxes, wrong rows
    RUN_TWO_WRONG_MULTI,  // two boxes, wrong rows, the batched tier, strict: the boxes drain before each step bumps
    RUN_WRONG_UNROUTED,  // two boxes, wrong rows, the batched tier, the capture short an expert: the unrouted check fires
    RUN_ONE_DEFAULT,     // a box without a rows field, wrong rows, the batched tier: the single-token tier's rows must fit next to its 4
    N_RUNS
};
static const int  RUN_BOXES[N_RUNS]  = { 0, 1, 1, 2, 2, 2, 2, 1 };
static const bool RUN_MULTI[N_RUNS]  = { false, false, true, true, false, true, true, true };
static const bool RUN_WRONG[N_RUNS]  = { false, false, false, false, true, true, true, true };
static const bool RUN_SABOT[N_RUNS]  = { false, false, false, false, false, false, true, false };
static const bool RUN_STRICT[N_RUNS] = { false, false, false, false, false, true, false, false };
static const char * const RUN_NAMES[N_RUNS] = {
    "no boxes",
    "a box, NaN rows",
    "a box, NaN rows, MULTI=1",
    "two boxes, NaN rows, MULTI=1",
    "two boxes, wrong rows",
    "two boxes, wrong rows, MULTI=1, strict",
    "two boxes, wrong rows, unrouted",
    "a box, 4 rows, wrong, MULTI=1",
};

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

// nanoseconds since the test started, for the request log of a verbose run
static int64_t since_start_ns() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

static void log_cb(ggml_log_level level, const char * text, void *) {
    std::lock_guard<std::mutex> lock(g_log.m);
    g_log.text += text;
    if (g_log.echo || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int g_failures = 0;

// debugging options: TEST_MOE_TIERS_BANKS=40,36 and TEST_MOE_TIERS_RUNS=2,5 run some bank sizes and runs only (the
// reference always runs); TEST_MOE_TIERS_ARM_AT=<call> answers wrong rows in that call of the schedule only
static std::vector<size_t> g_banks(std::begin(BANK_SLOTS), std::end(BANK_SLOTS));
static bool g_run[N_RUNS] = {};
static int  g_arm_at = -1;    // TEST_MOE_TIERS_ARM_AT=<call>: wrong rows in that call of the schedule only
static bool g_strict_env = false; // TEST_MOE_TIERS_STRICT=1: every run drains its boxes before each step bumps and matches the step in flight only

template <typename F> static auto list_of(const char * text, F parse) -> std::vector<decltype(parse(std::string()))> {
    std::vector<decltype(parse(std::string()))> out;
    for (const char * p = text; *p != 0; ) {
        const char * q = strchr(p, ',');
        const std::string item(p, q ? (size_t) (q - p) : strlen(p));
        if (!item.empty()) {
            out.push_back(parse(item));
        }
        p = q ? q + 1 : p + strlen(p);
    }
    return out;
}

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
// the boxes

static const int BOX_ROWS        = 32;       // pairs per layer a box takes at most (the wire's most): two boxes offer 64 rows for the 32 experts of a layer
// the rows field of each run's boxes (run 8 leaves it out: the batched tier's default of 4 pairs, and no cap of the box's own on the single-token tier)
static const int RUN_ROWS[N_RUNS] = { BOX_ROWS, BOX_ROWS, BOX_ROWS, BOX_ROWS, BOX_ROWS, BOX_ROWS, BOX_ROWS, 0 };
static const int BOX_DEADLINE_US = 50000;
static const int BOX_TRIP        = 1000000;  // a refused reply counts as a missed deadline: the breaker must not trip
static const int BOX_WRONG_DEADLINE_US = 2000000; // the runs with wrong rows: the cache places what arrives, and on a loaded host a reply can be late

// What a step feeds the experts of each layer and which experts each token routes to, captured through the context's
// eval callback (llama_context_params.cb_eval). The runs with wrong rows set it, and every box checks against it what
// it is asked: the inputs of a request must be the inputs the step fed that layer, so the graph's copy of the input
// has to be done before the early lookup posts. A copy moved after the lookup would send what the buffer still held
// from the step before (or zeros at the first step), and NaN rows alone would not show it: they are refused and the
// logits stay the reference's.
// Two things about the nodes it reads. The routing is a view of the sort's output (ggml_argsort_top_k: rows `row` ids
// wide but a layer's experts apart), so it is read one row at a time, never by ggml_nbytes. And with boxes the graph
// reshapes the input for its copy to the box (the same name and " (reshaped)", one flat row), so a node is matched by
// its whole name. Both bit once: the first wrote 480 bytes past a 192-byte vector in every 6-token step (the copy
// engine did, which no host sanitizer saw, and the heap broke later elsewhere); the second replaced a step's capture
// by its first token's input, and the boxes found the other tokens' inputs stale.
struct step_capture {
    std::mutex m;
    // The last steps of the run are kept: llama_process returns before a step's last lookups are serviced, so a
    // request can reach a box after its step moved on, and a match against a recent step counts. An input older than
    // the window is counted separately, not as stale: only a strict run, whose boxes are drained before each step
    // bumps and which matches the step in flight only, can tell a lagged request from a stale one.
    static constexpr size_t WINDOW = 4; // steps a box may still match
    struct slot {
        int64_t              n_tokens = 0;
        std::vector<int32_t> selected; // [n_tokens][n_used]: the experts each token routes to (ne is [n_used, n_tokens])
        std::vector<float>   x;        // [n_tokens][N_EMBD]: the experts' input of each token
        std::vector<int32_t> dropped;  // by token: with the capture short an expert, the one taken out of its set
    };
    struct layer {
        std::vector<slot> by_step;     // by step: by_step[i] holds step base + i, the newest last
        uint64_t          base = 1;    // the step by_step[0] holds
    } l[N_LAYER];
    uint64_t captures = 0;
    uint64_t step    = 0;              // the step in flight; decode_schedule bumps it before each llama_process
};
static step_capture g_step;
static std::atomic<bool> g_capture{false};   // read by the box threads while the runs set it
// the routing check of the boxes is proven on a run whose capture leaves one expert out of each token's set: the
// boxes are then asked for an expert the capture says the token did not route to, and must count every such pair
static bool g_sabotage = false;
// the strict runs drain the boxes before each step bumps and match the step in flight only: a stale input cannot
// hide in a recent step, which is what the mutation check runs on (TEST_MOE_TIERS_STRICT=1 stricts every run)
static bool g_strict = false;

// the layer of a node named "<prefix><il>" and nothing else: -1 for any other node. A view of the node has the same
// name and a suffix (ggml names a reshape "<name> (reshaped)"), and with boxes the graph reshapes the experts' input
// for the copy to the box (ffn_norm-<il> (reshaped), one flat row): matched by prefix, it overwrote the step's capture
// with its first token's input, and the boxes then found the other tokens' inputs stale.
static int layer_named(const ggml_tensor * t, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(t->name, prefix, n) != 0) {
        return -1;
    }
    char * end = nullptr;
    const long il = strtol(t->name + n, &end, 10);
    return (end != t->name + n && *end == 0) ? (int) il : -1;
}

// the two tensors of a layer that the remote tiers work from: the routed experts and the experts' input
static bool eval_cb(ggml_tensor * t, bool ask, void *) {
    int il = -1;
    bool topk = false;
    if (t->type == GGML_TYPE_I32 && (il = layer_named(t, "ffn_moe_topk-")) >= 0) {
        topk = true;
    } else if (t->type == GGML_TYPE_F32 && (il = layer_named(t, "ffn_norm-")) >= 0) {
        topk = false;
    }
    if (il < 0 || il >= (int) N_LAYER) {
        return false;
    }
    if (ask) {
        return true;
    }
    const int64_t n_tokens = topk ? t->ne[1] : (ggml_n_dims(t) > 1 ? t->ne[1] : 1);
    const int64_t row      = t->ne[0]; // a token's ids (topk) or input (the norm)
    // The copy runs without the step's lock: a device sync inside the lock could stall a box thread that waits to
    // check and reply under the same lock. Each row, one token, is read on its own, `row` values at j*nb[1]: the
    // routing is a view of the sort's output (ggml_argsort_top_k), its rows `row` ids wide but a layer's experts
    // apart, so its nbytes exceed row*n_tokens*4, and one read of ggml_nbytes(t) into a vector of row*n_tokens ids
    // ran past the vector (480 bytes past a 192-byte one in a 6-token step; the copy engine wrote them, which no
    // host sanitizer sees, and the heap broke later in an unrelated allocation).
    GGML_ASSERT(row > 0 && n_tokens > 0 && t->nb[0] == (size_t) ggml_type_size(t->type));
    step_capture::slot s;
    if (topk) {
        GGML_ASSERT(row*n_tokens == ggml_nelements(t));
        s.selected.resize((size_t) row*n_tokens);
        for (int64_t j = 0; j < n_tokens; ++j) {
            ggml_backend_tensor_get(t, s.selected.data() + (size_t) j*row, (size_t) j*t->nb[1], (size_t) row*sizeof(int32_t));
        }
        // the routing the capture records is the routing the graph used: with one expert of each token's set replaced
        // by one it did not route to, the boxes must count the pairs that name the taken expert as unrouted
        if (g_sabotage) {
            const size_t n_used = s.selected.size()/(size_t) n_tokens;
            s.dropped.assign((size_t) n_tokens, -1);
            for (int64_t j = 0; j < n_tokens; ++j) {
                int32_t * set = s.selected.data() + (size_t) j*n_used;
                int32_t instead = -1;
                for (int32_t e = 0; instead < 0 && e < (int32_t) N_EXPERT; ++e) {
                    instead = e;
                    for (size_t q = 0; q < n_used; ++q) {
                        if (set[q] == e) {
                            instead = -1;
                            break;
                        }
                    }
                }
                GGML_ASSERT(instead >= 0);
                s.dropped[j] = set[0]; // the expert the token routed to first is out of the capture's set
                set[0]       = instead;
            }
        }
    } else {
        GGML_ASSERT(row == (int64_t) N_EMBD);
        s.x.resize((size_t) n_tokens*N_EMBD);
        for (int64_t j = 0; j < n_tokens; ++j) {
            ggml_backend_tensor_get(t, s.x.data() + (size_t) j*N_EMBD, (size_t) j*t->nb[1], N_EMBD*sizeof(float));
        }
    }
    s.n_tokens = n_tokens;
    std::lock_guard<std::mutex> lock(g_step.m);
    step_capture::layer & L = g_step.l[il];
    size_t i = (size_t) (g_step.step - L.base);
    if (i == L.by_step.size()) {
        L.by_step.emplace_back();
    } else if (i > L.by_step.size()) { // a step the layer captured nothing in (should not happen): keep the order
        L.by_step.resize(i + 1);
    }
    step_capture::slot & S = L.by_step[i];
    if (topk) {
        S.selected = std::move(s.selected);
        S.dropped  = std::move(s.dropped);
    } else {
        S.x = std::move(s.x);
    }
    S.n_tokens = n_tokens;
    if (L.by_step.size() > step_capture::WINDOW) {
        const size_t trim = L.by_step.size() - step_capture::WINDOW;
        L.by_step.erase(L.by_step.begin(), L.by_step.begin() + trim);
        L.base += trim;
    }
    g_step.captures++;
    return true;
}

struct box_stats {
    uint64_t connects   = 0;      // links the engine made
    uint64_t bad        = 0;      // requests that are not the window-nd wire
    uint64_t bad_inputs = 0;      // requests with a value that is not finite, or with a token's input all zero
    uint64_t stale_inputs = 0;    // strict runs: requests with a token's input that is not what the step in flight fed that layer
    uint64_t not_in_window = 0;   // other runs: a token's input that is not among the last steps' captures (a request lagging past the window, or a stale one)
    uint64_t unrouted = 0;        // pairs whose expert is not one their token routed to (runs with wrong rows)
    uint64_t unrouted_dropped = 0;// of those, pairs naming the expert the capture's sabotage took out of their token's set
    uint64_t unchecked = 0;       // requests that came before the step's tensors were captured (runs with wrong rows)
    uint64_t by_ntok[9] = {};     // requests by the ntok of their header (1..8)
    uint64_t rows_one   = 0;      // rows asked for by the requests of one token
    uint64_t rows_multi = 0;      // by those of several tokens
    uint64_t max_k_one  = 0;      // the most rows one request of one token asked for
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
    uint64_t rows() const { return rows_one + rows_multi; }
    box_stats & operator+=(const box_stats & o) {
        connects   += o.connects;
        bad        += o.bad;
        bad_inputs += o.bad_inputs;
        stale_inputs += o.stale_inputs;
        not_in_window += o.not_in_window;
        unrouted += o.unrouted;
        unrouted_dropped += o.unrouted_dropped;
        unchecked += o.unchecked;
        rows_one   += o.rows_one;
        rows_multi += o.rows_multi;
        max_k_one  = max_k_one > o.max_k_one ? max_k_one : o.max_k_one;
        for (int i = 0; i < 9; ++i) {
            by_ntok[i] += o.by_ntok[i];
        }
        return *this;
    }
};

// the boxes of a run are fake0, fake1, ...: the cache's log names each so
static std::string box_name(int i) {
    return "fake" + std::to_string(i);
}

// "a.b.c.d:port" of the loopback interface: a box listens there and the engine connects there
static std::string loopback_addr(int port) {
    in_addr a = {};
    a.s_addr = htonl(INADDR_LOOPBACK);
    char buf[INET_ADDRSTRLEN] = {};
    GGML_ASSERT(inet_ntop(AF_INET, &a, buf, sizeof buf) != nullptr);
    return std::string(buf) + ":" + std::to_string(port);
}

// every box holds every expert of every layer: "layer expert" lines
static std::string box_set() {
    std::string text;
    for (uint32_t l = 0; l < N_LAYER; ++l) {
        for (uint32_t e = 0; e < N_EXPERT; ++e) {
            text += std::to_string(l) + " " + std::to_string(e) + "\n";
        }
    }
    return text;
}

// the boxes' config: the defaults, then one line per box. rows: the box's rows field (0: none, so the tiers use
// their defaults: 4 pairs on the batched tier, no cap of the box's own on the single-token tier)
static std::string box_config(const std::vector<int> & ports, const std::string & set_path, int deadline_us = BOX_DEADLINE_US, int rows = BOX_ROWS) {
    std::string text = "defaults deadline_us=" + std::to_string(deadline_us) + " trip=" + std::to_string(BOX_TRIP) + "\n";
    for (size_t i = 0; i < ports.size(); ++i) {
        text += "box name=" + box_name((int) i) + " addr=" + loopback_addr(ports[i]) + " set=" + set_path +
                (rows > 0 ? " rows=" + std::to_string(rows) : "") + "\n";
    }
    return text;
}

// The boxes: threads of this process, each with a listening socket on the loopback interface, speaking the window-nd
// wire of src/llama-moe-remote.h. A request is a header of 4 + 2*KND int32 { magic | k, ntok, seq, layer, (gid, tok) x KND },
// then the inputs of its ntok tokens (n_in floats each); the reply is k rows of n_out floats. Two answers:
// - nan_rows: every row NaN, which the engine refuses: the expert is read from the store and computed by the late
//   matmul, so the logits must be those of a server without boxes;
// - wrong_rows: every row finite, values no expert computes (all negative), which the engine places: the logits must
//   differ from a server without boxes wherever such a row reached the output. So the placement itself is under test:
//   with it deleted the logits would equal the reference.
// The request's inputs are checked: every value finite, and no token's input all zero (an input the engine had not
// copied yet would be the zeros of a fresh buffer). One link at a time; the engine keeps its link for the life of its
// context.
struct fake_box {
    enum class answer { nan_rows, wrong_rows };

    std::string           name;                        // set before start(): the cache's log names the box by it
    answer                mode = answer::nan_rows;     // set before start(): what arm() switches to
    std::atomic<bool>     armed{false};                // wrong rows from arm() on: until then every row is NaN
    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> connects{0};                 // read by the test while the box runs

    int         lfd  = -1;
    int         port = 0;
    std::thread th;

    // the box thread alone writes these: read them after halt()
    uint64_t rows_one    = 0;   // rows asked for by the requests of one token
    uint64_t rows_multi  = 0;   // by those of several tokens
    uint64_t max_k_one   = 0;   // the most rows one request of one token asked for
    uint64_t bad         = 0;   // requests that are not the wire above
    uint64_t bad_inputs  = 0;   // requests whose inputs fail the check above
    uint64_t stale_inputs = 0;  // strict runs: a token's input that is not what the step in flight fed that layer
    uint64_t not_in_window = 0; // other runs: a token's input that is not among the last steps' captures
    uint64_t unrouted    = 0;   // pairs whose expert is not one their token routed to
    uint64_t unrouted_dropped = 0; // of those, pairs naming the expert the capture's sabotage took out
    uint64_t unchecked   = 0;   // requests that came before the step's tensors were captured
    uint64_t by_ntok[9]  = {};   // requests by the ntok of their header

    // the request being serviced, from its header to its reply, and the link it is served on: the strict runs drain
    // on both, so a request can only match the step it was posted in
    std::atomic<int> in_flight{0};
    std::atomic<int> link_fd{-1};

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

    // True when a request of the engine sits in the link unread.
    bool socket_pending() const {
        const int fd = link_fd.load();
        if (fd < 0) {
            return false;
        }
        char b;
        return recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) > 0; // 0 or an error (EAGAIN, a closed link) is quiet
    }

    // Waits until no request of the box is unserviced: none is being read or answered, and none sits in the link
    // unread. Quiet twice, a millisecond apart, for a request still on the wire. The strict runs drain before each
    // step bumps, so a request can only match the step it was posted in.
    bool drain(int ms) const {
        const auto t0 = std::chrono::steady_clock::now();
        bool quiet = false;
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms) {
            const bool now_quiet = in_flight.load() == 0 && !socket_pending();
            if (now_quiet && quiet) {
                return true;
            }
            quiet = now_quiet;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }

    // The engine's client connects from its own thread. Wait until the cache's log says the link is up: the client
    // sets its connected flag right before it writes that line, so a step that starts after it finds the box usable,
    // and what a run's boxes receive does not depend on how fast the links came up.
    bool wait_usable(int ms) const {
        const std::string line = "'" + name + "': connected to ";
        for (int i = 0; i < ms; ++i) {
            bool up = false;
            {
                std::lock_guard<std::mutex> lock(g_log.m);
                up = g_log.text.find(line) != std::string::npos;
            }
            // the client writes that line once its connect() returned; the box counts the link when its accept()
            // returns, which can be later: wait for both
            if (up && connects.load() > 0) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }

    // From now on the answer of mode() (wrong rows); disarm() goes back to NaN rows. A run arms its boxes for each
    // call of the schedule and disarms them once its logits are read (see decode_schedule).
    void arm() {
        if (mode == answer::wrong_rows) {
            armed.store(true);
        }
    }
    void disarm() { armed.store(false); }

    box_stats stats() const {
        box_stats s;
        s.connects   = connects.load();
        s.rows_one   = rows_one;
        s.rows_multi = rows_multi;
        s.max_k_one  = max_k_one;
        s.bad        = bad;
        s.bad_inputs = bad_inputs;
        s.stale_inputs = stale_inputs;
        s.not_in_window = not_in_window;
        s.unrouted = unrouted;
        s.unrouted_dropped = unrouted_dropped;
        s.unchecked = unchecked;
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
        link_fd = fd;
        using remote_client = llama_moe_remote::remote_client;
        int32_t hdr[4 + 2*remote_client::KND];
        std::vector<float> x, reply;
        // counts the request being serviced, from its header to its reply, whatever way it ends
        struct in_service {
            fake_box * b;
            ~in_service() { b->in_flight.fetch_sub(1); }
        };
        while (!stop.load()) {
            if (!recv_all(fd, hdr, sizeof hdr, stop)) {
                link_fd = -1;
                return; // the engine closed the link: its context is gone
            }
            in_flight.fetch_add(1);
            in_service guard{this};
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
                max_k_one = max_k_one > (uint64_t) k ? max_k_one : (uint64_t) k;
            } else {
                rows_multi += (uint64_t) k;
            }
            bool inputs_ok = true;
            for (int t = 0; t < ntok && inputs_ok; ++t) {
                const float * in = x.data() + (size_t) t*N_EMBD;
                bool non_zero = false;
                for (uint32_t i = 0; i < N_EMBD && inputs_ok; ++i) {
                    non_zero  = non_zero || in[i] != 0.0f;
                    inputs_ok = std::isfinite(in[i]);
                }
                inputs_ok = inputs_ok && non_zero;
            }
            if (!inputs_ok) {
                bad_inputs++;
            }
            if (g_capture.load()) {
                // against what the steps of the run fed that layer: every input of the request is one token's input
                // of a step, and every pair's expert is one its token routed to in that step. A strict run matches
                // the step in flight only (its boxes were drained before the step bumped, so every request belongs
                // to it); the others match the last steps, and an input older than the window is counted separately,
                // not as stale.
                std::lock_guard<std::mutex> lock(g_step.m);
                const step_capture::layer & L = g_step.l[layer];
                if (L.by_step.empty()) {
                    unchecked++;
                } else {
                    int step_of[8];
                    int token_of[8];
                    const int cur = g_strict ? (int) (g_step.step - L.base) : -1; // by_step index of the step in flight
                    for (int t = 0; t < ntok; ++t) {
                        step_of[t]  = -1;
                        token_of[t] = -1;
                        for (int i = (int) L.by_step.size() - 1; i >= 0 && token_of[t] < 0; --i) { // newest first
                            if (g_strict && i != cur) {
                                continue;
                            }
                            const step_capture::slot & S = L.by_step[i];
                            for (int64_t j = 0; j < S.n_tokens; ++j) {
                                if (memcmp(x.data() + (size_t) t*N_EMBD, S.x.data() + (size_t) j*N_EMBD, N_EMBD*sizeof(float)) == 0) {
                                    step_of[t]  = i;
                                    token_of[t] = (int) j;
                                    break;
                                }
                            }
                        }
                        if (token_of[t] < 0) {
                            if (g_strict) {
                                stale_inputs++;
                            } else {
                                not_in_window++;
                            }
                        }
                    }
                    for (int r = 0; r < k; ++r) {
                        const int32_t gid = hdr[4 + 2*r];
                        const int32_t tok = hdr[5 + 2*r];
                        const int t = tok >= 0 && tok < ntok ? tok : -1;
                        const int s = t >= 0 ? step_of[t] : -1;
                        const int j = t >= 0 ? token_of[t] : -1;
                        bool routed = false;
                        if (j >= 0) {
                            const step_capture::slot & S = L.by_step[s];
                            const int32_t e = gid - layer*(int32_t) N_EXPERT;
                            const size_t n_used = S.selected.size()/(size_t) S.n_tokens;
                            for (size_t q = 0; q < n_used; ++q) {
                                routed = routed || S.selected[(size_t) j*n_used + q] == e;
                            }
                            if (g_sabotage && !routed && (size_t) j < S.dropped.size() && S.dropped[j] == e) {
                                unrouted_dropped++; // a pair for the expert the capture's sabotage took out
                            }
                        } else {
                            continue; // no step the box may use matched the token: the routing cannot be checked
                        }
                        if (!routed) {
                            unrouted++;
                        }
                    }
                }
            }
            if (g_log.echo) {
                fprintf(stderr, "BOX %s %" PRId64 " ns: ntok %d, k %d, layer %d, %s\n", name.c_str(), since_start_ns(), ntok, k, layer,
                    armed.load() ? "wrong rows" : "NaN rows");
            }
            reply.resize((size_t) k*N_EMBD);
            if (!armed.load()) {
                reply.assign(reply.size(), std::numeric_limits<float>::quiet_NaN());
            } else {
                // a function of the pair's expert and of its token's input: values no expert computes
                for (int r = 0; r < k; ++r) {
                    float * row = reply.data() + (size_t) r*N_EMBD;
                    const uint32_t gid = (uint32_t) hdr[4 + 2*r];
                    const float * in = x.data() + (size_t) hdr[5 + 2*r]*N_EMBD;
                    for (uint32_t i = 0; i < N_EMBD; ++i) {
                        row[i] = -2.0f - 0.25f*(float) ((gid*31u + i*7u) % 23u) + in[i];
                    }
                }
            }
            if (!send_all(fd, reply.data(), reply.size()*sizeof(float))) {
                link_fd = -1;
                return;
            }
        }
        link_fd = -1;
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

// every unsigned number that follows a key in the cache's log, in order (the statistics per box have one each)
static std::vector<int64_t> log_all_after(const std::string & log, const std::string & key) {
    std::vector<int64_t> out;
    size_t from = 0;
    while (true) {
        const size_t p = log.find(key, from);
        if (p == std::string::npos) {
            break;
        }
        size_t i = p + key.size();
        while (i < log.size() && log[i] == ' ') {
            i++;
        }
        if (i < log.size() && isdigit((unsigned char) log[i])) {
            out.push_back((int64_t) strtoull(log.c_str() + i, nullptr, 10));
        }
        from = p + key.size();
    }
    return out;
}

// every unsigned number that stands right before a key in the cache's log, in order
static std::vector<int64_t> log_all_before(const std::string & log, const std::string & key) {
    std::vector<int64_t> out;
    size_t from = 0;
    while (true) {
        const size_t p = log.find(key, from);
        if (p == std::string::npos) {
            break;
        }
        size_t i = p;
        while (i > 0 && isdigit((unsigned char) log[i - 1])) {
            i--;
        }
        if (i < p) {
            out.push_back((int64_t) strtoull(log.c_str() + i, nullptr, 10));
        }
        from = p + key.size();
    }
    return out;
}

// the first unsigned number that follows a key in the cache's log, -1 when the log has no such key or number
static int64_t log_after(const std::string & log, const std::string & key) {
    const std::vector<int64_t> v = log_all_after(log, key);
    return v.empty() ? -1 : v[0];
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
    box_stats   box;                        // what the boxes saw, together; zeros without boxes
    std::vector<uint64_t> rows_per_box;     // the rows each box answered, fake0 first
    int  n_boxes = 0;
    bool box_connected = true;              // every box's link was up before the first step
};

// The schedule on a context, the prompts of every sequence distinct: for 1..MAX_SEQ sequences a prompt of
// PROMPT_LEN tokens per sequence (one step per sequence), then N_DECODE greedy steps of one token per sequence, all
// of them in one step. Returns the logit vectors in the order of schedule_labels(). With 8 experts used per token
// the steps have 1, 2, 3, 4 and PROMPT_LEN tokens.
// Before and after a call of the schedule, with its index and whether it is before. A call is llama_process and then
// the reading of its logits: reading them is what waits for the step. The last lookups of a step are serviced after
// llama_process has returned, and after a prompt the context runs one more pass of one token before its logits are
// there (a request of one token follows every prompt call). So the single-token tier serves prompt calls too, and the
// boxes are armed for a call until its logits are in.
using on_call_t = std::function<void(int, bool)>;

static std::vector<std::vector<float>> decode_schedule(llama_context * ctx, int n_vocab, const on_call_t & on_call) {
    std::vector<std::vector<float>> logits;
    int call = 0;
    auto logits_of = [&](int idx) {
        const float * lg = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(lg != nullptr);
        return std::vector<float>(lg, lg + n_vocab);
    };
    auto process = [&](common_batch & b, const std::function<void()> & collect) {
        if (on_call) { on_call(call, true); }
        if (g_log.echo) { fprintf(stderr, "CALL %d begin %" PRId64 " ns\n", call, since_start_ns()); }
        {
            std::lock_guard<std::mutex> lock(g_step.m);
            g_step.step++; // the captures of this call tag with it, the boxes match a request against either step
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        collect();
        if (g_log.echo) { fprintf(stderr, "CALL %d end %" PRId64 " ns\n", call, since_start_ns()); }
        if (on_call) { on_call(call, false); }
        call++;
    };
    for (int n_seq = 1; n_seq <= MAX_SEQ; ++n_seq) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> next((size_t) n_seq);
        for (int i = 0; i < n_seq; ++i) {
            common_batch b(ctx);
            for (int j = 0; j < PROMPT_LEN; ++j) {
                b.add(prompt_token(n_seq, i, j), j, (llama_seq_id) i, j == PROMPT_LEN - 1);
            }
            process(b, [&] {
                logits.push_back(logits_of(PROMPT_LEN - 1));
                next[i] = argmax(logits.back());
            });
        }
        // the decode steps: one token per sequence
        for (int s = 0; s < N_DECODE; ++s) {
            common_batch d(ctx);
            for (int i = 0; i < n_seq; ++i) {
                d.add(next[i], PROMPT_LEN + s, (llama_seq_id) i, true);
            }
            process(d, [&] {
                for (int i = 0; i < n_seq; ++i) {
                    logits.push_back(logits_of(i));
                    next[i] = argmax(logits.back());
                }
            });
        }
    }
    return logits;
}

// one run: a fresh context on the model and the whole schedule on it; with boxes, the config file names their ports
// and the switches in the environment say which tiers they serve
static run_result run(llama_model * model, size_t n_slots, const std::string & conf_path, const std::string & set_path,
                      const std::vector<fake_box *> & boxes, int deadline_us = BOX_DEADLINE_US, bool capture = false,
                      int box_rows = BOX_ROWS) {
    if (!boxes.empty()) {
        std::vector<int> ports;
        for (const fake_box * b : boxes) {
            ports.push_back(b->port);
        }
        write_text(conf_path, box_config(ports, set_path, deadline_us, box_rows));
    }
    {
        std::lock_guard<std::mutex> lock(g_step.m);
        for (step_capture::layer & L : g_step.l) {
            L.by_step.clear();
            L.base = 1;      // the first step of the run is step 1 again: left, the next capture indexed by a wrapped difference
        }
        g_step.step = 0;    // decode_schedule bumps it before each llama_process
        g_capture.store(capture); // the boxes of the run already serve: they read it without the step's lock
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
    if (capture) {
        cp.cb_eval = eval_cb; // what each step feeds the experts, for the boxes to check against
    }
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    run_result r;
    r.n_boxes = (int) boxes.size();
    for (const fake_box * b : boxes) {
        r.box_connected = r.box_connected && b->wait_usable(10000);
    }
    // The wrong rows are answered inside the calls of the schedule only (see decode_schedule): the boxes are armed when
    // a call begins and disarmed once its logits are in. LLAMA_EXPERT_STORE_REMOTE_DISCARD and the like are the
    // cache's own switches; these are the test's. A strict run drains its boxes before the call's step bumps (see
    // decode_schedule), so a request can only match the step it was posted in.
    const on_call_t on_call = [&boxes](int call, bool before) {
        if (before && g_strict) {
            for (fake_box * b : boxes) {
                if (!b->drain(2000)) {
                    GGML_ABORT("the boxes did not drain before a step of a strict run");
                }
            }
        }
        for (fake_box * b : boxes) {
            if (before && (g_arm_at < 0 || call == g_arm_at)) {
                b->arm();
            } else if (!before) {
                b->disarm();
            }
        }
    };
    r.logits = decode_schedule(ctx.get(), llama_vocab_n_tokens(llama_model_get_vocab(model)), on_call);
    ctx.reset(); // writes the exit statistics into the log and closes the boxes' links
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
    int64_t rows_placed = -1;    // remote rows the cache used, all the boxes
    int64_t refused = -1;        // rows it refused (not all finite), all the boxes
    int64_t rows_local = -1;     // rows the boxes answered that it did not place and read locally instead
    int64_t batched_posted = -1; // N-token layer steps for which a request was posted
    int64_t pairs_posted = -1;
    int64_t pairs_late = -1;     // posted pairs computed by the late matmul after their row was refused
    int64_t rows_per_layer = -1; // rows of the remote rows buffer of a layer
    int64_t single_rows = -1;    // the single-token tier's cap on them
    int64_t n_tokens_steps() const {
        int64_t n = 0;
        for (int i = 2; i <= 8; ++i) {
            n += cols[i];
        }
        return n;
    }
};

static int64_t sum_of(const std::vector<int64_t> & v) {
    int64_t n = 0;
    for (int64_t x : v) {
        n += x;
    }
    return n;
}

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
    // one line per box: "rows per post, <placed>", "<local> rows read locally", "partial replies, <refused>"
    const std::vector<int64_t> placed  = log_all_after(r.log, " rows per post, ");
    const std::vector<int64_t> local   = log_all_before(r.log, " rows read locally, ");
    const std::vector<int64_t> refused = log_all_after(r.log, " partial replies, ");
    c.rows_placed    = placed.empty()  ? -1 : sum_of(placed);
    c.rows_local     = local.empty()   ? -1 : sum_of(local);
    c.refused        = refused.empty() ? -1 : sum_of(refused);
    c.batched_posted = log_after(r.log, " N-token layer steps, ");
    c.pairs_posted   = log_after(r.log, " routed pairs, ");
    c.pairs_late     = log_before(r.log, " computed late after a miss");
    c.rows_per_layer = log_after(r.log, "mirrored experts, up to ");
    c.single_rows    = log_after(r.log, "the single-token tier posts up to ");
    return c;
}

// the paths really ran, from the cache's log and the boxes' counters
static void check_paths(const run_result & r, int run, size_t n_slots, const run_counts & ref) {
    const std::string id = "run " + std::to_string(run + 1) + " (" + RUN_NAMES[run] + ") [" + std::to_string(n_slots) + " slots]";
    const auto has = [&](const char * s) { return r.log.find(s) != std::string::npos; };
    const run_counts c = count(r);

    check(has("split expert GEMV on"), id + ": the split GEMV did not turn on");
    check(has("split columns enabled"), id + ": the split columns did not turn on");
    check(!has("go to the prefill bank"), id + ": an ubatch went to the prefill bank instead of the split");
    check(!has("take the host path"), id + ": an ubatch took the host path");
    check(c.slots == (int64_t) n_slots, id + ": the bank has " + std::to_string(c.slots) + " slots, not " + std::to_string(n_slots));
    if (c.early < 0 || c.one_token < 0) {
        check(false, id + ": the cache's exit statistics are missing from the log");
        return;
    }
    // every width of the schedule took the split (the 6-token steps are the prompts)
    check(c.one_token > 0, id + ": no step of one token took the split");
    for (int n = 2; n <= MAX_SEQ; ++n) {
        check(c.cols[n] > 0, id + ": no step of " + std::to_string(n) + " tokens took the split");
    }
    check(c.cols[PROMPT_LEN] > 0, id + ": no step of " + std::to_string(PROMPT_LEN) + " tokens took the split");
    if (run == RUN_REF) {
        check(!has("remote box"), id + ": the reference run has a box");
        return;
    }
    // the same steps took the split as in the reference: the boxes turned nothing off
    bool same = c.early == ref.early && c.one_token == ref.one_token;
    for (int n = 2; n <= 8; ++n) {
        same = same && c.cols[n] == ref.cols[n];
    }
    check(same, id + ": not the same steps took the split as without boxes (" + std::to_string(c.early) +
        " early lookups against " + std::to_string(ref.early) + ")");
    // the single-token tier is on with the batched tier's variable set too: a one-token step sends its misses
    check(has("remote experts: single-token tier"), id + ": the single-token tier is off");
    // the rows buffer is sized for both tiers: the single-token tier's cap fits next to the batched tier's rows
    check(c.rows_per_layer >= c.single_rows && c.single_rows > 0, id + ": the rows buffer has " + std::to_string(c.rows_per_layer) +
        " rows per layer, the single-token tier posts up to " + std::to_string(c.single_rows));
    if (run == RUN_ONE_DEFAULT) {
        // the box has no rows field: the batched tier's count is 4, and the buffer must still hold the single-token
        // tier's cap (the old size was the batched tier's count alone)
        check(c.rows_per_layer > 4, id + ": with a box of the batched tier's default rows the rows buffer has " +
            std::to_string(c.rows_per_layer) + " rows per layer");
    }
    check(r.box_connected, id + ": a box's link did not come up before the first step");
    check(r.box.bad == 0, id + ": a box received " + std::to_string(r.box.bad) + " requests that are not the window-nd wire");
    check(r.box.bad_inputs == 0, id + ": a box received " + std::to_string(r.box.bad_inputs) +
        " requests with a value that is not finite or a token's input all zero");
    check(r.box.by_ntok[1] > 0, id + ": no box received a request of one token: the one-token steps read every miss locally");
    const int64_t stat_lines = (int64_t) log_all_after(r.log, " rows per post, ").size();
    check(stat_lines == r.n_boxes && log_all_before(r.log, " rows read locally, ").size() == (size_t) r.n_boxes &&
          log_all_after(r.log, " partial replies, ").size() == (size_t) r.n_boxes,
        id + ": the exit statistics name " + std::to_string(stat_lines) + " boxes, the run has " + std::to_string(r.n_boxes));
    for (size_t b = 0; b < r.rows_per_box.size(); ++b) {
        check(r.rows_per_box[b] > 0, id + ": box " + std::to_string(b) + " answered no row");
    }
    // every row a box answered is either placed or read locally instead: the two accounts are kept per box
    check(r.box.rows() > 0, id + ": the boxes answered no row");
    check(c.rows_placed + c.rows_local == (int64_t) r.box.rows(), id + ": " + std::to_string(c.rows_placed) + " rows placed and " +
        std::to_string(c.rows_local) + " read locally, the boxes answered " + std::to_string(r.box.rows()));
    if (!RUN_WRONG[run]) {
        // every row the boxes answered was refused and computed locally
        check(c.rows_placed == 0, id + ": the cache placed " + std::to_string(c.rows_placed) + " of the boxes' NaN rows");
        check(c.refused > 0, id + ": the cache counted no refused row");
    } else {
        // the boxes' rows are finite: none is refused, and rows were placed (the rest missed their deadline and
        // was computed locally, which the cache counts as read locally)
        check(c.rows_placed > 0, id + ": the cache placed no row of the " + std::to_string(r.box.rows()) + " the boxes answered");
        check(c.refused == 0, id + ": the cache refused " + std::to_string(c.refused) + " of the boxes' finite rows");
        // what the boxes were asked is what the step fed that layer and routed to (see step_capture)
        check(r.box.unchecked == 0, id + ": " + std::to_string(r.box.unchecked) + " requests came before the step's tensors were captured");
        check(r.box.stale_inputs == 0, id + ": " + std::to_string(r.box.stale_inputs) + " requests carried a token's input that is not one the step fed that layer");
        if (RUN_SABOT[run]) {
            // The capture leaves one expert out of each token's set (see eval_cb): the pairs that name it must be
            // counted. A count of zero means the setup never exercised the check: the bank held every dropped
            // expert, so no box was asked for one.
            check(r.box.unrouted_dropped > 0, id + ": no pair was posted for an expert the capture left out (the bank held the dropped experts, so no box was asked)");
            check(r.box.unrouted > 0, id + ": the pairs that name an expert the capture left out were not counted as unrouted");
        } else {
            check(r.box.unrouted == 0, id + ": " + std::to_string(r.box.unrouted) + " pairs name an expert their token did not route to");
        }
    }
    check(c.slots_lost == 0, id + ": a fallback read took " + std::to_string(c.slots_lost) + " late-matmul slots");
    if (!RUN_MULTI[run]) {
        // without the batched tier the steps of several tokens send nothing: their misses are read locally
        check(r.box.multi_token() == 0, id + ": the boxes received " + std::to_string(r.box.multi_token()) +
            " requests of several tokens without the batched tier");
        return;
    }
    // The batched tier. A layer step posts to every box it gave pairs. With one box, usable from the first step on, a
    // step of 2 or 3 tokens (16 or 24 pairs, all taken) is one request that carries the step's tokens: exactly one per
    // layer step of that width. (A step of 4 tokens offers 32 pairs and a prompt step 48: the box takes the first 32,
    // which span 4 to 6 of its columns. With two boxes each gets the pairs of its own experts, so its request carries
    // whatever tokens those belong to: those counts are bounded only.)
    check(has("remote experts BATCHED (window nd)"), id + ": the batched tier is off");
    check(c.batched_posted > 0, id + ": the cache posted no request of several tokens");
    const int64_t nb    = r.n_boxes;
    const int64_t steps = c.n_tokens_steps();
    check(c.batched_posted <= steps, id + ": the cache posted requests for " + std::to_string(c.batched_posted) +
        " layer steps of several tokens, the schedule has " + std::to_string(steps));
    check((int64_t) r.box.multi_token() <= nb*c.batched_posted, id + ": the boxes received " + std::to_string(r.box.multi_token()) +
        " requests of several tokens for " + std::to_string(c.batched_posted) + " posted layer steps");
    // A box whose rows field spans a step of 3 tokens (24 pairs) gets requests that carry the step's tokens; without
    // one (the batched tier's default of 4 pairs) the pairs it takes can belong to one token, so a request of
    // several tokens is not certain and only bounds hold.
    const int64_t box_rows = RUN_ROWS[run] > 0 ? RUN_ROWS[run] : 4;
    const bool wide = box_rows >= 24;
    if (!wide) {
        // every posted layer step carries at least one pair, and no box gets more than its rows pairs of a step
        check(c.pairs_posted >= c.batched_posted && c.pairs_posted <= nb*box_rows*c.batched_posted, id + ": the cache posted " +
            std::to_string(c.pairs_posted) + " pairs for " + std::to_string(c.batched_posted) + " posted layer steps, a box of " +
            std::to_string(box_rows) + " rows");
    } else {
        check(r.box.multi_token() > 0, id + ": no box received a request of several tokens");
    }
    if (nb == 1 && c.batched_posted == steps && wide) {
        check((int64_t) r.box.multi_token() == c.batched_posted, id + ": one box, every layer step posted: " +
            std::to_string(r.box.multi_token()) + " requests of several tokens for " + std::to_string(c.batched_posted) + " layer steps");
        for (int n = 2; n <= 3; ++n) {
            check(r.box.by_ntok[n] == (uint64_t) c.cols[n], id + ": the box received " + std::to_string(r.box.by_ntok[n]) +
                " requests of " + std::to_string(n) + " tokens for " + std::to_string(c.cols[n]) + " layer steps of that width");
        }
    }
    // what the cache says it posted is what the boxes got: a row for every pair. With one wide box every batched
    // request carries several tokens, so the rows of those requests are the batched tier's; with two boxes a batched
    // request can carry one token, so only the rows in all can be compared, and the one-token steps' are among them.
    if (nb == 1 && wide) {
        check(c.pairs_posted == (int64_t) r.box.rows_multi, id + ": the cache posted " + std::to_string(c.pairs_posted) +
            " pairs, the box was asked for " + std::to_string(r.box.rows_multi) + " rows of several tokens");
    } else {
        check(c.pairs_posted <= (int64_t) r.box.rows(), id + ": the cache posted " + std::to_string(c.pairs_posted) +
            " pairs, the boxes were asked for " + std::to_string(r.box.rows()) + " rows in all");
    }
    int64_t pairs_decode = 0;
    for (int n = 2; n <= MAX_SEQ; ++n) {
        pairs_decode += c.cols[n] > 0 ? n*c.cols[n] : 0;
    }
    if (wide) {
        check(c.pairs_posted > pairs_decode, id + ": " + std::to_string(c.pairs_posted) +
            " pairs were posted, the decode steps of several tokens alone have " + std::to_string(pairs_decode) +
            ": the prompt steps posted none");
    }
    if (!RUN_WRONG[run]) {
        check(c.pairs_late == c.pairs_posted, id + ": " + std::to_string(c.pairs_late) + " of " + std::to_string(c.pairs_posted) +
            " posted pairs were computed late after their refused row");
    } else {
        // the boxes answer at once and wait for no deadline of theirs; on a loaded host a reply can still reach the
        // real lookup late, so three of four pairs placed is the least (the run's deadline is seconds)
        check(c.pairs_late <= c.pairs_posted / 4, id + ": " + std::to_string(c.pairs_late) + " of " + std::to_string(c.pairs_posted) +
            " posted pairs were computed late");
    }
}
#endif

// the logit vectors first..last of b against a's, bytewise; returns the number that differ and, when told to, says
// which (the first few)
static int compare_logits(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b,
                          const std::vector<std::string> & labels, size_t first, size_t last, const std::string & what, bool report) {
    GGML_ASSERT(a.size() == b.size() && a.size() == labels.size() && first <= last && last <= a.size());
    int diff = 0;
    for (size_t i = first; i < last; ++i) {
        if (memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) == 0) {
            continue;
        }
        diff++;
        if (report && diff <= 4) {
            float maxd = 0.0f;
            for (size_t v = 0; v < a[i].size(); ++v) {
                maxd = std::max(maxd, std::fabs(a[i][v] - b[i][v]));
            }
            printf("  MISMATCH %s: %s, max |diff| %g\n", what.c_str(), labels[i].c_str(), (double) maxd);
        }
    }
    if (report && diff > 4) {
        printf("  MISMATCH %s: %d logit vectors differ in all\n", what.c_str(), diff);
    }
    return diff;
}

// one character per logit vector: '1' where b's differs from a's, '0' where it is the same; maxd: the largest |diff|
static std::string diff_pattern(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b, float & maxd) {
    std::string pattern;
    maxd = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        bool same = memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) == 0;
        pattern += same ? '0' : '1';
        if (!same) {
            for (size_t v = 0; v < a[i].size(); ++v) {
                maxd = std::max(maxd, std::fabs(a[i][v] - b[i][v]));
            }
        }
    }
    return pattern;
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

    // the boxes' two files, read back with the engine's own readers (so a run without a GPU checks them too)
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
        const bool one = llama_moe_remote_parse_config(box_config({ 1 }, set_path), boxes, err) && boxes.size() == 1 &&
                         boxes[0].name == box_name(0) && boxes[0].addr == loopback_addr(1) && boxes[0].set == set_path &&
                         boxes[0].rows == BOX_ROWS && boxes[0].deadline_us == BOX_DEADLINE_US && boxes[0].trip == BOX_TRIP;
        check(one, "the config of one box does not parse as written: " + err);
        boxes.clear();
        // two boxes: their rows in all exceed the experts of a layer
        const bool two = llama_moe_remote_parse_config(box_config({ 1, 2 }, set_path), boxes, err) && boxes.size() == 2 &&
                         boxes[0].name == box_name(0) && boxes[0].addr == loopback_addr(1) &&
                         boxes[1].name == box_name(1) && boxes[1].addr == loopback_addr(2) && boxes[1].rows == BOX_ROWS &&
                         2*boxes[1].rows > (int) N_EXPERT;
        check(two, "the config of two boxes does not parse as written: " + err);
    }
    if (g_failures != 0) {
        if (dir_env == nullptr) {
            std::filesystem::remove_all(dir);
        }
        printf("test-moe-remote-tiers: FAILED (%d)\n", g_failures);
        return 1;
    }
    printf("test-moe-remote-tiers: the boxes' config and set files read back as written (one and two boxes, %u experts)\n", N_LAYER*N_EXPERT);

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
        "%d decode steps; steps of 1, 2, 3, 4 and %d tokens; %d runs per bank size\n",
        ggml_backend_reg_name(gpu_host_bank_reg()), N_EXPERT, N_USED, ggml_type_name(EXP_TYPE), record_bytes(), PROMPT_LEN, N_DECODE, PROMPT_LEN, N_RUNS);

    if (const char * e = getenv("TEST_MOE_TIERS_BANKS")) {
        g_banks = list_of(e, [](const std::string & t) { return (size_t) std::stoull(t); });
        GGML_ASSERT(!g_banks.empty());
    }
    for (int k = 0; k < N_RUNS; ++k) {
        g_run[k] = true;
    }
    if (const char * e = getenv("TEST_MOE_TIERS_RUNS")) {
        for (int k = 0; k < N_RUNS; ++k) {
            g_run[k] = false;
        }
        for (int k : list_of(e, [](const std::string & t) { return std::stoi(t); })) {
            GGML_ASSERT(k >= 0 && k < N_RUNS);
            g_run[k] = true;
        }
    }
    g_run[RUN_REF] = true;
    if (const char * e = getenv("TEST_MOE_TIERS_ARM_AT")) {
        g_arm_at = atoi(e);
    }
    g_strict_env = getenv("TEST_MOE_TIERS_STRICT") != nullptr;

    const std::vector<std::string> labels = schedule_labels();
    // of the single sequence: its prompt step (6 tokens), then its three one-token steps
    const size_t ONE_TOKEN_FIRST = 1, ONE_TOKEN_LAST = 1 + N_DECODE;
    GGML_ASSERT(labels[ONE_TOKEN_FIRST].rfind("1 sequence, decode step", 0) == 0);
    std::vector<run_result> refs;   // the reference of every bank size
    for (size_t n_slots : g_banks) {
        printf("bank of %zu slots:\n", n_slots);
        run_result runs[N_RUNS];
        runs[RUN_REF] = run(model.get(), n_slots, conf_path, set_path, {});
        set_env("LLAMA_EXPERT_STORE_REMOTE_CONFIG", conf_path.c_str());
        for (int k = RUN_REF + 1; k < N_RUNS; ++k) {
            if (!g_run[k]) {
                continue;
            }
            if (RUN_MULTI[k]) {
                set_env("LLAMA_EXPERT_STORE_REMOTE_MULTI", "1");
            } else {
                unsetenv("LLAMA_EXPERT_STORE_REMOTE_MULTI");
            }
            g_sabotage = RUN_SABOT[k];
            g_strict   = g_strict_env || RUN_STRICT[k];
            fake_box storage[2];
            std::vector<fake_box *> boxes;
            for (int i = 0; i < RUN_BOXES[k]; ++i) {
                storage[i].name = box_name(i);
                storage[i].mode = RUN_WRONG[k] ? fake_box::answer::wrong_rows : fake_box::answer::nan_rows;
                storage[i].start();
                boxes.push_back(&storage[i]);
            }
            runs[k] = run(model.get(), n_slots, conf_path, set_path, boxes, RUN_WRONG[k] ? BOX_WRONG_DEADLINE_US : BOX_DEADLINE_US, RUN_WRONG[k], RUN_ROWS[k]);
            box_stats all;
            for (fake_box * box : boxes) {
                box->halt();
                const box_stats s = box->stats();
                all += s;
                runs[k].rows_per_box.push_back(s.rows());
            }
            runs[k].box = all;
        }
        unsetenv("LLAMA_EXPERT_STORE_REMOTE_MULTI");
        unsetenv("LLAMA_EXPERT_STORE_REMOTE_CONFIG");

        const run_counts counts[N_RUNS] = { count(runs[0]), count(runs[1]), count(runs[2]), count(runs[3]),
                                            count(runs[4]), count(runs[5]), count(runs[6]), count(runs[7]) };
        for (int k = 0; k < N_RUNS; ++k) {
            if (!g_run[k]) {
                continue;
            }
            const run_counts & c = counts[k];
            std::string per_box;
            for (size_t b = 0; b < runs[k].rows_per_box.size(); ++b) {
                per_box += (b ? "+" : "") + std::to_string(runs[k].rows_per_box[b]);
            }
            printf("  run %d, %-34s digest %016" PRIx64 ": split lookups %lld of one token, %lld of 2, %lld of 3, %lld of 4, %lld of %d tokens; "
                "the boxes got %llu requests (%llu of one token, the largest of %llu rows; %llu of several) and answered %s rows; %lld placed, %lld read locally, %lld refused; "
                "rows per layer %lld, the single-token tier's cap %lld\n",
                k + 1, RUN_NAMES[k], digest(runs[k].logits), (long long) c.one_token, (long long) c.cols[2], (long long) c.cols[3],
                (long long) c.cols[4], (long long) c.cols[PROMPT_LEN], PROMPT_LEN, (unsigned long long) runs[k].box.requests(),
                (unsigned long long) runs[k].box.by_ntok[1], (unsigned long long) runs[k].box.max_k_one,
                (unsigned long long) runs[k].box.multi_token(), per_box.empty() ? "0" : per_box.c_str(),
                (long long) c.rows_placed, (long long) c.rows_local, (long long) c.refused,
                (long long) c.rows_per_layer, (long long) c.single_rows);
        }
        for (int k = 0; k < N_RUNS; ++k) {
            if (g_run[k]) {
                check_paths(runs[k], k, n_slots, counts[RUN_REF]);
            }
        }
        // the comparison: every logit vector of each run against the reference's, bytewise
        const size_t n_vectors = labels.size();
        for (int k = RUN_REF + 1; k < N_RUNS; ++k) {
            if (!g_run[k]) {
                continue;
            }
            const std::string what = "run " + std::to_string(k + 1) + " (" + RUN_NAMES[k] + ") against the reference, " + std::to_string(n_slots) + " slots";
            const int diff = compare_logits(runs[RUN_REF].logits, runs[k].logits, labels, 0, n_vectors, what, !RUN_WRONG[k]);
            if (RUN_WRONG[k]) {
                float maxd = 0.0f;
                const std::string pattern = diff_pattern(runs[RUN_REF].logits, runs[k].logits, maxd);
                printf("  run %d, %-34s logits that differ from the reference, one digit per step of the schedule (max |diff| %g): %s\n",
                    k + 1, RUN_NAMES[k], (double) maxd, pattern.c_str());
            }
            if (!RUN_WRONG[k]) {
                // every remote row was refused and computed locally: the same bytes as without boxes
                check(diff == 0, what + ": " + std::to_string(diff) + " of " + std::to_string(n_vectors) + " logit vectors differ");
            } else {
                // The boxes' wrong rows were placed: they must show. The single-token tier serves the one-token steps,
                // so the logits of a one-token step of the single sequence differ; and it serves the pass that follows
                // a prompt, so the schedule's first step differs whether or not the batched tier is on.
                const int one = compare_logits(runs[RUN_REF].logits, runs[k].logits, labels, ONE_TOKEN_FIRST, ONE_TOKEN_LAST, what, false);
                check(one > 0, what + ": none of the " + std::to_string(N_DECODE) + " one-token steps of the single sequence has other logits");
                const int first = compare_logits(runs[RUN_REF].logits, runs[k].logits, labels, 0, 1, what, false);
                check(first == 1, what + ": the first step, a prompt, has the reference's logits");
                check(diff > 0, what + ": " + std::to_string(diff) + " of " + std::to_string(n_vectors) + " logit vectors differ");
            }
        }
        // the batched tier's rows are in the output: with both tiers on, the first step (a prompt of 6 tokens, whose
        // pairs the batched tier took) has other logits than with the single-token tier alone
        if (g_run[RUN_TWO_WRONG] && g_run[RUN_TWO_WRONG_MULTI]) {
            const std::string what = "run " + std::to_string(RUN_TWO_WRONG_MULTI + 1) + " against run " + std::to_string(RUN_TWO_WRONG + 1) + ", " + std::to_string(n_slots) + " slots";
            const int first = compare_logits(runs[RUN_TWO_WRONG].logits, runs[RUN_TWO_WRONG_MULTI].logits, labels, 0, 1, what, false);
            check(first == 1, what + ": the first step has the same logits with the batched tier as without");
            const int multi = compare_logits(runs[RUN_TWO_WRONG].logits, runs[RUN_TWO_WRONG_MULTI].logits, labels, ONE_TOKEN_LAST, n_vectors, what, false);
            check(multi > 0, what + ": no step of several tokens has other logits with the batched tier than without");
        }
        // the bank size must not change the reference either
        for (size_t b = 0; b < refs.size(); ++b) {
            const std::string what = std::to_string(n_slots) + " slots against " + std::to_string(g_banks[b]) + " slots, both without boxes";
            const int diff = compare_logits(refs[b].logits, runs[RUN_REF].logits, labels, 0, n_vectors, what, true);
            check(diff == 0, what + ": " + std::to_string(diff) + " of " + std::to_string(n_vectors) + " logit vectors differ");
        }
        refs.push_back(runs[RUN_REF]);
    }

    model.reset();
    if (dir_env == nullptr) {
        std::filesystem::remove_all(dir);
    }
    if (g_failures != 0) {
        printf("test-moe-remote-tiers: FAILED (%d)\n", g_failures);
        return 1;
    }
    printf("test-moe-remote-tiers: OK, %zu logit vectors bit-identical with every remote row refused, and the rows the boxes answered "
        "placed and in the logits, over %d runs at %zu bank sizes\n", labels.size(), N_RUNS - 1, g_banks.size());
    return 0;
#endif
}
