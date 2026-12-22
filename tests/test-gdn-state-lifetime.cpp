// Regression test for the lifetime of the recurrent state ids under the CUDA GDN state fusion
// (GGML_CUDA_FUSE_GDN_STATE=1, GGML_CUDA_FUSE_GDN_STATE_MULTI=1) and the conv state fusion (GGML_CUDA_FUSE_CONV_STATE=1).
//
// The fused GATED_DELTA_NET reads its input state straight from the recurrent cache, through the ids of the GET_ROWS
// gather it replaces, and the GET_ROWS is skipped. So the ids are read when the GDN runs, not when the GET_ROWS would
// have run. The ids are a host input, so the scheduler gives them a device copy that ggml-alloc frees after its last
// listed consumer, the GET_ROWS; a node allocated between the gather and the GDN can then take their memory, and the
// GDN indexes the cache with whatever that node wrote (an illegal address on a real model).
//
// The graph mimics one decode step of one recurrent layer: GET_ROWS(table, ids) -> reshape -> GDN(l2 norm(q),
// l2 norm(k), v, g, beta, state) -> CPY of the new state back into the cache. The "weights" (cache, q, k, v, g, beta)
// live in a weights buffer on the device, so the ids copy is the only split input, as in a model. Checked:
//   A. no node from the gather to the GDN (the GDN included) is allocated over the ids copy;
//   B. every output byte and the whole cache match a reference run with the fusion refused (the gather flagged as an
//      output), for an eager evaluation, a CUDA graph capture and a replay;
//   C. the fused path ran with the right id (GGML_CUDA_GDN_STATE_CHECK log line) and never fell back; the capture part
//      only where the build and the GPU have CUDA graphs and GGML_CUDA_DISABLE_GRAPHS is unset.
// Without the fix the first q norm is placed exactly on the freed ids copy, A fails and the state check aborts.
//
// The conv scenario is the one-token short conv of the same layer: GET_ROWS(conv cache, ids) -> view of the old taps
// -> CONCAT with the new column -> SSM_CONV -> RESHAPE -> SILU, and a CPY of the shifted taps back into the cache. The
// fused step runs at the CONCAT and reads the ids there, after the skipped GET_ROWS. It has no GDN, so nothing else
// keeps the ids alive; the same checks A to C apply (A from the gather to the SILU, the fused step's output).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
#else
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

static constexpr int64_t S_V    = 16;
static constexpr int64_t H      = 2;
static constexpr int64_t D      = S_V * S_V * H; // one state row
static constexpr int64_t N_ROWS = 5;             // recurrent cache rows (slots), as with five server slots
static constexpr int32_t ROW    = 2;             // the slot this decode step uses
static constexpr int     N_EVAL = 3;             // eager, capture, replay
static constexpr int64_t CONV_K = 4;             // d_conv
static constexpr int64_t CONV_C = 128;           // channels (a multiple of the fused kernel's 128 threads)
static constexpr int64_t CONV_W = (CONV_K - 1) * CONV_C; // one conv state row

static std::string * g_log = nullptr;

static void log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (g_log) {
        *g_log += text;
    }
    fputs(text, stderr);
}

static ggml_backend_dev_t find_cuda_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        // by registry name: an integrated GPU (unified memory, host bank) reports GGML_BACKEND_DEVICE_TYPE_IGPU
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), GGML_CUDA_NAME) == 0) {
            return dev;
        }
    }
    return nullptr;
}

static void fill(std::vector<float> & v, uint32_t seed, float lo, float hi) {
    uint32_t s = seed;
    for (auto & x : v) {
        s = s * 1664525u + 1013904223u;
        x = lo + (hi - lo) * (float) ((s >> 8) & 0xffff) / 65535.0f;
    }
}

static size_t count(const std::string & hay, const char * needle) {
    size_t n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + 1)) {
        ++n;
    }
    return n;
}

static bool overlaps(const ggml_tensor * t, const char * d0, const char * d1) {
    const char * b0 = (const char *) t->data;
    const char * b1 = b0 + ggml_nbytes(t);
    return b0 < d1 && d0 < b1;
}

// A: no node from the gather to the last node the fused step uses (included) may be allocated over the ids copy
static bool check_layout(const ggml_cgraph * gf, const ggml_tensor * ids, const ggml_tensor * gr,
                         const ggml_tensor * until) {
    const ggml_tensor * ids_cpy = gr->src[1];
    if (ids_cpy == ids || ids_cpy->buffer == nullptr || ggml_backend_buffer_is_host(ids_cpy->buffer)) {
        fprintf(stderr, "check A: the scheduler did not give the ids a device copy (%s)\n", ids_cpy->name);
        return false;
    }
    bool ok = true;
    const char * d0 = (const char *) ids_cpy->data;
    const char * d1 = d0 + ggml_nbytes(ids_cpy);
    int i_gr = -1, i_until = -1;
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)); ++i) {
        const ggml_tensor * n = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        if (n == gr)    { i_gr    = i; }
        if (n == until) { i_until = i; }
    }
    if (i_gr < 0 || i_until <= i_gr) {
        fprintf(stderr, "check A: unexpected node order (gather %d, %s %d)\n", i_gr, until->name, i_until);
        return false;
    }
    for (int i = i_gr + 1; i <= i_until; ++i) {
        const ggml_tensor * n = ggml_graph_node(const_cast<ggml_cgraph *>(gf), i);
        if (n->view_src != nullptr || n->data == nullptr || n->buffer != ids_cpy->buffer) {
            continue;
        }
        if (overlaps(n, d0, d1)) {
            fprintf(stderr, "check A FAILED: %s (%s) at %p overlaps the ids copy %s at %p; the fused step reads "
                    "the ids after it\n", n->name, ggml_op_desc(n), n->data, ids_cpy->name, ids_cpy->data);
            ok = false;
        }
    }
    return ok;
}

struct run_result {
    bool                 ok        = false;
    bool                 layout_ok = true;
    std::vector<uint8_t> out[N_EVAL];   // the attention scores
    std::vector<uint8_t> table[N_EVAL]; // the whole cache after the evaluation
    std::string          log;
};

// fused = false: the gather is flagged as an output, so ggml_cuda_plan_gdn_state refuses it and the GET_ROWS runs
static run_result run(ggml_backend_dev_t dev, bool fused, const std::vector<float> & table0) {
    run_result res;
    g_log = &res.log;

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu     = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend || !cpu) {
        fprintf(stderr, "could not initialise the CUDA and CPU backends\n");
        g_log = nullptr;
        return res;
    }

    ggml_init_params wparams = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(wparams);
    ggml_tensor * table = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, N_ROWS);
    ggml_tensor * q     = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, S_V, H, 1, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, S_V, H, 1, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, S_V, H, 1, 1);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, S_V, H, 1, 1); // KDA gate
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, 1, H, 1, 1);
    ggml_set_name(table, "cache_s");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_backend_tensor_set(table, table0.data(), 0, ggml_nbytes(table));
    std::vector<float> qv(S_V*H), kv(S_V*H), vv(S_V*H), gv(S_V*H), bv(H, 0.5f);
    for (int64_t i = 0; i < S_V*H; ++i) {
        qv[i] = -(float) (1 + i % 7) * 0.1f; // negative: a norm written over the id reads back as a negative id
        gv[i] = -0.1f * (float) (1 + i % 3);
    }
    fill(kv, 11u, -1.0f, 1.0f);
    fill(vv, 12u, -1.0f, 1.0f);
    ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, kv.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, vv.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(g, gv.data(), 0, ggml_nbytes(g));
    ggml_backend_tensor_set(beta, bv.data(), 0, ggml_nbytes(beta));

    ggml_init_params cparams = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(cparams);
    ggml_cgraph * gf = ggml_new_graph(ctx);

    // the gather first, as build_rs expands it
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(ids, "rs_ids");
    ggml_set_input(ids); // a host input: the scheduler makes the device copy the fused GDN reads
    ggml_tensor * gr = ggml_get_rows(ctx, table, ids);
    ggml_set_name(gr, "state_gather");
    if (!fused) {
        ggml_set_output(gr);
    }
    ggml_tensor * st = ggml_reshape_4d(ctx, gr, S_V, S_V, H, 1);
    ggml_build_forward_expand(gf, st);

    // the l2 norm of q and k as the models compute it (rms_norm, then scale by 1/sqrt(S_v))
    const float eps = 1e-6f;
    ggml_tensor * qn = ggml_scale(ctx, ggml_rms_norm(ctx, q, eps / S_V), 0.25f);
    ggml_tensor * kn = ggml_scale(ctx, ggml_rms_norm(ctx, k, eps / S_V), 0.25f);
    ggml_set_name(qn, "q_l2");
    ggml_set_name(kn, "k_l2");
    ggml_tensor * gdn = ggml_gated_delta_net_ext(ctx, qn, kn, v, g, beta, st, nullptr, nullptr, nullptr, nullptr, false);
    ggml_set_name(gdn, "gdn");

    // the new state (the snapshot tail after the S_v*H attention scores) back into the cache row
    ggml_tensor * new_state = ggml_view_4d(ctx, gdn, S_V, S_V, H, 1, S_V*sizeof(float), S_V*S_V*sizeof(float),
                                           D*sizeof(float), S_V*H*sizeof(float));
    ggml_tensor * row = ggml_view_2d(ctx, table, D, 1, table->nb[1], ROW*table->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, new_state, row));

    ggml_tensor * out = ggml_cont(ctx, ggml_view_1d(ctx, gdn, S_V*H, 0));
    ggml_set_name(out, "attn");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backends[2] = { backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "ggml_backend_sched_alloc_graph failed\n");
        g_log = nullptr;
        return res;
    }

    // A: the layout, before any kernel runs
    if (fused) {
        res.layout_ok = check_layout(gf, ids, gr, gdn);
    }

    bool ok = true;
    for (int e = 0; e < N_EVAL && ok; ++e) {
        const int32_t id = ROW;
        ggml_backend_tensor_set(ids, &id, 0, sizeof(id));
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            res.out[e].resize(ggml_nbytes(out));
            ggml_backend_tensor_get(out, res.out[e].data(), 0, ggml_nbytes(out));
            res.table[e].resize(ggml_nbytes(table));
            ggml_backend_tensor_get(table, res.table[e].data(), 0, ggml_nbytes(table));
        }
    }
    res.ok = ok;

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);
    g_log = nullptr;
    return res;
}

// the conv scenario; fused = false: the gather is flagged as an output, so ggml_cuda_plan_conv_state refuses it
static run_result run_conv(ggml_backend_dev_t dev, bool fused, const std::vector<float> & table0) {
    run_result res;
    g_log = &res.log;

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu     = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend || !cpu) {
        fprintf(stderr, "could not initialise the CUDA and CPU backends\n");
        g_log = nullptr;
        return res;
    }

    ggml_init_params wparams = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(wparams);
    ggml_tensor * table = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, CONV_W, N_ROWS);
    ggml_tensor * xs    = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, 32);   // source of the new column
    ggml_tensor * w     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, CONV_K, CONV_C); // conv weights
    ggml_set_name(table, "cache_r");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_backend_tensor_set(table, table0.data(), 0, ggml_nbytes(table));
    std::vector<float> xv(32), wv(CONV_K*CONV_C);
    for (int i = 0; i < 32; ++i) {
        xv[i] = -(float) (1 + i % 5) * 0.1f; // negative: a norm written over the id reads back as a negative id
    }
    fill(wv, 13u, -1.0f, 1.0f);
    ggml_backend_tensor_set(xs, xv.data(), 0, ggml_nbytes(xs));
    ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));

    ggml_init_params cparams = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(cparams);
    ggml_cgraph * gf = ggml_new_graph(ctx);

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(ids, "rs_ids");
    ggml_set_input(ids);
    ggml_tensor * gr = ggml_get_rows(ctx, table, ids);
    ggml_set_name(gr, "conv_gather");
    if (!fused) {
        ggml_set_output(gr);
    }
    ggml_build_forward_expand(gf, gr);

    // the new column, computed after the gather (a projection in a model): a small norm first, then [1, C] transposed
    ggml_tensor * xn = ggml_rms_norm(ctx, xs, 1e-6f);
    ggml_set_name(xn, "x_norm");
    ggml_tensor * xr = ggml_repeat_4d(ctx, xn, CONV_C, 1, 1, 1);
    ggml_tensor * x  = ggml_transpose(ctx, ggml_reshape_3d(ctx, xr, CONV_C, 1, 1));

    ggml_tensor * taps = ggml_view_3d(ctx, gr, CONV_K - 1, CONV_C, 1, (CONV_K - 1)*sizeof(float), CONV_W*sizeof(float), 0);
    ggml_tensor * cx   = ggml_concat(ctx, taps, x, 0);
    ggml_set_name(cx, "conv_x");
    ggml_tensor * sc   = ggml_ssm_conv(ctx, cx, w);
    ggml_tensor * out  = ggml_silu(ctx, ggml_reshape_2d(ctx, sc, CONV_C, 1));
    ggml_set_name(out, "conv_out");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    // the shifted taps back into the cache row
    ggml_tensor * shifted = ggml_view_2d(ctx, cx, CONV_K - 1, CONV_C, cx->nb[1], sizeof(float));
    ggml_tensor * row     = ggml_view_2d(ctx, table, CONV_K - 1, CONV_C, (CONV_K - 1)*sizeof(float), ROW*table->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, shifted, row));

    ggml_backend_t backends[2] = { backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "ggml_backend_sched_alloc_graph failed\n");
        g_log = nullptr;
        return res;
    }

    if (fused) {
        res.layout_ok = check_layout(gf, ids, gr, out);
    }

    bool ok = true;
    for (int e = 0; e < N_EVAL && ok; ++e) {
        const int32_t id = ROW;
        ggml_backend_tensor_set(ids, &id, 0, sizeof(id));
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            res.out[e].resize(ggml_nbytes(out));
            ggml_backend_tensor_get(out, res.out[e].data(), 0, ggml_nbytes(out));
            res.table[e].resize(ggml_nbytes(table));
            ggml_backend_tensor_get(table, res.table[e].data(), 0, ggml_nbytes(table));
        }
    }
    res.ok = ok;

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);
    g_log = nullptr;
    return res;
}

// B and C for one scenario; tag names the fused path's check log line ("gdn-state-check", "conv-state-check")
static bool check_scenario(const char * name, const char * tag, const run_result & ref, const run_result & fus) {
    bool pass = ref.ok && fus.ok;
    if (!pass) {
        fprintf(stderr, "%s: a graph failed to evaluate (reference %d, fused %d)\n", name, ref.ok, fus.ok);
    }
    pass &= fus.layout_ok;

    // B: bytes, per evaluation (eager, capture, replay)
    for (int e = 0; e < N_EVAL && ref.ok && fus.ok; ++e) {
        if (ref.out[e] != fus.out[e]) {
            fprintf(stderr, "%s: check B FAILED: evaluation %d: the outputs differ from the reference\n", name, e);
            pass = false;
        }
        if (ref.table[e] != fus.table[e]) {
            fprintf(stderr, "%s: check B FAILED: evaluation %d: the recurrent cache differs from the reference\n", name, e);
            pass = false;
        }
    }

    // C: the fused path ran, with the right id, and the reference did not take it
    const std::string want = "ids[1]=" + std::to_string(ROW);
    if (count(fus.log, tag) == 0 || count(fus.log, want.c_str()) == 0) {
        fprintf(stderr, "%s: check C FAILED: the fused run has no %s line with %s\n", name, tag, want.c_str());
        pass = false;
    }
    if (count(fus.log, "OUT OF RANGE") != 0) {
        fprintf(stderr, "%s: check C FAILED: the fused run read an out of range state id\n", name);
        pass = false;
    }
    if (count(ref.log, tag) != 0) {
        fprintf(stderr, "%s: check C FAILED: the reference run took the fused path\n", name);
        pass = false;
    }
    if (count(fus.log, "gathering instead") != 0 || count(ref.log, "gathering instead") != 0) {
        fprintf(stderr, "%s: check C FAILED: the planner fell back to the gather (overlap guard)\n", name);
        pass = false;
    }

    // the capture and replay are only exercised where CUDA graphs are available: built in (GGML_CUDA_GRAPHS), not
    // disabled by the environment (the backend disables them whenever GGML_CUDA_DISABLE_GRAPHS is set, to any value)
    // and not by the GPU (pre-Volta; logged under GGML_CUDA_GRAPH_DEBUG)
#ifdef GDN_TEST_CUDA_GRAPHS
    const bool graphs = getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr &&
        count(fus.log, "disabling CUDA graphs due to GPU architecture") == 0;
#else
    const bool graphs = false;
#endif
    if (graphs) {
        for (const run_result * r : { &ref, &fus }) {
            if (count(r->log, "CUDA graph warmup complete") == 0) {
                fprintf(stderr, "%s: check C FAILED: the %s run never captured a CUDA graph\n", name,
                        r == &ref ? "reference" : "fused");
                pass = false;
            }
        }
    } else {
        fprintf(stderr, "%s: CUDA graphs are not available (build, GGML_CUDA_DISABLE_GRAPHS or GPU): all three "
                "evaluations ran eagerly, the capture check is skipped\n", name);
    }

    fprintf(stderr, "%s: %s\n", name, pass ? "OK" : "FAILED");
    return pass;
}

int main() {
    // the CUDA backend reads these once, into statics: set them before any backend call
    set_env("GGML_CUDA_FUSE_GDN_STATE", "1");
    set_env("GGML_CUDA_FUSE_GDN_STATE_MULTI", "1");
    set_env("GGML_CUDA_FUSE_CONV_STATE", "1");
    set_env("GGML_CUDA_GDN_STATE_CHECK", "1");
    set_env("GGML_CUDA_GRAPH_DEBUG", "1");

    ggml_log_set(log_cb, nullptr);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) {
        // not a failure of the code under test: tell CTest to mark the test skipped (SKIP_RETURN_CODE 77)
        fprintf(stderr, "skipped: no CUDA device\n");
        return 77;
    }

    std::vector<float> table0(D*N_ROWS);
    fill(table0, 7u, -0.5f, 0.5f);
    std::vector<float> conv0(CONV_W*N_ROWS);
    fill(conv0, 9u, -0.5f, 0.5f);

    const run_result ref  = run(dev, false, table0);
    const run_result fus  = run(dev, true, table0);
    const run_result cref = run_conv(dev, false, conv0);
    const run_result cfus = run_conv(dev, true, conv0);
    ggml_log_set(nullptr, nullptr);

    bool pass = check_scenario("gdn", "gdn-state-check", ref, fus);
    pass &= check_scenario("conv", "conv-state-check", cref, cfus);

    fprintf(stderr, "%s\n", pass ? "OK" : "FAILED");
    return pass ? 0 : 1;
}
