// Regression test for the CUDA Q8 reuse slots (GGML_CUDA_Q8_REUSE=1) under the exact-columns path
// (LLAMA_EXPERT_STORE_SPLIT_COLS=1).
//
// The CUDA backend reads both switches once, into statics, so one process can only test one setting. The test
// therefore runs itself twice: a child process computes the reference outputs with reuse off and writes them to
// stdout, then this process turns reuse on and computes the same graphs. Checked:
//   1. Two decode-shaped MMVQs (Q4_K weights, one F32 column) reading the same RMS_NORM output: the second one is
//      served from the first one's quantization (at least one hit). Before the exact-columns fix the reuse branch
//      was never reached with LLAMA_EXPERT_STORE_SPLIT_COLS=1, so this saw no hits.
//   2. The shared activation is overwritten in place between the two MMVQs: the second one must quantize again
//      (no hit), so it does not read the stale quantization.
//   3. Every output byte matches the reference computed with reuse off.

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

#ifndef _WIN32
#include <sys/wait.h>
#endif
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define popen  _popen
#define pclose _pclose
#define REF_PIPE_MODE "rb"   // the reference bytes are raw F32: text mode would translate newlines and stop at 0x1a
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
static void stdout_binary() { _setmode(_fileno(stdout), _O_BINARY); }
#else
#define REF_PIPE_MODE "r"
static void stdout_binary() {}
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

static constexpr int64_t N_EMBD = 4096;
static constexpr int64_t N_OUT  = 256;
static constexpr uint32_t MAGIC = 0x51385255; // "UR8Q"

static void fill(std::vector<float> & v, uint32_t seed) {
    uint32_t s = seed;
    for (auto & x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float) ((s >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
}

struct run_result {
    bool                 ok = false;
    std::vector<uint8_t> outputs; // A1, B1, A2, B2 as raw F32 bytes
    uint64_t             hits[2]   = {};
    uint64_t             misses[2] = {};
};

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

// Builds and evaluates the two graphs on the first CUDA device, one evaluation each.
static run_result run_graphs() {
    run_result res;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) {
        // not a failure of the code under test: tell CTest to mark the test skipped (SKIP_RETURN_CODE 77)
        fprintf(stderr, "skipped: no CUDA device\n");
        exit(77);
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto q8_stats = (ggml_backend_cuda_q8_reuse_stats_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q8_reuse_stats");
    if (!q8_stats) {
        fprintf(stderr, "the CUDA backend does not export ggml_backend_cuda_q8_reuse_stats\n");
        return res;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        fprintf(stderr, "could not initialise the CUDA backend\n");
        return res;
    }

    // weights and the input: a buffer that is not a compute buffer, as a model's weights are
    ggml_init_params wparams = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(wparams);
    ggml_tensor * w1 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, N_EMBD, N_OUT);
    ggml_tensor * w2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, N_EMBD, N_OUT);
    ggml_tensor * x  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N_EMBD);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> f(N_EMBD*N_OUT);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_K, N_EMBD)*N_OUT);
    for (ggml_tensor * w : { w1, w2 }) {
        fill(f, w == w1 ? 1u : 2u);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, f.data(), q.data(), 0, N_OUT, N_EMBD, nullptr);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
    }
    std::vector<float> xv(N_EMBD);
    fill(xv, 3u);
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

    // Activations live in a compute buffer (the reuse slots only serve those). Each graph gets its own buffer with
    // no aliasing between tensors, so the only write over the shared activation is the one the graph asks for.
    auto eval = [&](bool overwrite, int idx) -> bool {
        ggml_init_params cparams = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(cparams);
        ggml_tensor * y = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_tensor * a = ggml_mul_mat(ctx, w1, y);
        ggml_tensor * yb = overwrite ? ggml_scale_inplace(ctx, y, 2.0f) : y;
        ggml_tensor * b = ggml_mul_mat(ctx, w2, yb);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, a);
        ggml_build_forward_expand(gf, b);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        uint64_t h0 = 0, m0 = 0, h1 = 0, m1 = 0;
        q8_stats(backend, &h0, &m0);
        const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        q8_stats(backend, &h1, &m1);
        res.hits[idx]   = h1 - h0;
        res.misses[idx] = m1 - m0;

        if (ok) {
            for (ggml_tensor * t : { a, b }) {
                const size_t off = res.outputs.size();
                res.outputs.resize(off + ggml_nbytes(t));
                ggml_backend_tensor_get(t, res.outputs.data() + off, 0, ggml_nbytes(t));
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return ok;
    };

    res.ok = eval(false, 0) && eval(true, 1);

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(backend);
    return res;
}

static void set_common_env(bool reuse) {
    set_env("GGML_CUDA_Q8_REUSE", reuse ? "1" : "0");
    set_env("LLAMA_EXPERT_STORE_SPLIT_COLS", "1");
    // the counters move only when a graph is evaluated or captured, not on a CUDA graph replay
    set_env("GGML_CUDA_DISABLE_GRAPHS", "1");
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--reference") == 0) {
        set_common_env(false);
        run_result r = run_graphs();
        if (!r.ok) {
            return 1;
        }
        stdout_binary();
        const uint32_t magic = MAGIC;
        const uint64_t n = r.outputs.size();
        fwrite(&magic, sizeof(magic), 1, stdout);
        fwrite(&n, sizeof(n), 1, stdout);
        fwrite(r.outputs.data(), 1, n, stdout);
        fflush(stdout);
        return 0;
    }

    // The reference, with reuse off, from a child process: this process has not touched the backend yet.
    const std::string cmd = std::string("\"") + argv[0] + "\" --reference";
    FILE * pipe = popen(cmd.c_str(), REF_PIPE_MODE);
    if (!pipe) {
        fprintf(stderr, "could not run the reference process\n");
        return 1;
    }
    uint32_t magic = 0;
    uint64_t n = 0;
    std::vector<uint8_t> ref;
    bool read_ok = fread(&magic, sizeof(magic), 1, pipe) == 1 && magic == MAGIC && fread(&n, sizeof(n), 1, pipe) == 1;
    if (read_ok) {
        ref.resize(n);
        read_ok = fread(ref.data(), 1, n, pipe) == n;
    }
    const int status = pclose(pipe);
#ifdef _WIN32
    const int code = status;
#else
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    if (code == 77) {
        // the child found no CUDA device: skip, as the child did (SKIP_RETURN_CODE 77)
        fprintf(stderr, "skipped: no CUDA device (reference process)\n");
        return 77;
    }
    if (!read_ok || code != 0) {
        fprintf(stderr, "the reference process failed (exit code %d)\n", code);
        return 1;
    }

    set_common_env(true);
    run_result r = run_graphs();
    if (!r.ok) {
        fprintf(stderr, "graph evaluation failed\n");
        return 1;
    }

    int failures = 0;
    printf("shared activation:      %llu hits, %llu misses\n", (unsigned long long) r.hits[0], (unsigned long long) r.misses[0]);
    printf("overwritten in between: %llu hits, %llu misses\n", (unsigned long long) r.hits[1], (unsigned long long) r.misses[1]);
    if (r.hits[0] < 1) {
        fprintf(stderr, "FAIL: the second MMVQ did not reuse the shared activation's quantization\n");
        failures++;
    }
    if (r.hits[1] != 0 || r.misses[1] < 2) {
        fprintf(stderr, "FAIL: expected 0 hits and 2 misses when the shared activation is overwritten in between\n");
        failures++;
    }
    if (r.outputs.size() != ref.size() || memcmp(r.outputs.data(), ref.data(), ref.size()) != 0) {
        size_t first = 0;
        while (first < ref.size() && first < r.outputs.size() && r.outputs[first] == ref[first]) {
            first++;
        }
        fprintf(stderr, "FAIL: outputs differ from the reuse-off reference (%zu vs %zu bytes, first difference at byte %zu)\n",
            r.outputs.size(), ref.size(), first);
        failures++;
    }
    // the in-place write must have changed the second graph's B, or check 2 proves nothing
    const size_t out_bytes = N_OUT*sizeof(float);
    if (r.outputs.size() == 4*out_bytes && memcmp(r.outputs.data() + out_bytes, r.outputs.data() + 3*out_bytes, out_bytes) == 0) {
        fprintf(stderr, "FAIL: the in-place write did not change the second MMVQ's output\n");
        failures++;
    }

    printf("%s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
}
