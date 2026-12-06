// Micro-benchmark for the one-warp MoE vector kernel (mul_mat_vec_q_moe), the kernel every MUL_MAT_ID width runs
// under GGML_CUDA_BATCH_INVARIANT=1. It times the kernel with and without the DGX Spark row prefetch on the same
// weights and inputs, and checks that both give the same output bytes.
//
// The CUDA backend reads GGML_CUDA_MOE_PREFETCH once, into a static, so the plain kernel runs in a child process
// (GGML_CUDA_MOE_PREFETCH=0) that sends its timings and output bytes back on stdout.
//
// Shapes are an expert layer of a 4096-wide MoE model with 2048-row experts: 8 expert records plus one all-zero
// record (the split bank's cleared slot) per bank, 8 routed slots per token, of which the first `resident` point at
// distinct records and the rest at the cleared record. Three ops are timed: up (one MUL_MAT_ID), gate+up+GLU (two
// MUL_MAT_IDs and swiglu_clamp, which the backend fuses) and down. Each graph holds one op per weight copy, and the
// copies together are larger than L2, so every op reads its weights from DRAM. A timed op includes the activation's
// Q8_1 quantization (a few microseconds).
//
// usage: bench-cuda-moe-vec [-r recs8.bin] [-g gate/up type] [-d down type] [-t tokens] [-n resident] [-i reps]
//   recs8.bin: 8 records of gate|up|down expert weights (2048x4096, 2048x4096, 4096x2048) in the given ggml types
//   (numbers, default 12 = Q4_K for gate/up and 13 = Q5_K for down). Without it the weights are random values
//   quantized on the CPU.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
#define REF_PIPE_MODE "rb"
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
static void stdout_binary() { _setmode(_fileno(stdout), _O_BINARY); }
#else
#define REF_PIPE_MODE "r"
static void stdout_binary() {}
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

static constexpr int64_t  D      = 4096; // model width
static constexpr int64_t  F      = 2048; // expert rows
static constexpr int      NE     = 8;    // expert records per bank
static constexpr int      NSLOT  = NE + 1; // plus the cleared record
static constexpr int      NUSED  = 8;    // routed slots per token
static constexpr int      NCOPY  = 4;    // weight copies, together larger than L2
static constexpr uint32_t MAGIC  = 0x4d4f4556; // "VEOM"
static constexpr int      NOPS   = 3;
static const char * const OP_NAMES[NOPS] = { "up", "gate+up+glu", "down" };

struct options {
    std::string recs;
    ggml_type   gt       = GGML_TYPE_Q4_K;
    ggml_type   dt       = GGML_TYPE_Q5_K;
    int         tokens   = 1;
    int         resident = 5;
    int         reps     = 50;
};

struct run_result {
    bool                 ok = false;
    double               us[NOPS] = {};
    std::vector<uint8_t> outputs;
};

static ggml_backend_dev_t find_cuda_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), GGML_CUDA_NAME) == 0) {
            return dev;
        }
    }
    return nullptr;
}

// gate, up, down records, NE of each, plus the zero record at slot NE
static bool load_weights(const options & o, std::vector<uint8_t> w[3]) {
    const size_t gsz = ggml_row_size(o.gt, D)*F, dsz = ggml_row_size(o.dt, F)*D;
    const size_t sz[3] = { gsz, gsz, dsz };
    for (int p = 0; p < 3; ++p) {
        w[p].assign(sz[p]*NSLOT, 0);
    }
    if (!o.recs.empty()) {
        FILE * f = fopen(o.recs.c_str(), "rb");
        if (!f) {
            perror(o.recs.c_str());
            return false;
        }
        for (int e = 0; e < NE; ++e) {
            for (int p = 0; p < 3; ++p) {
                if (fread(w[p].data() + e*sz[p], 1, sz[p], f) != sz[p]) {
                    fprintf(stderr, "%s: short read in record %d\n", o.recs.c_str(), e);
                    fclose(f);
                    return false;
                }
            }
        }
        const bool tail = fgetc(f) != EOF;
        fclose(f);
        if (tail) {
            fprintf(stderr, "%s: longer than %d records of these types\n", o.recs.c_str(), NE);
            return false;
        }
        return true;
    }
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> f(D*F);
    for (int p = 0; p < 3; ++p) {
        const ggml_type t = p < 2 ? o.gt : o.dt;
        const int64_t k = p < 2 ? D : F, rows = p < 2 ? F : D;
        for (int e = 0; e < NE; ++e) {
            for (auto & v : f) {
                v = nd(rng);
            }
            ggml_quantize_chunk(t, f.data(), w[p].data() + e*sz[p], 0, rows, k, nullptr);
        }
    }
    return true;
}

// per token: `resident` distinct records in a token-dependent order, the other slots on the cleared record.
// Returns how many distinct records the tokens read.
static int64_t make_routing(const options & o, std::vector<int32_t> & iv) {
    std::mt19937 rng(77);
    iv.assign(NUSED*o.tokens, NE);
    std::vector<bool> used(NE, false);
    for (int t = 0; t < o.tokens; ++t) {
        std::vector<int> p(NE);
        for (int e = 0; e < NE; ++e) {
            p[e] = e;
        }
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < o.resident; ++k) {
            iv[t*NUSED + k] = p[k];
            used[p[k]] = true;
        }
    }
    return std::count(used.begin(), used.end(), true);
}

static run_result run(const options & o) {
    run_result res;

    std::vector<uint8_t> w[3];
    if (!load_weights(o, w)) {
        return res;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_device();
    if (!dev) {
        fprintf(stderr, "skipped: no CUDA device\n");
        exit(77);
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        fprintf(stderr, "could not initialise the CUDA backend\n");
        return res;
    }

    const int T = o.tokens;
    ggml_init_params wparams = { (3*NCOPY + 8)*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(wparams);
    ggml_tensor * wg[NCOPY], * wu[NCOPY], * wd[NCOPY];
    for (int c = 0; c < NCOPY; ++c) {
        wg[c] = ggml_new_tensor_3d(ctx_w, o.gt, D, F, NSLOT);
        wu[c] = ggml_new_tensor_3d(ctx_w, o.gt, D, F, NSLOT);
        wd[c] = ggml_new_tensor_3d(ctx_w, o.dt, F, D, NSLOT);
    }
    ggml_tensor * x   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, D, 1, T);
    ggml_tensor * h   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, F, NUSED, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, NUSED, T);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int c = 0; c < NCOPY; ++c) {
        ggml_backend_tensor_set(wg[c], w[0].data(), 0, w[0].size());
        ggml_backend_tensor_set(wu[c], w[1].data(), 0, w[1].size());
        ggml_backend_tensor_set(wd[c], w[2].data(), 0, w[2].size());
    }

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xv(D*T), hv(F*NUSED*T);
    for (auto & v : xv) {
        v = nd(rng);
    }
    for (auto & v : hv) {
        v = nd(rng);
    }
    std::vector<int32_t> iv;
    make_routing(o, iv);
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(h, hv.data(), 0, ggml_nbytes(h));
    ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));

    res.ok = true;
    for (int op = 0; op < NOPS && res.ok; ++op) {
        ggml_init_params cparams = { 8*NCOPY*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(cparams);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * out[NCOPY];
        for (int c = 0; c < NCOPY; ++c) {
            if (op == 0) {
                out[c] = ggml_mul_mat_id(ctx, wu[c], x, ids);
            } else if (op == 1) {
                ggml_tensor * g = ggml_mul_mat_id(ctx, wg[c], x, ids);
                ggml_tensor * u = ggml_mul_mat_id(ctx, wu[c], x, ids);
                out[c] = ggml_swiglu_clamp(ctx, g, u, 10.0f);
            } else {
                out[c] = ggml_mul_mat_id(ctx, wd[c], h, ids);
            }
            ggml_build_forward_expand(gf, out[c]);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        // warm-up, then the outputs of every copy (same weights, so the same bytes) are kept for the comparison
        res.ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        for (int c = 0; c < NCOPY && res.ok; ++c) {
            const size_t off = res.outputs.size();
            res.outputs.resize(off + ggml_nbytes(out[c]));
            ggml_backend_tensor_get(out[c], res.outputs.data() + off, 0, ggml_nbytes(out[c]));
        }
        double best = 1e30;
        for (int round = 0; round < 5 && res.ok; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < o.reps && res.ok; ++r) {
                res.ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            }
            const auto t1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count()/(o.reps*NCOPY));
        }
        res.us[op] = best;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_free(backend);
    return res;
}

static void set_common_env(bool prefetch) {
    set_env("GGML_CUDA_BATCH_INVARIANT", "1"); // every MUL_MAT_ID width on the one-warp MoE kernel
    set_env("GGML_CUDA_BI_FUSE", "1");         // gate+up+GLU fused, as in production
    set_env("GGML_CUDA_MOE_PREFETCH", prefetch ? "1" : "0");
}

int main(int argc, char ** argv) {
    options o;
    bool child = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has_val = i + 1 < argc;
        if (a == "--child") {
            child = true;
        } else if (a == "-r" && has_val) {
            o.recs = argv[++i];
        } else if (a == "-g" && has_val) {
            o.gt = (ggml_type) atoi(argv[++i]);
        } else if (a == "-d" && has_val) {
            o.dt = (ggml_type) atoi(argv[++i]);
        } else if (a == "-t" && has_val) {
            o.tokens = std::max(1, std::min(8, atoi(argv[++i])));
        } else if (a == "-n" && has_val) {
            o.resident = std::max(0, std::min(NUSED, atoi(argv[++i])));
        } else if (a == "-i" && has_val) {
            o.reps = std::max(1, atoi(argv[++i]));
        } else {
            fprintf(stderr, "usage: %s [-r recs8.bin] [-g gate/up type] [-d down type] [-t tokens] [-n resident] [-i reps]\n", argv[0]);
            return 1;
        }
    }

    if (child) {
        set_common_env(false);
        run_result r = run(o);
        if (!r.ok) {
            return 1;
        }
        stdout_binary();
        const uint64_t n = r.outputs.size();
        fwrite(&MAGIC, sizeof(MAGIC), 1, stdout);
        fwrite(r.us, sizeof(r.us), 1, stdout);
        fwrite(&n, sizeof(n), 1, stdout);
        fwrite(r.outputs.data(), 1, n, stdout);
        fflush(stdout);
        return 0;
    }

    std::string cmd = std::string("\"") + argv[0] + "\" --child";
    for (int i = 1; i < argc; ++i) {
        cmd += std::string(" \"") + argv[i] + "\"";
    }
    FILE * pipe = popen(cmd.c_str(), REF_PIPE_MODE);
    if (!pipe) {
        fprintf(stderr, "could not run the child process\n");
        return 1;
    }
    run_result plain;
    uint32_t magic = 0;
    uint64_t n = 0;
    bool read_ok = fread(&magic, sizeof(magic), 1, pipe) == 1 && magic == MAGIC &&
                   fread(plain.us, sizeof(plain.us), 1, pipe) == 1 && fread(&n, sizeof(n), 1, pipe) == 1;
    if (read_ok) {
        plain.outputs.resize(n);
        read_ok = fread(plain.outputs.data(), 1, n, pipe) == n;
    }
    const int status = pclose(pipe);
#ifdef _WIN32
    const int code = status;
#else
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    if (code == 77) {
        fprintf(stderr, "skipped: no CUDA device (child process)\n");
        return 77;
    }
    if (!read_ok || code != 0) {
        fprintf(stderr, "the child process failed (exit code %d)\n", code);
        return 1;
    }

    set_common_env(true);
    run_result pf = run(o);
    if (!pf.ok) {
        fprintf(stderr, "graph evaluation failed\n");
        return 1;
    }

    // the weight bytes one op reads: the distinct records the tokens route to (the cleared record stays in L2)
    std::vector<int32_t> iv;
    const double n_used = (double) make_routing(o, iv);
    const double gsz = (double) ggml_row_size(o.gt, D)*F, dsz = (double) ggml_row_size(o.dt, F)*D;
    const double bytes[NOPS] = { n_used*gsz, 2*n_used*gsz, n_used*dsz };

    printf("types %s/%s, %d token(s), %d resident slot(s) of %d, %s weights\n", ggml_type_name(o.gt), ggml_type_name(o.dt),
        o.tokens, o.resident, NUSED, o.recs.empty() ? "random" : "recorded");
    printf("%-12s %12s %12s %10s %10s %8s\n", "op", "plain us", "prefetch us", "plain GB/s", "pf GB/s", "speedup");
    for (int op = 0; op < NOPS; ++op) {
        printf("%-12s %12.1f %12.1f %10.1f %10.1f %7.3fx\n", OP_NAMES[op], plain.us[op], pf.us[op],
            bytes[op]/plain.us[op]/1e3, bytes[op]/pf.us[op]/1e3, plain.us[op]/pf.us[op]);
    }

    size_t ndiff = 0;
    if (pf.outputs.size() != plain.outputs.size()) {
        printf("FAIL: output sizes differ (%zu vs %zu bytes)\n", pf.outputs.size(), plain.outputs.size());
        return 1;
    }
    for (size_t i = 0; i < pf.outputs.size(); ++i) {
        ndiff += pf.outputs[i] != plain.outputs[i];
    }
    printf("output bytes compared: %zu, differing: %zu\n", pf.outputs.size(), ndiff);
    printf("%s\n", ndiff == 0 ? "OK" : "FAILED");
    return ndiff == 0 ? 0 : 1;
}
