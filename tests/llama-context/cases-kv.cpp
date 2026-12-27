// KV cache state cases
//
#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_model_set_attn_rot, llama_arch_from_string

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

//
// streamed state
//

// an odd size splits the tensor data into many pieces
static constexpr size_t STREAM_BUF_SIZE = 61;

static bool stream_write(void * user_data, const void * src, size_t size) {
    auto & out = *(std::vector<uint8_t> *) user_data;
    out.insert(out.end(), (const uint8_t *) src, (const uint8_t *) src + size);
    return true;
}

struct stream_reader {
    const std::vector<uint8_t> & data;
    size_t pos       = 0;
    bool   fail_last = false; // fail the read that would take the last bytes
};

static bool stream_read(void * user_data, void * dst, size_t size) {
    auto & rd = *(stream_reader *) user_data;
    if (size > rd.data.size() - rd.pos || (rd.fail_last && rd.pos + size == rd.data.size())) {
        return false;
    }
    memcpy(dst, rd.data.data() + rd.pos, size);
    rd.pos += size;
    return true;
}

//
// reference run
//

// - decode all but the last token, saving the state to disk
// - decode the last token
// - generate n_predict tokens
// the logits it produces are the reference of every case with needs_baseline()
struct case_baseline : ctx_test {
    const char * name() const override { return "baseline"; }

    const char * description() const override {
        return "reference generation over the whole prompt, saves the state before the last token";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        auto n_past = 0;
        if (!common_prompt_batch_decode(ctx.get(), mr.tokens, (int) mr.tokens.size(), n_past, mr.params.n_batch, mr.params.out_file, true)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        generation_result result;
        if (!generate_tokens(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 0, result)) {
            return case_result::fail();
        }
        if (result.empty()) {
            return case_result::fail();
        }

        mr.baseline      = std::move(result);
        mr.have_baseline = true;

        return case_result::pass();
    }
};

//
// sequences
//

// - decode the same prefix into two sequences
// - remove sequence 0
// - verify that sequence 1 remains unchanged
struct case_seq_rm_isolated : ctx_test {
    const char * name() const override { return "seq_rm"; }

    const char * description() const override {
        return "removing one sequence leaves the state of the other sequences untouched";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        const size_t n_tokens = std::min<size_t>(mr.tokens.size(), 128);
        for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
            if (!decode_seq(ctx.get(), mr.tokens, 0, (llama_pos) n_tokens, seq_id, true)) {
                TLOG_ERR("%s: failed to decode the prompt for sequence %d\n", __func__, seq_id);
                return case_result::fail();
            }
        }

        std::vector<uint8_t> before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, before)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        std::vector<uint8_t> after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, after)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(before, after), "removing seq 0 changed the state of seq 1");

        return case_result::pass();
    }
};

// - load the state saved by the baseline case
// - replay its last token
// - generate again and compare against the baseline logits
struct case_state_load : ctx_test {
    const char * name() const override { return "state_load"; }

    const char * description() const override {
        return "a saved session replays to the same logits as the run that saved it";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        int n_past = 0;
        if (!load_state_replay_last(ctx.get(), mr.params.out_file, mr.tokens, n_past)) {
            return case_result::fail();
        }

        if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 0, mr.baseline, NMSE_THRESHOLD)) {
            return case_result::fail();
        }

        return case_result::pass();
    }
};

// - load the state saved by the baseline case and replay its last token
// - copy sequence 0 to sequence 1 over the given io path, clearing the cache in between
// - continue on sequence 1 and compare against the baseline logits
struct case_seq_cp : ctx_test {
    explicit case_seq_cp(bool on_device_) : on_device(on_device_) {}

    const char * name() const override { return on_device ? "cp_d" : "cp_h"; }

    const char * description() const override {
        return on_device ? "copying a sequence over the device io path keeps its state"
                         : "copying a sequence over the host io path keeps its state";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t flags = on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        TLOG_INF("io path: %s\n", on_device ? "device" : "host");

        int n_past = 0;
        if (!load_state_replay_last(ctx.get(), mr.params.out_file, mr.tokens, n_past)) {
            return case_result::fail();
        }

        {
            std::vector<uint8_t> seq_store;
            if (!get_seq_state(ctx.get(), 0, flags, seq_store)) {
                return case_result::fail();
            }
            TLOG_TRC("%s: seq 0 copied, %zu bytes\n", __func__, seq_store.size());

            llama_memory_clear(llama_get_memory(ctx.get()), true);
            TLOG_TRC("%s: kv cache cleared\n", __func__);

            if (!set_seq_state(ctx.get(), 1, flags, seq_store)) {
                return case_result::fail();
            }
            TLOG_TRC("%s: seq 1 restored, %zu bytes\n", __func__, seq_store.size());
        }

        if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 1, mr.baseline, NMSE_THRESHOLD)) {
            return case_result::fail();
        }

        return case_result::pass();
    }

private:
    bool on_device;
};

// - decode the same prefix on two sequences, interleaving seq 0 cells between the seq 1 cells
// - save the seq 1 state, free the interleaved seq 0 cells, and restore via the given io path
// - the restore destination is non-contiguous: scatter reads are batched per contiguous run
// - save again on the host and compare the two blobs byte for byte
struct case_seq_cp_scatter : ctx_test {
    explicit case_seq_cp_scatter(bool on_device_) : on_device(on_device_) {}

    const char * name() const override { return on_device ? "cp_d_s" : "cp_h_s"; }

    const char * description() const override {
        return "saving and restoring a sequence with a fragmented (scattered) cell range";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t flags = on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        TLOG_INF("io path: %s\n", on_device ? "device" : "host");

        // seq 0 cells 0,1,4 interleave the seq 1 cells 2,3,5
        if (!decode_one(ctx.get(), mr.tokens[0], 0, 0) ||
            !decode_one(ctx.get(), mr.tokens[1], 1, 0) ||
            !decode_one(ctx.get(), mr.tokens[0], 0, 1) ||
            !decode_one(ctx.get(), mr.tokens[1], 1, 1) ||
            !decode_one(ctx.get(), mr.tokens[2], 2, 0) ||
            !decode_one(ctx.get(), mr.tokens[2], 2, 1)) {
            TLOG_ERR("%s: failed to build the interleaved state\n", __func__);
            return case_result::fail();
        }

        // host blob: contains the KV data, used for the byte-for-byte comparison
        std::vector<uint8_t> state_before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            return case_result::fail();
        }

        // save via the io path under test
        std::vector<uint8_t> state_save;
        if (!get_seq_state(ctx.get(), 1, flags, state_save)) {
            return case_result::fail();
        }
        TLOG_TRC("%s: seq 1 saved via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

        // free seq 0's cells so the ring is fragmented: the restore destination (seq 1's interleaved cells) stays non-contiguous
        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        // restore via the io path under test
        if (!set_seq_state(ctx.get(), 1, flags, state_save)) {
            return case_result::fail();
        }
        TLOG_TRC("%s: seq 1 restored via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

        std::vector<uint8_t> state_after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_after)) {
            return case_result::fail();
        }

        // the blob is serialized in sequence cell order, so identical bytes iff the restore wrote the same KV
        CTX_REQUIRE(blobs_equal(state_before, state_after), "the restored KV state is not byte-identical to the saved state");

        return case_result::pass();
    }

private:
    bool on_device;
};

//
// sessions
//

// - save a sequence, erase it, restore it, save it again
// - the two blobs must be identical
// compares blobs rather than generated text: a partially restored cell still decodes to plausible tokens
struct case_state_roundtrip : ctx_test {
    const char * name() const override { return "rt"; }

    const char * description() const override {
        return "save, erase, restore, save again - the two blobs must be identical";
    }

    case_result run(model_run & mr) const override {
        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        common_batch batch = common_batch_get_one(ctx.get(), mr.tokens);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> blob_a;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_a)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        if (!set_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_a)) {
            TLOG_ERR("%s: failed to restore seq 0\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> blob_b;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_b)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(blob_a, blob_b), "the state changed across a save / erase / restore cycle");

        return case_result::pass();
    }
};

// the partial state holds what seq_rm cannot roll back: recurrent states and SWA windows
struct case_state_partial_size : ctx_test {
    const char * name() const override { return "ps"; }

    const char * description() const override {
        return "the partial state is not larger than the full state";
    }

    case_result run(model_run & mr) const override {
        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const llama_pos n_tokens = mr.tokens.size();
        const llama_pos n_half   = n_tokens / 2;

        if (!decode_seq(ctx.get(), mr.tokens, 0, n_half, 0, true)) {
            return case_result::fail();
        }

        const size_t partial_a = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const size_t full_a    = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        if (!decode_seq(ctx.get(), mr.tokens, n_half, n_tokens, 0, true)) {
            return case_result::fail();
        }

        const size_t partial_b = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const size_t full_b    = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        TLOG_INF("%s: partial %zu -> %zu, full %zu -> %zu\n", __func__, partial_a, partial_b, full_a, full_b);

        CTX_REQUIRE(partial_a <= full_a && partial_b <= full_b, "the partial state is larger than the full state");

        return case_result::pass();
    }
};

// a failed restore must leave the sequence empty and must not change the logits of other sequences
struct case_state_restore_failure : ctx_test {
    const char * name() const override { return "rf"; }

    const char * description() const override {
        return "restoring a corrupted state fails and leaves the other sequences untouched";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 4;
        opts.kv_unified = 1;

        // without flash attention, corrupted data left behind by the restore shows up as NaN logits on the other sequences
        opts.fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (mem == nullptr) {
            TLOG_INF("no memory to test\n");
            return case_result::pass();
        }

        const auto decode = [&](const llama_tokens & inp, llama_seq_id seq_id, std::vector<float> * logits_out) {
            if (!decode_tokens(ctx.get(), inp, seq_id)) {
                TLOG_ERR("%s: failed to decode on sequence %d\n", __func__, seq_id);
                return false;
            }

            if (logits_out && !get_current_logits(ctx.get(), *logits_out)) {
                TLOG_ERR("%s: failed to get logits\n", __func__);
                return false;
            }

            return true;
        };

        const llama_tokens tokens_save  (mr.tokens.begin(), mr.tokens.begin() + std::min<size_t>(24, mr.tokens.size()));
        const llama_tokens tokens_verify(mr.tokens.end() - std::min<size_t>(8, mr.tokens.size()), mr.tokens.end());

        // the cases share a working directory, so the state file is named after the model
        const std::string path = "state-restore-failure." + mr.name + ".tmp.bin";

        llama_memory_clear(mem, true);

        std::vector<float> baseline;
        if (!decode(tokens_verify, 1, &baseline)) {
            return case_result::fail();
        }

        const std::vector<std::pair<const char *, std::function<bool()>>> sub_cases = {
            { "buffer", [&]() {
                std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
                GGML_ASSERT(llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == state.size());
                llama_memory_seq_rm(mem, 0, -1, -1);

                if (!corrupt_state(state)) {
                    return false;
                }

                return llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) == 0;
            }},
            { "file", [&]() {
                GGML_ASSERT(llama_state_seq_save_file(ctx.get(), path.c_str(), 0, tokens_save.data(), tokens_save.size()) > 0);
                llama_memory_seq_rm(mem, 0, -1, -1);

                std::vector<uint8_t> data;
                {
                    std::ifstream f(path, std::ios::binary);
                    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                }

                if (!corrupt_state(data)) {
                    std::remove(path.c_str());
                    return false;
                }

                {
                    std::ofstream f(path, std::ios::binary);
                    f.write((const char *) data.data(), data.size());
                }

                llama_tokens tokens_out(tokens_save.size());
                size_t n_token_count = 0;
                const size_t nread = llama_state_seq_load_file(ctx.get(), path.c_str(), 0, tokens_out.data(), tokens_out.size(), &n_token_count);
                std::remove(path.c_str());

                return nread == 0;
            }},
            { "stream", [&]() {
                std::vector<uint8_t> state;
                GGML_ASSERT(get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state));

                stream_reader rd { state, 0, true };

                return llama_state_seq_set_data_stream(ctx.get(), stream_read, &rd, STREAM_BUF_SIZE, 0, LLAMA_STATE_SEQ_FLAGS_NONE) == 0;
            }},
            { "device", [&]() {
                std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE));
                GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) == state.size());
                llama_memory_seq_rm(mem, 0, -1, -1);

                // the state starts with the magic and the source seq_id; the seq_id selects the stored device data
                const llama_seq_id seq_id_unknown = 3;

                std::vector<std::vector<uint8_t>> inputs(5, state);
                inputs[0][0] ^= 0xff;
                inputs[1].resize(sizeof(uint32_t) / 2);
                inputs[2].resize(sizeof(uint32_t) + sizeof(llama_seq_id) / 2);
                memcpy(inputs[3].data() + sizeof(uint32_t), &seq_id_unknown, sizeof(seq_id_unknown));
                inputs[4].resize(sizeof(uint32_t) + sizeof(llama_seq_id) + 1);

                for (const auto & data : inputs) {
                    if (llama_state_seq_set_data_ext(ctx.get(), data.data(), data.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0) {
                        return false;
                    }
                }

                return true;
            }},
        };

        for (const auto & [name, restore_failed] : sub_cases) {
            llama_memory_clear(mem, true);

            if (!decode(tokens_save, 0, nullptr)) {
                return case_result::fail();
            }

            CTX_REQUIRE(restore_failed(), std::string(name) + ": restoring a corrupted state did not fail");

            CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == -1,
                    std::string(name) + ": the sequence is not empty after a failed restore");

            std::vector<float> logits;
            if (!decode(tokens_verify, 1, &logits)) {
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(baseline.data(), logits.data(), logits.size());

            CTX_REQUIRE(diff.n_nan == 0 && diff.diff_max <= 1e-6f,
                    std::string(name) + ": the logits changed after a failed restore (max diff = " +
                        std::to_string(diff.diff_max) + ", nan = " + std::to_string(diff.n_nan) + ")");

            TLOG_TRC("%s: %s: logits match (max diff = %g)\n", __func__, name, (double) diff.diff_max);
        }

        return case_result::pass();
    }
};

// the streamed state API gives the bytes of the buffered one and restores them
struct case_state_stream : ctx_test {
    const char * name() const override { return "strm"; }

    const char * description() const override {
        return "save and restore through the streamed state API with a small buffer; a read that fails on the last bytes leaves the sequence empty";
    }

    case_result run(model_run & mr) const override {
        // seq 0 is not in the last stream, so its state ends with the empty streams of the other sequences
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 0;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (mem == nullptr) {
            TLOG_INF("no memory to test\n");
            return case_result::pass();
        }

        const llama_pos n = std::min<llama_pos>(32, mr.tokens.size());
        CTX_REQUIRE(n >= 2, "the prompt is too short");

        if (!decode_seq(ctx.get(), mr.tokens, 0, n - 1, 0, false)) {
            return case_result::fail();
        }

        std::vector<uint8_t> state;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
            return case_result::fail();
        }

        std::vector<uint8_t> streamed;
        const size_t n_written = llama_state_seq_get_data_stream(ctx.get(), stream_write, &streamed, STREAM_BUF_SIZE, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        CTX_REQUIRE(n_written == streamed.size(), "the streamed save returned a wrong size");
        CTX_REQUIRE(blobs_equal(state, streamed), "the streamed save differs from llama_state_seq_get_data");

        std::vector<float> logits_ref;
        if (!decode_one(ctx.get(), mr.tokens[n - 1], n - 1, 0) || !get_current_logits(ctx.get(), logits_ref)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        stream_reader rd { streamed };
        const size_t n_read = llama_state_seq_set_data_stream(ctx.get(), stream_read, &rd, STREAM_BUF_SIZE, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        CTX_REQUIRE(n_read == streamed.size() && rd.pos == streamed.size(), "the streamed restore failed");

        std::vector<float> logits;
        if (!decode_one(ctx.get(), mr.tokens[n - 1], n - 1, 0) || !get_current_logits(ctx.get(), logits)) {
            return case_result::fail();
        }

        const logits_diff diff = compare_logits(logits_ref.data(), logits.data(), logits.size());
        CTX_REQUIRE(diff.n_nan == 0 && diff.diff_max <= 1e-6f,
                "the logits after the streamed restore differ (max diff = " + std::to_string(diff.diff_max) + ")");

        stream_reader rd_fail { streamed, 0, true };
        CTX_REQUIRE(llama_state_seq_set_data_stream(ctx.get(), stream_read, &rd_fail, STREAM_BUF_SIZE, 0, LLAMA_STATE_SEQ_FLAGS_NONE) == 0,
                "a read that fails on the last bytes did not fail the restore");
        CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == -1, "the sequence is not empty after a failed streamed restore");

        return case_result::pass();
    }
};

// a streamed restore that fails on the last bytes must zero all that it wrote, in every part of a composite memory
// the tensor data is set to NaN, and the free cells stay in the KV view of the next sequence: a cell that is not zeroed gives NaN logits
struct case_state_stream_failure_nan : ctx_test {
    const char * name() const override { return "snan"; }

    const char * description() const override {
        return "a streamed restore of NaN tensor data that fails on the last bytes does not change the logits of another sequence";
    }

    case_result run(model_run & mr) const override {
        // unified, so that the cells of seq 0 are in the KV view of seq 1; no flash attention, as it skips the masked cells
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;
        opts.fa         = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (mem == nullptr) {
            TLOG_INF("no memory to test\n");
            return case_result::pass();
        }

        const size_t n = std::min<size_t>(16, mr.tokens.size() / 2);
        CTX_REQUIRE(n >= 2, "the prompt is too short");

        const llama_tokens tokens_a(mr.tokens.begin(),     mr.tokens.begin() + n);
        const llama_tokens tokens_b(mr.tokens.begin() + n, mr.tokens.begin() + 2*n);
        const llama_tokens tokens_verify(mr.tokens.begin(), mr.tokens.begin() + n/2);

        llama_memory_clear(mem, true);

        std::vector<float> baseline;
        if (!decode_tokens(ctx.get(), tokens_verify, 1) || !get_current_logits(ctx.get(), baseline)) {
            return case_result::fail();
        }

        // the same positions with other tokens: the bytes that differ are tensor data
        std::vector<uint8_t> state_a;
        std::vector<uint8_t> state_b;

        llama_memory_clear(mem, true);
        if (!decode_tokens(ctx.get(), tokens_a, 0) || !get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_a)) {
            return case_result::fail();
        }

        llama_memory_clear(mem, true);
        if (!decode_tokens(ctx.get(), tokens_b, 0) || !get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_b)) {
            return case_result::fail();
        }

        llama_memory_clear(mem, true);

        if (state_a.size() != state_b.size()) {
            TLOG_INF("the state size depends on the tokens, skip\n");
            return case_result::pass();
        }

        size_t n_nan = 0;
        for (size_t i = 0; i < state_a.size(); ++i) {
            if (state_a[i] != state_b[i]) {
                state_a[i] = 0xff;
                n_nan++;
            }
        }
        CTX_REQUIRE(n_nan > 0, "the states of different tokens are equal");

        stream_reader rd { state_a, 0, true };
        CTX_REQUIRE(llama_state_seq_set_data_stream(ctx.get(), stream_read, &rd, STREAM_BUF_SIZE, 0, LLAMA_STATE_SEQ_FLAGS_NONE) == 0,
                "a read that fails on the last bytes did not fail the restore");
        CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == -1, "the sequence is not empty after a failed streamed restore");

        std::vector<float> logits;
        if (!decode_tokens(ctx.get(), tokens_verify, 1) || !get_current_logits(ctx.get(), logits)) {
            return case_result::fail();
        }

        const logits_diff diff = compare_logits(baseline.data(), logits.data(), logits.size());
        CTX_REQUIRE(diff.n_nan == 0 && diff.diff_max <= 1e-6f,
                "the logits changed after a failed streamed restore (max diff = " + std::to_string(diff.diff_max) + ", nan = " + std::to_string(diff.n_nan) + ")");

        return case_result::pass();
    }
};

// a KV state saved with attention rotation enabled must restore only into a context with the
// same setting
// note: rotation is only active for quantized KV caches with a head size that is a multiple of
//       64, for other models the restore into the rotation-disabled context is valid and the
//       test passes vacuously
struct case_state_rotation : ctx_test {
    const char * name() const override { return "rot"; }

    const char * description() const override {
        return "a state saved with attention rotation restores only into a matching context";
    }

    case_result run(model_run & mr) const override {
        const auto make_context = [&](ggml_type type_k, ggml_type type_v, bool disable_rotation) {
            // a setting of the model, not of the process - a sweep that runs several models at a
            //   time must not let this leak into the contexts of another model
            llama_model_set_attn_rot(mr.model, !disable_rotation);

            ctx_opts opts;
            opts.n_ctx    = 32;
            opts.n_batch  = 1;
            opts.n_ubatch = 1;
            opts.type_k   = type_k;
            opts.type_v   = type_v;
            opts.fa       = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            // probing whether this KV type is supported is expected to fail for some models
            opts.quiet = true;

            return mr.ctx(opts);
        };

        std::vector<std::pair<ggml_type, ggml_type>> type_pairs;
        for (const auto & types : { std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0} }) {
            if (make_context(types.first, types.second, false)) {
                type_pairs.push_back(types);
            }
        }
        if (type_pairs.empty()) {
            return case_result::skip("no supported quantized KV cache type combination");
        }

        bool success = true;
        for (const auto & types : type_pairs) {
            auto src = make_context(types.first, types.second, false);
            if (!src) {
                TLOG_ERR("%s: failed to create the source context\n", __func__);
                success = false;
                break;
            }

            llama_token token = 0;
            common_batch batch = common_batch_get_one(src.get(), &token, 1);
            if (llama_process(src.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                TLOG_ERR("%s: failed to decode a token\n", __func__);
                success = false;
                break;
            }

            std::vector<uint8_t> state;
            if (!get_seq_state(src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                if (state.empty()) {
                    continue; // no KV state to test
                }
                success = false;
                break;
            }

            auto matching = make_context(types.first, types.second, false);
            if (!matching || !set_seq_state(matching.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                TLOG_ERR("%s: failed to restore a matching rotation\n", __func__);
                success = false;
                break;
            }

            auto mismatched = make_context(types.first, types.second, true);
            if (!mismatched) {
                TLOG_ERR("%s: failed to create a mismatched rotation context\n", __func__);
                success = false;
                break;
            }
            // a model that does not use attention rotation accepts the mismatched restore
            if (set_seq_state(mismatched.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                TLOG_TRC("%s: state restored into rotation-disabled context, model does not use attention rotation\n", __func__);
            }
        }

        llama_model_set_attn_rot(mr.model, true); // the default, the cases that follow rely on it

        if (!success) {
            return case_result::fail();
        }

        return case_result::pass();
    }
};

// restore a sequence into a fragmented cache: the slots freed by the removed sequence are
// scattered between live cells of the other sequences, so the restore cannot claim one
// contiguous block
// the restored state must come back byte for byte, and the sequence must continue to behave
// exactly as the same sequence in a context where it was never removed
// ref: https://github.com/ggml-org/llama.cpp/issues/17527
struct case_state_restore_fragmented : ctx_test {
    const char * name() const override { return "frag"; }

    const char * description() const override {
        return "restore a sequence into a cache fragmented by the removal of another sequence";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the interleaved batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 3;
        opts.kv_unified = 1;
        opts.n_batch    = 3*70;
        opts.n_ubatch   = 3*70; // the interleaved prompt is a single multi-seq batch

        // ctx removes and restores seq 1, ctx_keep keeps it untouched as the reference
        llama_context_ptr ctx      = mr.ctx(opts);
        llama_context_ptr ctx_keep = mr.ctx(opts);
        if (!ctx || !ctx_keep) {
            return case_result::fail();
        }

        const llama_pos n_tokens = (llama_pos) std::min<size_t>(70, mr.tokens.size());

        // interleave the 3 sequences: 01201230123... - seq 1 owns every third cell
        const auto decode_interleaved = [&](llama_context * cur) {
            common_batch batch(cur);
            for (llama_pos i = 0; i < n_tokens; i++) {
                for (llama_seq_id s = 0; s < 3; ++s) {
                    batch.add(mr.tokens[i], i, s, false);
                }
            }
            batch.set_output(batch.size() - 1, true);

            return llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        if (!decode_interleaved(ctx.get()) || !decode_interleaved(ctx_keep.get())) {
            TLOG_ERR("%s: failed to decode the interleaved prompt\n", __func__);
            return case_result::fail();
        }

        TLOG_INF("%s: processed the prompt on seq 0, 1, 2 (%d tokens each)\n", __func__, n_tokens);

        std::vector<uint8_t> state_before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            return case_result::fail();
        }

        // clearing seq 1 leaves holes where its cells were - no contiguous block large enough
        // for the seq 1 state is left in the cache
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1);

        if (!set_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            TLOG_ERR("%s: failed to restore the seq state into a fragmented cache\n", __func__);
            return case_result::fail();
        }

        TLOG_INF("%s: restored seq 1 into a fragmented cache, %zu bytes\n", __func__, state_before.size());

        // the restore has to be lossless - the cells the sequence ends up in are irrelevant, its
        //   state has to come back exactly as it was saved
        std::vector<uint8_t> state_after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_after)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(state_before, state_after), "restoring into a fragmented cache changed the state of seq 1");

        // the restored sequence must continue exactly as the untouched one - decode the same token
        //   on seq 1 in both contexts and compare the logits they produce
        const llama_token token = gen_token(n_vocab, 1, n_tokens);

        if (!decode_one(ctx.get(), token, n_tokens, 1) || !decode_one(ctx_keep.get(), token, n_tokens, 1)) {
            TLOG_ERR("%s: failed to decode with the restored state\n", __func__);
            return case_result::fail();
        }

        const float * logits      = llama_get_logits(ctx.get());
        const float * logits_keep = llama_get_logits(ctx_keep.get());
        if (!logits || !logits_keep) {
            TLOG_ERR("%s: missing logits after the restore\n", __func__);
            return case_result::fail();
        }

        const logits_diff diff = compare_logits(logits, logits_keep, n_vocab);

        CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                "the logits of the restored seq 1 differ from the reference: nmse " + std::to_string(diff.nmse()));

        TLOG_INF("%s: restored seq 1 continued identically to the reference, nmse %g\n", __func__, diff.nmse());

        return case_result::pass();
    }
};

//
// a context per sequence
//

// - a context whose sequences have different sizes (n_ctx_seqs) and a reference with the same, larger size for all
// - batches that span the small streams and the large one, with a large stream past the end of the small ones
// - a K-shift of a small stream computes as in the reference
// - a small sequence copied (seq_cp) and restored into the large stream continues as the reference does, also when a
//   state is restored into the source stream before the copy reaches the K/V tensors at the next decode
// - the state of a sequence longer than a small stream is refused there, and leaves that sequence empty
// - one sequence with its own size is a context of that size
struct case_ctx_seqs : ctx_test {
    const char * name() const override { return "ctx_seqs"; }

    const char * description() const override {
        return "sequences with their own context sizes compute as with an even split, move up, and refuse to move down";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the batches span several sequences";
        }
        if (arch_has_learned_positions(mr.model) && llama_model_n_ctx_train(mr.model) < 512) {
            return "the test goes past the positions the model has learned";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const uint32_t n_small = 256;
        const uint32_t n_large = 768;

        ctx_opts opts_ref;
        opts_ref.n_seq_max  = 3;
        opts_ref.kv_unified = 0;
        opts_ref.n_ctx      = 3*n_large;

        ctx_opts opts = opts_ref;
        opts.n_ctx_seqs = { n_small, n_large, n_small };
        opts.quiet      = true;

        llama_context_ptr ctx_ref = mr.ctx(opts_ref);
        if (!ctx_ref) {
            return case_result::fail();
        }
        llama_context_ptr ctx = mr.ctx(opts);
        if (!ctx || !llama_get_memory(ctx.get())) {
            return case_result::skip("the memory has no context per sequence");
        }

        CTX_REQUIRE(llama_n_ctx_of_seq(ctx.get(), 0) == n_small && llama_n_ctx_of_seq(ctx.get(), 1) == n_large &&
                    llama_n_ctx_of_seq(ctx.get(), 2) == n_small && llama_n_ctx_seq(ctx.get()) == n_large,
                    "the context of each sequence is not the one asked for");

        // one sequence: a plain context of its size
        {
            ctx_opts opts_one = opts;
            opts_one.n_seq_max  = 1;
            opts_one.n_ctx_seqs = { n_small };
            llama_context_ptr ctx_one = mr.ctx(opts_one);
            CTX_REQUIRE(ctx_one, "a single sequence with its own size did not make a context");
            CTX_REQUIRE(llama_n_ctx(ctx_one.get()) == n_small && llama_n_ctx_of_seq(ctx_one.get(), 0) == n_small,
                        "a single sequence did not get its size");
            CTX_REQUIRE(decode_gen(ctx_one.get(), n_vocab, 0, 0, 16), "failed to decode in a single sequence context");
        }

        // the batch, decoded in both contexts; the logits of its outputs must agree
        const auto decode_both = [&](const std::vector<std::pair<llama_seq_id, llama_pos>> & toks, const char * what) -> case_result {
            for (llama_context * cur : { ctx.get(), ctx_ref.get() }) {
                common_batch batch(cur);
                for (size_t i = 0; i < toks.size(); ++i) {
                    const auto [s, p] = toks[i];
                    const bool last_of_seq = i + 1 == toks.size() || toks[i + 1].first != s;
                    batch.add(gen_token(n_vocab, s, p), p, s, last_of_seq);
                }
                if (llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    return case_result::fail(std::string("failed to decode ") + what);
                }
            }
            for (size_t i = 0; i < toks.size(); ++i) {
                if (i + 1 < toks.size() && toks[i + 1].first == toks[i].first) {
                    continue;
                }
                const float * a = llama_get_logits_ith(ctx_ref.get(), (int32_t) i);
                const float * b = llama_get_logits_ith(ctx.get(),     (int32_t) i);
                if (!a || !b) {
                    return case_result::fail(std::string("missing logits of ") + what);
                }
                const logits_diff diff = compare_logits(a, b, n_vocab);
                if (diff.nmse() > NMSE_THRESHOLD) {
                    return case_result::fail(std::string(what) + ": seq " + std::to_string(toks[i].first) +
                            " differs from the even split, nmse " + std::to_string(diff.nmse()));
                }
            }
            return case_result::pass();
        };

        const auto run_of = [](llama_seq_id s, llama_pos p0, llama_pos p1, std::vector<std::pair<llama_seq_id, llama_pos>> & out) {
            for (llama_pos p = p0; p < p1; ++p) {
                out.emplace_back(s, p);
            }
        };

        // the two small streams in one batch, the large stream between them is idle (a hole with LLAMA_KV_STREAM_HOLES=1)
        {
            std::vector<std::pair<llama_seq_id, llama_pos>> toks;
            run_of(0, 0, 100, toks);
            run_of(2, 0, 100, toks);
            const case_result res = decode_both(toks, "the small streams");
            if (res.status != test_status::PASS) {
                return res;
            }
        }

        // the large stream past the size of the small ones
        {
            std::vector<std::pair<llama_seq_id, llama_pos>> toks;
            run_of(1, 0, 400, toks);
            const case_result res = decode_both(toks, "the large stream");
            if (res.status != test_status::PASS) {
                return res;
            }
        }

        // one step of every sequence: the batch views each stream as far as the large one
        {
            const case_result res = decode_both({ { 0, 100 }, { 1, 400 }, { 2, 100 } }, "a step of all streams");
            if (res.status != test_status::PASS) {
                return res;
            }
        }

        TLOG_INF("%s: unequal streams computed as the even split\n", __func__);

        llama_memory_t mem = llama_get_memory(ctx.get());

        std::vector<uint8_t> state_small;
        std::vector<uint8_t> state_other;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_small) ||
            !get_seq_state(ctx.get(), 2, LLAMA_STATE_SEQ_FLAGS_NONE, state_other)) {
            return case_result::fail();
        }

        // a K-shift of a small stream: the shift graph rotates each stream's own cells only
        if (llama_memory_can_shift(mem)) {
            bool shifted = true;
            for (llama_context * cur : { ctx.get(), ctx_ref.get() }) {
                llama_memory_t m = llama_get_memory(cur);
                shifted = shifted && llama_memory_seq_rm(m, 2, 0, 20);
                if (shifted) {
                    llama_memory_seq_add(m, 2, 20, -1, -20);
                }
            }
            if (shifted) {
                const case_result res = decode_both({ { 2, 81 } }, "a step after a K-shift of a small stream");
                if (res.status != test_status::PASS) {
                    return res;
                }
                TLOG_INF("%s: a K-shift of a small stream computed as the even split\n", __func__);
            }
        }

        // the reference continues seq 0, the moved copy has to give the same logits
        const llama_token tok_next = gen_token(n_vocab, 0, 101);
        if (!decode_one(ctx_ref.get(), tok_next, 101, 0)) {
            return case_result::fail("failed to decode the reference step");
        }
        const std::vector<float> logits_ref(llama_get_logits_ith(ctx_ref.get(), -1), llama_get_logits_ith(ctx_ref.get(), -1) + n_vocab);

        const auto check_moved = [&](const char * how) -> case_result {
            if (!decode_one(ctx.get(), tok_next, 101, 1)) {
                return case_result::fail(std::string("failed to decode after the ") + how);
            }
            const logits_diff diff = compare_logits(logits_ref.data(), llama_get_logits_ith(ctx.get(), -1), n_vocab);
            if (diff.nmse() > NMSE_THRESHOLD) {
                return case_result::fail(std::string("the sequence moved by ") + how + " differs, nmse " + std::to_string(diff.nmse()));
            }
            return case_result::pass();
        };

        // a copy of the small sequence into the large stream (the server's move to a larger slot); before the next
        // decode applies the copy, the source stream gets another state (the server reuses the slot it left)
        CTX_REQUIRE(seq_rm(ctx.get(), 1), "failed to clear the large stream");
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        CTX_REQUIRE(seq_rm(ctx.get(), 0), "failed to clear the small stream");
        CTX_REQUIRE(set_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_other), "failed to restore into the source stream");
        {
            const case_result res = check_moved("seq_cp");
            if (res.status != test_status::PASS) {
                return res;
            }
        }

        // a restore of the small sequence's state into the large stream
        CTX_REQUIRE(seq_rm(ctx.get(), 1), "failed to clear the large stream");
        CTX_REQUIRE(set_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_small), "the state of a small stream did not restore into the large one");
        {
            const case_result res = check_moved("a state restore");
            if (res.status != test_status::PASS) {
                return res;
            }
        }

        TLOG_INF("%s: a small sequence moved to the large stream continues as before\n", __func__);

        // a state with more cells than a small stream has is refused there, and the restore is undone
        if (!decode_gen(ctx.get(), n_vocab, 1, 102, 300)) {
            return case_result::fail("failed to grow the large stream");
        }
        std::vector<uint8_t> state_large;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_large)) {
            return case_result::fail();
        }
        // a recurrent state, or a cache that keeps only a window, can hold fewer cells than the small stream has
        const bool fits_small = llama_memory_seq_pos_max(mem, 1) - llama_memory_seq_pos_min(mem, 1) < (llama_pos) n_small;
        if (llama_state_seq_set_data_ext(ctx.get(), state_large.data(), state_large.size(), 2, LLAMA_STATE_SEQ_FLAGS_NONE) != 0) {
            CTX_REQUIRE(fits_small, "a state larger than the small stream was restored into it");

            TLOG_INF("%s: a sequence that keeps fewer cells than a small stream has restored there\n", __func__);
        } else {
            CTX_REQUIRE(llama_memory_seq_pos_max(mem, 2) == -1, "the refused restore left cells in the small stream");

            TLOG_INF("%s: a sequence larger than a small stream was refused there\n", __func__);
        }

        return case_result::pass();
    }
};

//
// no_alloc
//

// - load a second instance of the model with no_alloc, so the tensor data stays on disk
// - create a context from it, which reserves the compute graphs over the dummy buffers
// - the memory use must still be reported, and nothing real may be allocated for the memory
struct case_noalloc : ctx_test {
    const char * name() const override { return "noalloc"; }

    const char * description() const override {
        return "with no_alloc the memory use is simulated: non-zero breakdown, null buffer bases";
    }

    case_result run(model_run & mr) const override {
        const std::string & path = mr.params.model.path;
        CTX_REQUIRE(!path.empty(), "the model path is not known");

        llama_model_params mparams = llama_model_default_params();
        mparams.no_alloc  = true;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;

        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        CTX_REQUIRE(model, "failed to load the model with no_alloc");

        auto ctx = init_ctx(model.get(), common_context_params_to_llama(mr.params), 0);
        CTX_REQUIRE(ctx, "failed to create the context with no_alloc");

        size_t n_ctx_mem = 0;
        for (const auto & [_, data] : llama_get_memory_breakdown(ctx.get())) {
            n_ctx_mem += data.context;
        }

        // models without a memory module (BERT, diffusion) have a null memory
        if (llama_get_memory(ctx.get()) != nullptr) {
            CTX_REQUIRE(n_ctx_mem > 0, "the simulated memory breakdown is zero");
        } else {
            CTX_REQUIRE(n_ctx_mem == 0, "a model without memory reported context memory");
        }

        for (ggml_backend_buffer_t buf : llama_memory_get_buffers(llama_get_memory(ctx.get()))) {
            CTX_REQUIRE(ggml_backend_buffer_get_base(buf) == nullptr, "a memory buffer was really allocated");
        }

        return case_result::pass();
    }
};

struct case_comp_padding : ctx_test {
    const char * name() const override { return "comp_padding"; }

    const char * description() const override {
        return "fixed-sized DeepSeek batches reuse the compressed-cache graph";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        return arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4 or V4.1";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        for (const uint32_t n_seq : { 1u, 2u }) {
            ctx_opts opts;
            opts.n_ctx      = 256*n_seq;
            opts.n_batch    = 64;
            // Reserve the DSV4.1 small-batch attention graph when n_seq == 1.
            opts.n_ubatch   = 32;
            opts.n_seq_max  = n_seq;
            opts.kv_unified = n_seq == 1;

            for (const uint32_t n_tokens : { 3u, 5u, 6u, 7u }) {
                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx, "failed to create the context");
                std::vector<llama_pos> pos(n_seq);
                for (uint32_t s = 0; s < n_seq; ++s) {
                    pos[s] = 32 + s;
                    CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, pos[s]), "prefill failed");
                }

                // Stay inside the same attention-cache size while crossing compressor boundaries.
                for (int step = 0; step < 3; ++step) {
                    common_batch batch(ctx.get());
                    // Equal lengths keep multiple sequences in one ubatch.
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        for (uint32_t i = 0; i < n_tokens; ++i, ++pos[s]) {
                            batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, true);
                        }
                    }
                    const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;
                    CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
                    if (step > 0) {
                        CTX_REQUIRE(llama_perf_context(ctx.get()).n_reused == n_reused + 1,
                                "compressed-cache graph was rebuilt for " + std::to_string(n_tokens) + " tokens and " + std::to_string(n_seq) + " sequences");
                    }
                }
            }
        }

        return case_result::pass();
    }
};

// patch 0058 + 0059: with LLAMA_PREFILL_ISOLATE=1 and LLAMA_KV_STREAM_HOLES=1, isolated single-sequence prompts
// (n_tokens > n_seq_max) skip the identity stream-hole padding maps (avoiding a full F32 copy of the DSA selection
// mask during prompt reserve and prefill), while decode batches (with holes, contiguous, or single-stream) keep one
// graph shape and match single-sequence reference logits. With LLAMA_PREFILL_SLICE_LAYERS > 0 the prompt and decode
// schedulers are separate and preserve zero unexpected reallocations (GGML_SCHED_DEBUG_REALLOC=1) on both; unsliced
// mode probes the eval graph directly via cb_eval.
struct case_isolated_prompt_stream_holes : ctx_test {
    const char * name() const override { return "isolated_prompt_stream_holes"; }

    const char * description() const override {
        return "isolated prompts skip DSA stream-hole padding while decode batches keep one shape and exact logits";
    }

    std::string skip_reason(model_run & mr) const override {
        const char * iso   = getenv("LLAMA_PREFILL_ISOLATE");
        const char * holes = getenv("LLAMA_KV_STREAM_HOLES");
        if (!iso || strcmp(iso, "1") != 0 || !holes || strcmp(holes, "1") != 0) {
            return "requires LLAMA_PREFILL_ISOLATE=1 and LLAMA_KV_STREAM_HOLES=1";
        }
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        if (llama_arch_from_string(arch_name) != LLM_ARCH_GLM5_NEXT) {
            return "requires glm5-next";
        }
        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        struct probe_state {
            bool saw_dsa     = false;
            bool saw_sel_pad = false;
        } probe;

        const char * slice_env = getenv("LLAMA_PREFILL_SLICE_LAYERS");
        const bool sliced = slice_env != nullptr && atoi(slice_env) > 0;

        auto cparams = common_context_params_to_llama(mr.params);
        cparams.n_seq_max       = 3;
        cparams.kv_unified      = false;
        cparams.n_ctx           = 3 * 256;
        cparams.n_batch         = 128;
        cparams.n_ubatch        = 128;
        if (!sliced) {
            cparams.cb_eval = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
                if (ask && t && t->name[0] != '\0') {
                    auto * st = static_cast<probe_state *>(ud);
                    if (strncmp(t->name, "kq_mask_dsa", 11) == 0) {
                        st->saw_dsa = true;
                    } else if (strcmp(t->name, "kpool_sel_pad") == 0) {
                        st->saw_sel_pad = true;
                    }
                }
                return false;
            };
            cparams.cb_eval_user_data = &probe;
        }

        llama_context_ptr ctx = init_ctx(mr.model, cparams, 0);
        CTX_REQUIRE(ctx, "failed to create multi-seq context");

        const auto run_batch = [](llama_context * cur, common_batch & batch) -> bool {
            int32_t rc = llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            while (rc == 3) {
                rc = llama_decode_resume(cur);
            }
            return rc == 0;
        };

        const auto prefill_one = [&](llama_context * cur, llama_seq_id s, llama_pos n_tok) -> bool {
            common_batch batch(cur);
            for (llama_pos p = 0; p < n_tok; ++p) {
                batch.add(gen_token(n_vocab, s, p), p, s, p + 1 == n_tok);
            }
            return run_batch(cur, batch);
        };

        // 1. Isolated single-sequence prompts on seq 0 and seq 2 (n_tokens = 32 > n_seq_max = 3)
        probe = {};
        CTX_REQUIRE(prefill_one(ctx.get(), 0, 32), "failed isolated prompt on seq 0");
        if (!sliced) {
            CTX_REQUIRE(probe.saw_dsa, "glm5-next prompt did not evaluate kq_mask_dsa");
            CTX_REQUIRE(!probe.saw_sel_pad, "isolated prompt on seq 0 unexpectedly built kpool_sel_pad");
        }

        probe = {};
        CTX_REQUIRE(prefill_one(ctx.get(), 2, 32), "failed isolated prompt on seq 2");
        if (!sliced) {
            CTX_REQUIRE(!probe.saw_sel_pad, "isolated prompt on seq 2 unexpectedly built kpool_sel_pad");
        }

        // Reference single-sequence contexts for seq 0 and seq 2
        auto ref_logits_after = [&](llama_seq_id s, llama_pos n_prefill, llama_pos step_pos) -> std::vector<float> {
            ctx_opts ropts;
            ropts.n_seq_max  = 1;
            ropts.kv_unified = 0;
            ropts.n_ctx      = 256;
            ropts.n_batch    = 128;
            ropts.n_ubatch   = 128;
            llama_context_ptr rctx = mr.ctx(ropts);
            if (!rctx) {
                return {};
            }
            {
                common_batch pb(rctx.get());
                for (llama_pos p = 0; p < n_prefill; ++p) {
                    pb.add(gen_token(n_vocab, s, p), p, 0, p + 1 == n_prefill);
                }
                if (!run_batch(rctx.get(), pb)) {
                    return {};
                }
            }
            common_batch rb(rctx.get());
            rb.add(gen_token(n_vocab, s, step_pos), step_pos, 0, true);
            if (!run_batch(rctx.get(), rb)) {
                return {};
            }
            std::vector<float> out;
            if (!get_current_logits(rctx.get(), out)) {
                return {};
            }
            return out;
        };

        // 2. Decode with a stream hole (seq 0 + seq 2, seq 1 idle): must build kpool_sel_pad and match reference
        {
            probe = {};
            common_batch batch(ctx.get());
            batch.add(gen_token(n_vocab, 0, 32), 32, 0, true);
            batch.add(gen_token(n_vocab, 2, 32), 32, 2, true);
            CTX_REQUIRE(run_batch(ctx.get(), batch), "failed hole decode (seq 0 + seq 2)");
            if (!sliced) {
                CTX_REQUIRE(probe.saw_sel_pad, "hole decode did not build kpool_sel_pad");
            }

            const auto ref0 = ref_logits_after(0, 32, 32);
            const auto ref2 = ref_logits_after(2, 32, 32);
            CTX_REQUIRE(!ref0.empty() && !ref2.empty(), "failed reference decode");
            const float * got0 = llama_get_logits_ith(ctx.get(), 0);
            const float * got2 = llama_get_logits_ith(ctx.get(), 1);
            CTX_REQUIRE(got0 && got2, "missing hole decode logits");
            CTX_REQUIRE(compare_logits(ref0.data(), got0, n_vocab).nmse() <= NMSE_THRESHOLD, "seq 0 hole decode logits mismatch");
            CTX_REQUIRE(compare_logits(ref2.data(), got2, n_vocab).nmse() <= NMSE_THRESHOLD, "seq 2 hole decode logits mismatch");
        }

        // 3. Isolated single-sequence prompt on seq 1
        probe = {};
        CTX_REQUIRE(prefill_one(ctx.get(), 1, 32), "failed isolated prompt on seq 1");
        if (!sliced) {
            CTX_REQUIRE(!probe.saw_sel_pad, "isolated prompt on seq 1 unexpectedly built kpool_sel_pad");
        }

        // 4. Contiguous multi-seq decode (seq 0 + seq 1 + seq 2) keeps kpool_sel_pad (one decode shape)
        {
            probe = {};
            common_batch batch(ctx.get());
            batch.add(gen_token(n_vocab, 0, 33), 33, 0, true);
            batch.add(gen_token(n_vocab, 1, 32), 32, 1, true);
            batch.add(gen_token(n_vocab, 2, 33), 33, 2, true);
            CTX_REQUIRE(run_batch(ctx.get(), batch), "failed contiguous decode");
            if (!sliced) {
                CTX_REQUIRE(probe.saw_sel_pad, "contiguous decode did not keep kpool_sel_pad");
            }
        }

        // 5. Single-sequence decode (seq 0, 1 token) also keeps kpool_sel_pad (one decode shape)
        {
            probe = {};
            common_batch batch(ctx.get());
            batch.add(gen_token(n_vocab, 0, 34), 34, 0, true);
            CTX_REQUIRE(run_batch(ctx.get(), batch), "failed single-seq decode");
            if (!sliced) {
                CTX_REQUIRE(probe.saw_sel_pad, "single-seq decode did not keep kpool_sel_pad");
            }
        }

        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_kv_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_baseline>());
    cases.push_back(std::make_unique<case_seq_rm_isolated>());
    cases.push_back(std::make_unique<case_state_load>());
    cases.push_back(std::make_unique<case_seq_cp>(false));
    cases.push_back(std::make_unique<case_seq_cp>(true));
    cases.push_back(std::make_unique<case_seq_cp_scatter>(false));
    cases.push_back(std::make_unique<case_seq_cp_scatter>(true));
    cases.push_back(std::make_unique<case_state_roundtrip>());
    cases.push_back(std::make_unique<case_state_partial_size>());
    cases.push_back(std::make_unique<case_state_restore_failure>());
    cases.push_back(std::make_unique<case_state_stream>());
    cases.push_back(std::make_unique<case_state_stream_failure_nan>());
    cases.push_back(std::make_unique<case_state_rotation>());
    cases.push_back(std::make_unique<case_state_restore_fragmented>());
    cases.push_back(std::make_unique<case_ctx_seqs>());
    cases.push_back(std::make_unique<case_isolated_prompt_stream_holes>());
    cases.push_back(std::make_unique<case_noalloc>());
    cases.push_back(std::make_unique<case_comp_padding>());

    return cases;
}
