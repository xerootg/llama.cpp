#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include "hash/xxhash/xxhash.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <io.h>
#else
#include <sys/file.h>
#include <unistd.h>
#endif

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

bool server_prompt_cache::has_prompt(const server_prompt & prompt) const {
    for (const auto & state : states) {
        const int cur_lcp_len = state.prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(state.prompt.lora, prompt.lora)) {
            return true;
        }
    }

    return false;
}

void server_prompt_cache::erase_prefixes(const server_prompt & prompt) {
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }
}

static size_t checkpoints_size(const server_prompt & prompt) {
    size_t res = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        res += ckpt->size();
    }
    return res;
}

bool server_prompt_cache::save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    const size_t size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

    SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
            (int) prompt.tokens.size(), (size_tgt + size_dft) / (1024.0 * 1024.0), size_dft / (1024.0 * 1024.0));

    // a large state that the RAM tier would not keep goes from the slot to the file, without a copy in RAM
    if (disk && is_over_ram(size_tgt + size_dft + checkpoints_size(prompt)) && size_tgt + size_dft >= disk->stream_min) {
        if (!prompt.lora.empty()) {
            SRV_TRC("%s", " - prompt cache entry has lora, not written to disk\n");
            return false;
        }

        if (has_prompt(prompt) || disk->contains(prompt.tokens)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return false;
        }

        erase_prefixes(prompt);

        return disk->write_stream(prompt, ctx_tgt, ctx_dft, id_slot);
    }

    auto * cur = alloc(prompt, size_tgt, size_dft);
    if (cur == nullptr) {
        return false;
    }

    const size_t n_tgt =           llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), size_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), size_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    if (n_tgt != size_tgt || n_dft != size_dft) {
        SRV_ERR("%s", "failed to save complete prompt state\n");
        states.pop_back();
        return false;
    }

    on_saved();

    return true;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    if (has_prompt(prompt)) {
        SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
        return nullptr;
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size(prompt);

    // on_saved() moves it to the disk tier
    const bool to_disk = disk && is_over_ram(state_size_new);

    if (to_disk) {
        if (disk->contains(prompt.tokens)) {
            SRV_TRC("%s", " - prompt is already on disk, skipping\n");
            return nullptr;
        }

        // keep one large buffer at a time
        if (ram_off) {
            disk->drain();
        }
    }

    // skip over-limit entries to avoid disturbing the cache
    if (!to_disk && limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    erase_prefixes(prompt);

    if (limit_size > 0 && !to_disk) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            evict_front();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx, int & lcp, uint64_t & disk_seq) const {
    disk_seq = 0;

    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        // a state with more cells than the slot has cannot be restored into it
        if ((int32_t) it->prompt.tokens.size() > n_ctx) {
            SRV_TRC("   - prompt with length %7zu, skipping, larger than the slot (%d)\n", it->prompt.tokens.size(), n_ctx);
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    // the disk tier holds only entries without lora
    if (disk && !lora_should_clear_cache({}, lora_new)) {
        int lcp_disk = 0;
        const uint64_t seq = disk->find_better(tokens_new, n_ctx, f_keep_best, f_sim_best, lcp_disk);
        if (seq != 0) {
            disk_seq = seq;
            lcp      = lcp_disk;
            it_best  = states.cend();
        }
    }

    if (it_best != states.cend() || disk_seq != 0) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f%s\n", f_keep_best, f_sim_best, disk_seq != 0 ? " (disk)" : "");
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx) const {
    int lcp = 0;
    uint64_t disk_seq = 0;

    return find_better(prompt, tokens_new, lora_new, n_ctx, lcp, disk_seq) != states.cend() || disk_seq != 0;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;
    uint64_t disk_seq = 0;

    auto it_found = find_better(prompt, tokens_new, lora_new, n_ctx, lcp_best, disk_seq);

    // a bad disk entry is deleted by take(), then look again
    while (disk_seq != 0) {
        server_prompt prompt_disk;
        bool applied = false;
        if (disk->take(disk_seq, prompt_disk, ctx_tgt, ctx_dft, id_slot, applied)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
            if (lcp_best == (int) prompt_disk.tokens.size()) {
                SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
            }

            prompt = std::move(prompt_disk);

            return true;
        }

        // the slot state no longer matches its prompt
        if (applied) {
            return false;
        }

        it_found = find_better(prompt, tokens_new, lora_new, n_ctx, lcp_best, disk_seq);
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    while (ram_off && !states.empty()) {
        evict_front();
    }

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            evict_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            evict_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

void server_prompt_cache::evict_front() {
    if (disk) {
        if (states.front().prompt.lora.empty()) {
            disk->spill(std::move(states.front()));
        } else {
            SRV_TRC("%s", " - prompt cache entry has lora, not spilled to disk\n");
        }
    }

    states.pop_front();
}

void server_prompt_cache::on_saved() {
    if (!disk || states.empty() || !is_over_ram(states.back().size())) {
        return;
    }

    if (states.back().prompt.lora.empty()) {
        disk->spill(std::move(states.back()));
    } else {
        SRV_TRC("%s", " - prompt cache entry has lora, not spilled to disk\n");
    }

    states.pop_back();
}

void server_prompt_cache::flush_to_disk() {
    if (!disk) {
        return;
    }

    disk->drain();

    // newest first, in case the process is killed before the end; the sequence numbers keep the age order
    uint64_t seq = disk->reserve_seq(states.size()) + states.size();
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        --seq;
        if (it->prompt.lora.empty()) {
            disk->write_safe(*it, seq);
        } else {
            SRV_TRC("%s", " - prompt cache entry has lora, not written to disk\n");
        }
    }
}

//
// server_prompt_cache_disk
//

namespace {

constexpr uint32_t PCD_MAGIC     = 0x4443504c; // "LPCD"
constexpr uint32_t PCD_MAGIC_END = 0x444e4550; // "PEND"
constexpr uint32_t PCD_VERSION   = 5;

// the file is written and read in blocks of PCD_ALIGN, the end is padded with zeros
constexpr size_t PCD_ALIGN     = 4096;
constexpr size_t PCD_BUF_LARGE = 32u << 20;
constexpr size_t PCD_BUF_SMALL = 1u << 20;

uint64_t pcd_pad(uint64_t n) {
    return (n + PCD_ALIGN - 1) / PCD_ALIGN * PCD_ALIGN;
}

struct pcd_ckpt_meta {
    int64_t   n_tokens;
    llama_pos pos_min;
    llama_pos pos_max;
    uint64_t  size_tgt;
    uint64_t  size_dft;
    uint64_t  size_spec;
};

// what is in front of the state blobs
// each blob is followed by its XXH3-64, so that a blob can be written while it is read from the context
struct pcd_header {
    std::string                key;
    std::vector<llama_token>   tokens; // server_tokens::serialize()
    uint64_t                   size_main = 0;
    uint64_t                   size_drft = 0;
    std::vector<pcd_ckpt_meta> ckpts;

    // the file size that the header asks for, with the padding
    uint64_t file_size(uint64_t offs_blobs) const {
        uint64_t res = offs_blobs + size_main + size_drft + 2*sizeof(uint64_t) + sizeof(uint32_t);
        for (const auto & c : ckpts) {
            res += c.size_tgt + c.size_dft + c.size_spec + 3*sizeof(uint64_t);
        }
        return pcd_pad(res);
    }
};

// sequential file I/O through an aligned buffer: O_DIRECT if the file system allows it, else buffered I/O
// that drops its pages from the page cache when done
struct pcd_file {
    int       fd      = -1;
    bool      direct  = false;
    bool      writing = false;
    int       err     = 0;     // errno of the first error
    uint8_t * buf     = nullptr;
    size_t    buf_cap = 0;
    size_t    buf_pos = 0;     // read: next byte in buf
    size_t    buf_len = 0;     // read: valid bytes in buf; write: bytes in buf
    uint64_t  offs    = 0;     // logical offset

    XXH3_state_t * hst = nullptr; // hash of the bytes between hash_begin() and hash_end()

    pcd_file(const std::string & path, bool write, size_t buf_size) : writing(write) {
#ifdef _WIN32
        buf = (uint8_t *) _aligned_malloc(buf_size, PCD_ALIGN);
#else
        void * p = nullptr;
        buf = posix_memalign(&p, PCD_ALIGN, buf_size) == 0 ? (uint8_t *) p : nullptr;
#endif
        if (!buf) {
            err = ENOMEM;
            return;
        }
        buf_cap = buf_size;

#ifdef _WIN32
        const int flags = write ? (_O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY) : (_O_RDONLY | _O_BINARY);
        fd = _open(path.c_str(), flags, _S_IREAD | _S_IWRITE);
#else
        const int flags = write ? (O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC) : (O_RDONLY | O_CLOEXEC);
#ifdef O_DIRECT
        fd = ::open(path.c_str(), flags | O_DIRECT, 0644);
        direct = fd >= 0;
#endif
        if (fd < 0) {
            fd = ::open(path.c_str(), flags, 0644);
        }
#endif
        if (fd < 0) {
            err = errno;
        }
    }

    ~pcd_file() {
        if (fd >= 0) {
            if (!direct) {
                drop_cache();
            }
#ifdef _WIN32
            _close(fd);
#else
            ::close(fd);
#endif
        }
#ifdef _WIN32
        _aligned_free(buf);
#else
        free(buf);
#endif
        if (hst) {
            XXH3_freeState(hst);
        }
    }

    void hash_begin() {
        if (!hst) {
            hst = XXH3_createState();
            GGML_ASSERT(hst);
        }
        XXH3_64bits_reset(hst);
    }

    uint64_t hash_end() {
        const uint64_t res = XXH3_64bits_digest(hst);
        XXH3_freeState(hst);
        hst = nullptr;
        return res;
    }

    bool ok() const {
        return fd >= 0 && err == 0;
    }

    void drop_cache() {
#if defined(POSIX_FADV_DONTNEED)
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }

    // some file systems accept O_DIRECT at open but not at I/O time, then retry without it
    bool clear_direct() {
#if !defined(_WIN32) && defined(O_DIRECT)
        if (direct && errno == EINVAL) {
            const int fl = fcntl(fd, F_GETFL);
            if (fl != -1 && fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) {
                direct = false;
                return true;
            }
        }
#endif
        return false;
    }

    bool flush_buf() {
        size_t done = 0;
        while (done < buf_len) {
#ifdef _WIN32
            const int n = _write(fd, buf + done, (unsigned) (buf_len - done));
#else
            const ssize_t n = ::write(fd, buf + done, buf_len - done);
#endif
            if (n < 0) {
                if (errno == EINTR || clear_direct()) {
                    continue;
                }
                err = errno;
                return false;
            }
            if (n == 0) {
                err = EIO;
                return false;
            }
            done += n;
        }
        buf_len = 0;
        return true;
    }

    bool fill_buf() {
        buf_pos = 0;
        buf_len = 0;
        while (true) {
#ifdef _WIN32
            const int n = _read(fd, buf, (unsigned) buf_cap);
#else
            const ssize_t n = ::read(fd, buf, buf_cap);
#endif
            if (n < 0) {
                if (errno == EINTR || clear_direct()) {
                    continue;
                }
                err = errno;
                return false;
            }
            buf_len = n;
            return n > 0;
        }
    }

    bool write(const void * p, size_t n) {
        const uint8_t * src = (const uint8_t *) p;
        if (hst) {
            XXH3_64bits_update(hst, p, n);
        }
        while (n > 0 && err == 0) {
            const size_t k = std::min(n, buf_cap - buf_len);
            memcpy(buf + buf_len, src, k);
            buf_len += k;
            src     += k;
            n       -= k;
            offs    += k;
            if (buf_len == buf_cap && !flush_buf()) {
                return false;
            }
        }
        return err == 0;
    }

    template <typename T>
    bool write_val(const T & v) {
        return write(&v, sizeof(v));
    }

    // pad to PCD_ALIGN, write the rest and sync to the device
    bool finish() {
        const size_t len_pad = pcd_pad(buf_len);
        memset(buf + buf_len, 0, len_pad - buf_len);
        buf_len = len_pad;
        if (err != 0 || !flush_buf()) {
            return false;
        }
#ifndef _WIN32
        // the rename must not be visible before the data
        if (fsync(fd) != 0) {
            err = errno;
            return false;
        }
#endif
        return true;
    }

    bool read(void * p, size_t n) {
        uint8_t * dst = (uint8_t *) p;
        while (n > 0) {
            if (buf_pos == buf_len && !fill_buf()) {
                return false;
            }
            const size_t k = std::min(n, buf_len - buf_pos);
            memcpy(dst, buf + buf_pos, k);
            if (hst) {
                XXH3_64bits_update(hst, dst, k);
            }
            buf_pos += k;
            dst     += k;
            n       -= k;
            offs    += k;
        }
        return true;
    }

    template <typename T>
    bool read_val(T & v) {
        return read(&v, sizeof(v));
    }

    uint64_t tell() const {
        return offs;
    }
};

// limits for the header fields, to reject a bad file before a large allocation
constexpr uint32_t PCD_MAX_KEY   = 1u << 16;
constexpr uint64_t PCD_MAX_TOKS  = 1ull << 30;
constexpr uint32_t PCD_MAX_CKPTS = 1u << 16;

// returns false if the file is not a valid entry with this key; offs_blobs: offset of the first state blob
bool pcd_read_header(pcd_file & file, const std::string & key, pcd_header & hdr, uint64_t & offs_blobs) {
    file.hash_begin();

    uint32_t magic = 0;
    uint32_t version = 0;
    if (!file.read_val(magic) || magic != PCD_MAGIC || !file.read_val(version) || version != PCD_VERSION) {
        return false;
    }

    uint32_t key_len = 0;
    if (!file.read_val(key_len) || key_len > PCD_MAX_KEY) {
        return false;
    }
    hdr.key.resize(key_len);
    if (!file.read(hdr.key.data(), key_len) || hdr.key != key) {
        return false;
    }

    uint64_t n_tok = 0;
    uint32_t n_ckpt = 0;
    if (!file.read_val(n_tok) || n_tok > PCD_MAX_TOKS || !file.read_val(hdr.size_main) || !file.read_val(hdr.size_drft) || !file.read_val(n_ckpt) || n_ckpt > PCD_MAX_CKPTS) {
        return false;
    }

    hdr.ckpts.resize(n_ckpt);
    for (auto & c : hdr.ckpts) {
        if (!file.read_val(c.n_tokens) || !file.read_val(c.pos_min) || !file.read_val(c.pos_max) || !file.read_val(c.size_tgt) || !file.read_val(c.size_dft) || !file.read_val(c.size_spec)) {
            return false;
        }
    }

    hdr.tokens.resize(n_tok);
    if (!file.read(hdr.tokens.data(), n_tok * sizeof(llama_token))) {
        return false;
    }

    const uint64_t hash = file.hash_end();
    uint64_t hash_file = 0;
    if (!file.read_val(hash_file) || hash_file != hash) {
        return false;
    }

    offs_blobs = file.tell();

    return true;
}

// a blob: file.hash_begin(), the bytes, then pcd_blob_end()
bool pcd_blob_end_write(pcd_file & file) {
    const uint64_t hash = file.hash_end();
    return file.write_val(hash);
}

bool pcd_blob_end_read(pcd_file & file) {
    const uint64_t hash = file.hash_end();
    uint64_t hash_file = 0;
    return file.read_val(hash_file) && hash_file == hash;
}

bool pcd_write_blob(pcd_file & file, const void * src, size_t size) {
    file.hash_begin();
    return file.write(src, size) && pcd_blob_end_write(file);
}

bool pcd_read_blob(pcd_file & file, void * dst, size_t size) {
    file.hash_begin();
    return file.read(dst, size) && pcd_blob_end_read(file);
}

// a sequence state that goes between a context and the file through the callbacks of the streamed state API
struct pcd_stream {
    pcd_file & file;
    uint64_t   left; // bytes of the blob not yet written or read
    bool       hash_ok = false;
};

bool pcd_stream_write(void * user_data, const void * src, size_t size) {
    auto & st = *(pcd_stream *) user_data;
    if (size > st.left) {
        return false;
    }
    st.left -= size;
    return st.file.write(src, size);
}

bool pcd_stream_read(void * user_data, void * dst, size_t size) {
    auto & st = *(pcd_stream *) user_data;
    if (size > st.left || !st.file.read(dst, size)) {
        return false;
    }
    st.left -= size;
    // check the hash before the last bytes are taken: on a mismatch the restore fails and the context drops the sequence
    if (st.left == 0) {
        st.hash_ok = pcd_blob_end_read(st.file);
        return st.hash_ok;
    }
    return true;
}

bool pcd_write_state(pcd_file & file, llama_context * ctx, int32_t id_slot, uint64_t size) {
    pcd_stream st { file, size };
    file.hash_begin();
    const size_t n = llama_state_seq_get_data_stream(ctx, pcd_stream_write, &st, 0, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    return n == size && st.left == 0 && pcd_blob_end_write(file);
}

bool pcd_read_state(pcd_file & file, llama_context * ctx, int32_t id_slot, uint64_t size) {
    if (size == 0) {
        return pcd_read_blob(file, nullptr, 0);
    }
    pcd_stream st { file, size };
    file.hash_begin();
    const size_t n = llama_state_seq_set_data_stream(ctx, pcd_stream_read, &st, 0, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    return n == size && st.hash_ok;
}

std::string pcd_name(uint64_t seq) {
    char buf[64];
    snprintf(buf, sizeof(buf), "pc-%016" PRIx64 ".bin", seq);
    return buf;
}

// 0 if the name is not an entry name
uint64_t pcd_parse_name(const std::string & name, const char * ext) {
    const size_t len_ext = strlen(ext);
    if (name.size() != 3 + 16 + len_ext || name.compare(0, 3, "pc-") != 0 || name.compare(19, len_ext, ext) != 0) {
        return 0;
    }
    uint64_t res = 0;
    for (size_t i = 3; i < 19; ++i) {
        const char c = name[i];
        const int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
        if (d < 0) {
            return 0;
        }
        res = (res << 4) | (uint64_t) d;
    }
    return res;
}

void pcd_remove_file(const std::string & path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (ec) {
        SRV_WRN("prompt cache disk: failed to delete %s: %s\n", path.c_str(), ec.message().c_str());
    }
}

} // namespace

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, size_t limit_size, double min_free_pct, size_t queue_max, size_t stream_min, const std::string & key, bool has_mtmd)
    : dir(dir), limit_size(limit_size), min_free_pct(min_free_pct), queue_max(queue_max), stream_min(stream_min), key(key), has_mtmd(has_mtmd) {
    writer = std::thread([this]() { writer_loop(); });
}

server_prompt_cache_disk::~server_prompt_cache_disk() {
    {
        std::lock_guard<std::mutex> lock(mtx_queue);
        stop = true;
    }
    cv_queue.notify_all();
    if (writer.joinable()) {
        writer.join();
    }
#ifndef _WIN32
    if (lock_fd >= 0) {
        ::close(lock_fd);
    }
#endif
}

bool server_prompt_cache_disk::lock_dir() {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        SRV_WRN("prompt cache disk: cannot create %s: %s\n", dir.c_str(), ec.message().c_str());
        return false;
    }
#ifndef _WIN32
    const std::string path = (std::filesystem::path(dir) / ".lock").string();
    lock_fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock_fd < 0) {
        SRV_WRN("prompt cache disk: cannot open %s: %s\n", path.c_str(), strerror(errno));
        return false;
    }
    if (flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        SRV_WRN("prompt cache disk: %s is in use by another process\n", dir.c_str());
        ::close(lock_fd);
        lock_fd = -1;
        return false;
    }
#endif
    return true;
}

size_t server_prompt_cache_disk::index() {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        SRV_ERR("prompt cache disk: cannot create %s: %s\n", dir.c_str(), ec.message().c_str());
        return 0;
    }

    std::vector<entry> found;
    size_t n_bad = 0;

    std::filesystem::directory_iterator it_dir(dir, ec);
    if (ec) {
        SRV_ERR("prompt cache disk: cannot read %s: %s\n", dir.c_str(), ec.message().c_str());
        return 0;
    }

    for (; it_dir != std::filesystem::directory_iterator(); it_dir.increment(ec)) {
        if (ec) {
            SRV_WRN("prompt cache disk: cannot read %s: %s\n", dir.c_str(), ec.message().c_str());
            break;
        }

        const auto & de = *it_dir;

        std::error_code ec_de;
        if (!de.is_regular_file(ec_de) || ec_de) {
            continue;
        }

        const std::string name = de.path().filename().string();
        const std::string path = de.path().string();

        // a write that did not finish
        if (pcd_parse_name(name, ".tmp") != 0) {
            pcd_remove_file(path);
            continue;
        }

        const uint64_t seq = pcd_parse_name(name, ".bin");
        if (seq == 0) {
            continue;
        }

        const uint64_t size = de.file_size(ec_de);
        if (ec_de) {
            continue;
        }

        pcd_header hdr;
        uint64_t offs_blobs = 0;
        bool ok = false;
        {
            pcd_file file(path, false, PCD_BUF_SMALL);
            ok = file.ok() && pcd_read_header(file, key, hdr, offs_blobs) && hdr.file_size(offs_blobs) == size;
        }

        server_tokens tokens;
        if (ok) {
            try {
                tokens = server_tokens::deserialize(hdr.tokens, has_mtmd);
            } catch (const std::exception & e) {
                SRV_TRC("prompt cache disk: %s: %s\n", name.c_str(), e.what());
                ok = false;
            }
        }

        if (!ok || tokens.empty()) {
            SRV_WRN("prompt cache disk: deleting %s (other model, bad format or truncated)\n", name.c_str());
            pcd_remove_file(path);
            n_bad++;
            continue;
        }

        found.push_back({ std::move(tokens), path, (size_t) size, seq });
    }

    std::sort(found.begin(), found.end(), [](const entry & a, const entry & b) { return a.seq < b.seq; });

    std::lock_guard<std::mutex> lock(mtx);
    for (auto & e : found) {
        seq_next = std::max(seq_next, e.seq + 1);
        entries.push_back(std::move(e));
    }

    size_t total = 0;
    for (const auto & e : entries) {
        total += e.size;
    }
    while (limit_size > 0 && total > limit_size && !entries.empty()) {
        total -= entries.front().size;
        remove_locked(entries.begin());
    }

    if (n_bad > 0) {
        SRV_WRN("prompt cache disk: deleted %zu bad files\n", n_bad);
    }

    return entries.size();
}

void server_prompt_cache_disk::remove_locked(std::list<entry>::iterator it) {
    SRV_TRC("prompt cache disk: deleting %s (%zu tokens)\n", it->path.c_str(), it->tokens.size());
    pcd_remove_file(it->path);
    entries.erase(it);
}

void server_prompt_cache_disk::spill(server_prompt_cache_state && state) {
    if (queue_max == 0) {
        drain();
        const server_prompt_cache_state tmp = std::move(state);
        write_safe(tmp, 0);
        return;
    }

    {
        std::unique_lock<std::mutex> lock(mtx_queue);
        cv_queue.wait(lock, [this]() { return queue.size() < queue_max; });
        queue.push_back(std::move(state));
    }
    cv_queue.notify_all();
}

void server_prompt_cache_disk::drain() {
    std::unique_lock<std::mutex> lock(mtx_queue);
    cv_queue.wait(lock, [this]() { return queue.empty() && !writing; });
}

bool server_prompt_cache_disk::write_stream(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    drain();

    state_src src;
    src.ctx_tgt = ctx_tgt;
    src.ctx_dft = ctx_dft;
    src.id_slot = id_slot;

    return write(prompt, src, 0);
}

bool server_prompt_cache_disk::write_safe(const server_prompt_cache_state & state, uint64_t seq) {
    state_src src;
    src.data = &state.data;

    return write(state.prompt, src, seq);
}

bool server_prompt_cache_disk::write(const server_prompt & prompt, const state_src & src, uint64_t seq) {
    try {
        return write_file(prompt, src, seq);
    } catch (const std::exception & e) {
        SRV_WRN("prompt cache disk: write failed: %s, entry dropped\n", e.what());
    } catch (...) {
        SRV_WRN("%s", "prompt cache disk: write failed, entry dropped\n");
    }
    return false;
}

uint64_t server_prompt_cache_disk::reserve_seq(size_t n) {
    std::lock_guard<std::mutex> lock(mtx);
    const uint64_t res = seq_next;
    seq_next += n;
    return res;
}

bool server_prompt_cache_disk::contains(const server_tokens & tokens) const {
    std::lock_guard<std::mutex> lock(mtx);
    for (const auto & e : entries) {
        if ((size_t) e.tokens.get_common_prefix(tokens) == tokens.size()) {
            return true;
        }
    }
    return false;
}

void server_prompt_cache_disk::writer_loop() {
    while (true) {
        server_prompt_cache_state state;
        {
            std::unique_lock<std::mutex> lock(mtx_queue);
            cv_queue.wait(lock, [this]() { return stop || !queue.empty(); });
            if (queue.empty()) {
                return;
            }
            state = std::move(queue.front());
            queue.pop_front();
            writing = true;
        }
        cv_queue.notify_all();

        write_safe(state, 0);

        // free the memory before the next entry is taken
        state = server_prompt_cache_state();

        {
            std::lock_guard<std::mutex> lock(mtx_queue);
            writing = false;
        }
        cv_queue.notify_all();
    }
}

bool server_prompt_cache_disk::make_room(uint64_t size_new) {
    std::lock_guard<std::mutex> lock(mtx);

    if (limit_size > 0) {
        if (size_new > limit_size) {
            SRV_WRN("prompt cache disk: entry of %.3f MiB is larger than the cap, not written\n", size_new / (1024.0 * 1024.0));
            return false;
        }

        size_t total = 0;
        for (const auto & e : entries) {
            total += e.size;
        }
        while (!entries.empty() && total + size_new > limit_size) {
            SRV_INF("prompt cache disk: cap reached, deleting oldest entry (%zu tokens, %.3f MiB)\n", entries.front().tokens.size(), entries.front().size / (1024.0 * 1024.0));
            total -= entries.front().size;
            remove_locked(entries.begin());
        }
    }

    std::error_code ec;
    auto sp = std::filesystem::space(dir, ec);
    if (ec) {
        SRV_WRN("prompt cache disk: cannot get free space of %s: %s\n", dir.c_str(), ec.message().c_str());
        return true;
    }

    const double floor = sp.capacity * (min_free_pct / 100.0);
    if ((double) sp.available >= (double) size_new + floor) {
        return true;
    }

    // free what the index sizes say is needed, once: some file systems show freed space late
    const double need = (double) size_new + floor - (double) sp.available;
    double freed = 0.0;
    while (!entries.empty() && freed < need) {
        SRV_INF("prompt cache disk: free space low, deleting oldest entry (%zu tokens, %.3f MiB)\n", entries.front().tokens.size(), entries.front().size / (1024.0 * 1024.0));
        freed += entries.front().size;
        remove_locked(entries.begin());
    }

    sp = std::filesystem::space(dir, ec);
    if (ec || (double) sp.available < (double) size_new + floor) {
        SRV_WRN("prompt cache disk: not enough free space for %.3f MiB (free %.3f MiB, min free %.0f%%), entry dropped\n",
                size_new / (1024.0 * 1024.0), (ec ? 0 : sp.available) / (1024.0 * 1024.0), min_free_pct);
        return false;
    }

    return true;
}

bool server_prompt_cache_disk::write_file(const server_prompt & prompt, const state_src & src, uint64_t seq_req) {
    const int64_t t_start = ggml_time_us();

    const auto & tokens = prompt.tokens;

    {
        std::lock_guard<std::mutex> lock(mtx);
        for (const auto & e : entries) {
            if ((size_t) e.tokens.get_common_prefix(tokens) == tokens.size()) {
                SRV_TRC("prompt cache disk: prompt with %zu tokens is already on disk, skipping\n", tokens.size());
                return false;
            }
        }
    }

    std::vector<char> packed;
    try {
        packed = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("prompt cache disk: cannot store prompt: %s\n", e.what());
        return false;
    }
    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);

    const auto size_ctx = [&](llama_context * ctx) -> uint64_t {
        return ctx ? llama_state_seq_get_size_ext(ctx, src.id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    };

    const uint32_t key_len   = key.size();
    const uint64_t n_tok     = packed.size() / sizeof(llama_token);
    const uint32_t n_ckpt    = prompt.checkpoints.size();
    const uint64_t size_main = src.data ? src.data->main.size() : size_ctx(src.ctx_tgt);
    const uint64_t size_drft = src.data ? src.data->drft.size() : size_ctx(src.ctx_dft);

    pcd_header hdr;
    hdr.size_main = size_main;
    hdr.size_drft = size_drft;
    for (const auto & c : prompt.checkpoints) {
        hdr.ckpts.push_back({ c->n_tokens, c->pos_min, c->pos_max, c->data_tgt.size(), c->data_dft.size(), c->data_spec.size() });
    }
    const uint64_t offs_blobs = 3*sizeof(uint32_t) + key_len + 3*sizeof(uint64_t) + sizeof(uint32_t) + n_ckpt*(sizeof(int64_t) + 2*sizeof(llama_pos) + 3*sizeof(uint64_t)) + packed.size() + sizeof(uint64_t);
    const uint64_t size_file  = hdr.file_size(offs_blobs);

    if (!make_room(size_file)) {
        return false;
    }

    uint64_t seq = seq_req;
    if (seq == 0) {
        std::lock_guard<std::mutex> lock(mtx);
        seq = seq_next++;
    }

    const std::string path     = (std::filesystem::path(dir) / pcd_name(seq)).string();
    const std::string path_tmp = path.substr(0, path.size() - 4) + ".tmp";

    bool ok     = false;
    bool direct = false;
    int  err    = 0;
    try {
        pcd_file file(path_tmp, true, PCD_BUF_LARGE);
        file.hash_begin();

        ok = file.ok() &&
             file.write_val(PCD_MAGIC) && file.write_val(PCD_VERSION) &&
             file.write_val(key_len) && file.write(key.data(), key_len) &&
             file.write_val(n_tok) && file.write_val(size_main) && file.write_val(size_drft) && file.write_val(n_ckpt);

        for (const auto & c : hdr.ckpts) {
            ok = ok && file.write_val(c.n_tokens) && file.write_val(c.pos_min) && file.write_val(c.pos_max) &&
                 file.write_val(c.size_tgt) && file.write_val(c.size_dft) && file.write_val(c.size_spec);
        }

        ok = ok && file.write(packed.data(), packed.size());

        const uint64_t hash = file.hash_end();
        ok = ok && file.write_val(hash);

        GGML_ASSERT(!ok || file.tell() == offs_blobs);

        if (src.data) {
            ok = ok && pcd_write_blob(file, src.data->main.data(), size_main) && pcd_write_blob(file, src.data->drft.data(), size_drft);
        } else {
            ok = ok && pcd_write_state(file, src.ctx_tgt, src.id_slot, size_main) &&
                 (src.ctx_dft ? pcd_write_state(file, src.ctx_dft, src.id_slot, size_drft) : pcd_write_blob(file, nullptr, 0));
        }

        for (const auto & c : prompt.checkpoints) {
            ok = ok && pcd_write_blob(file, c->data_tgt.data(), c->data_tgt.size()) && pcd_write_blob(file, c->data_dft.data(), c->data_dft.size()) &&
                 pcd_write_blob(file, c->data_spec.data(), c->data_spec.size());
        }

        ok = ok && file.write_val(PCD_MAGIC_END) && file.finish();

        direct = file.direct;
        err    = file.err;
    } catch (...) {
        pcd_remove_file(path_tmp);
        throw;
    }

    std::error_code ec;
    if (ok) {
        std::filesystem::rename(path_tmp, path, ec);
        ok = !ec;
    }
    if (!ok) {
        SRV_WRN("prompt cache disk: failed to write %s: %s, entry dropped\n", path.c_str(), ec ? ec.message().c_str() : strerror(err != 0 ? err : EIO));
        pcd_remove_file(path_tmp);
        return false;
    }

    const size_t size = std::filesystem::file_size(path, ec);
    if (ec || size != size_file) {
        SRV_WRN("prompt cache disk: %s has size %zu, expected %" PRIu64 ", deleted\n", path.c_str(), size, size_file);
        pcd_remove_file(path);
        return false;
    }

    n_written++;
    n_bytes_written += size;

    size_t n_removed = 0;
    {
        std::lock_guard<std::mutex> lock(mtx);

        // same rule as the RAM cache: an entry that is a full prefix of the new one is obsolete
        for (auto it = entries.begin(); it != entries.end();) {
            if ((size_t) it->tokens.get_common_prefix(tokens) == it->tokens.size()) {
                const auto it_rm = it++;
                remove_locked(it_rm);
                n_removed++;
            } else {
                ++it;
            }
        }

        auto it_pos = entries.end();
        while (it_pos != entries.begin() && std::prev(it_pos)->seq > seq) {
            --it_pos;
        }
        entries.insert(it_pos, { tokens.clone(), path, size, seq });
    }

    const double t = (ggml_time_us() - t_start) / 1e6;
    SRV_INF("prompt cache disk: wrote %s, %zu tokens, %zu checkpoints, %.3f MiB in %.3f s (%.2f GB/s, %s%s), removed %zu obsolete\n",
            pcd_name(seq).c_str(), tokens.size(), prompt.checkpoints.size(), size / (1024.0 * 1024.0), t, size / 1e9 / std::max(t, 1e-6), direct ? "direct" : "buffered",
            src.data ? "" : ", from the slot", n_removed);

    return true;
}

uint64_t server_prompt_cache_disk::find_better(const server_tokens & tokens_new, int32_t n_ctx, float & f_keep_best, float & f_sim_best, int & lcp) const {
    std::lock_guard<std::mutex> lock(mtx);

    uint64_t res = 0;

    for (const auto & e : entries) {
        // a state with more cells than the slot has cannot be restored into it
        if ((int32_t) e.tokens.size() > n_ctx) {
            continue;
        }

        const int lcp_cur = e.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / e.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - disk prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", e.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            res = e.seq;
        }
    }

    return res;
}

bool server_prompt_cache_disk::take(uint64_t seq, server_prompt & out, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool & applied) {
    const int64_t t_start = ggml_time_us();

    applied = false;

    std::string path;
    {
        std::lock_guard<std::mutex> lock(mtx);
        const auto it = std::find_if(entries.begin(), entries.end(), [seq](const entry & e) { return e.seq == seq; });
        if (it == entries.end()) {
            return false;
        }
        path = it->path;
        // out of the index first, so the writer does not delete the file while it is read
        entries.erase(it);
    }

    bool     ok     = false;
    bool     direct = false;
    uint64_t size   = 0;
    try {
        pcd_file file(path, false, PCD_BUF_LARGE);
        direct = file.direct;

        pcd_header hdr;
        uint64_t offs_blobs = 0;

        std::error_code ec;
        size = std::filesystem::file_size(path, ec);

        ok = !ec && file.ok() && pcd_read_header(file, key, hdr, offs_blobs) && hdr.file_size(offs_blobs) == size;

        if (ok) {
            out = server_prompt();
            out.tokens = server_tokens::deserialize(hdr.tokens, has_mtmd);
            ok = !out.tokens.empty() && out.tokens.validate(ctx_tgt) && (hdr.size_drft == 0 || ctx_dft != nullptr);
        }

        if (ok) {
            applied = true;
            ok = pcd_read_state(file, ctx_tgt, id_slot, hdr.size_main) &&
                 (hdr.size_drft == 0 ? pcd_read_blob(file, nullptr, 0) : pcd_read_state(file, ctx_dft, id_slot, hdr.size_drft));
        }

        for (const auto & m : hdr.ckpts) {
            if (!ok) {
                break;
            }
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = m.n_tokens;
            ckpt->pos_min  = m.pos_min;
            ckpt->pos_max  = m.pos_max;
            ckpt->data_tgt.resize(m.size_tgt);
            ckpt->data_dft.resize(m.size_dft);
            ckpt->data_spec.resize(m.size_spec);
            ok = pcd_read_blob(file, ckpt->data_tgt.data(), m.size_tgt) && pcd_read_blob(file, ckpt->data_dft.data(), m.size_dft) && pcd_read_blob(file, ckpt->data_spec.data(), m.size_spec);
            out.checkpoints.push_back(std::move(ckpt));
        }

        uint32_t magic_end = 0;
        ok = ok && file.read_val(magic_end) && magic_end == PCD_MAGIC_END;
    } catch (const std::exception & e) {
        SRV_WRN("prompt cache disk: %s: %s\n", path.c_str(), e.what());
        ok = false;
    }

    pcd_remove_file(path);

    if (!ok) {
        SRV_WRN("prompt cache disk: failed to read %s (bad file, checksum mismatch or restore error), deleted\n", path.c_str());
        out = server_prompt();
        return false;
    }

    const double t = (ggml_time_us() - t_start) / 1e6;
    SRV_INF("prompt cache disk: restored %zu tokens, %zu checkpoints, %.3f MiB from %s in %.3f s (%.2f GB/s, %s)\n",
            out.tokens.size(), out.checkpoints.size(), size / (1024.0 * 1024.0), path.c_str(), t, size / 1e9 / std::max(t, 1e-6), direct ? "direct" : "buffered");

    return true;
}

size_t server_prompt_cache_disk::size() const {
    std::lock_guard<std::mutex> lock(mtx);
    size_t res = 0;
    for (const auto & e : entries) {
        res += e.size;
    }
    return res;
}

size_t server_prompt_cache_disk::n_entries() const {
    std::lock_guard<std::mutex> lock(mtx);
    return entries.size();
}

//
// server_slot_sched
//

int32_t server_slot_sched::n_ctx_need(const server_task & task) const {
    return (int32_t) task.n_tokens() + (task.params.n_predict > 0 ? task.params.n_predict : n_ctx_headroom);
}

// a slot fits a task that needs n_ctx_need tokens; the largest slots always do, so that a task larger than every slot
// still gets one (and fails there as it would without --ctx-per-slot), and so that equal slots never filter anything
static bool slot_fits(const std::vector<server_slot_info> & slots, const server_slot_info & slot, int32_t n_ctx_need) {
    int32_t n_ctx_max = 0;
    for (const auto & s : slots) {
        n_ctx_max = std::max(n_ctx_max, s.n_ctx);
    }
    return slot.n_ctx >= n_ctx_need || slot.n_ctx == n_ctx_max;
}

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot, int32_t n_ctx_need) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot && slot_fits(slots, slot, n_ctx_need)) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    // the smallest slot that fits, the larger ones stay free for longer conversations
    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        return a->n_ctx < b->n_ctx;
    });

    // patch 0055: the slots kept for the top client class go last, whatever their size
    std::stable_partition(free_slots.begin(), free_slots.end(), [](const server_slot_info * s) { return !s->keep_for_top; });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot, int32_t n_ctx_need) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot, n_ctx_need)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    // a free slot too small for the task that holds the most of its prompt
    const server_slot_info * ret_src = nullptr;

    bool update_cache = false;

    const int32_t n_need = n_ctx_need(task);

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;
        float f_sim_src  = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // a slot that is too small for the task: its prefix can still be copied to a larger slot (--ctx-per-slot)
            if (task.id_slot == -1 && !slot_fits(slots, slot, n_need)) {
                SLT_TRC(slot, " - too small for the task (%d < %d)\n", slot.n_ctx, n_need);
                if (f_sim_cur > f_sim_src && f_sim_cur > slot_prompt_similarity) {
                    f_sim_src = f_sim_cur;
                    ret_src   = &slot;
                }
                continue;
            }

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1, n_need);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        } else {
            // every slot that fits is busy: wait for one, the prefix stays where it is
            ret_src = nullptr;
        }
    } else {
        // a slot that fits holds the prefix
        ret_src = nullptr;
    }

    if (ret == nullptr) {
        return {};
    }

    // the task continues a conversation that has outgrown its slot: the conversation moves to the larger slot
    if (ret_src != nullptr) {
        SLT_INF(*ret, "takes the prompt of slot %d, too small for the task (%d < %d tokens)\n", ret_src->id, ret_src->n_ctx, n_need);

        server_slot_plan plan = { ret->id, false };
        plan.id_slot_src = ret_src->id;
        return plan;
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    return { ret->id, update_cache };
}
