#pragma once

#include "server-common.h"
#include "server-task.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// prompt cache entries on disk, one file per entry
// the RAM cache spills to it instead of dropping entries, and looks in it on a miss
struct server_prompt_cache_disk {
    struct entry {
        server_tokens tokens;
        std::string   path;
        size_t        size = 0; // file size in bytes
        uint64_t      seq  = 0; // insertion order, from the file name
    };

    server_prompt_cache_disk(const std::string & dir, size_t limit_size, double min_free_pct, size_t queue_max, size_t stream_min, const std::string & key, bool has_mtmd);
    ~server_prompt_cache_disk();

    // take an exclusive lock on the dir, false if another process holds it
    bool lock_dir();

    // read the dir, delete the files that cannot be used; returns the number of entries
    size_t index();

    // write on the writer thread, or on the calling thread if queue_max == 0; blocks when the queue is full
    void spill(server_prompt_cache_state && state);

    // write the state of the slot `id_slot` from the contexts to a file, on the calling thread, after the queued writes are done
    // the state is not copied to RAM, so the slot must not change until this returns; returns false if not written
    bool write_stream(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    // wait for the queued writes
    void drain();

    // write on the calling thread, log and drop on any error; seq == 0: next sequence number
    bool write_safe(const server_prompt_cache_state & state, uint64_t seq);

    // reserve n sequence numbers, returns the first
    uint64_t reserve_seq(size_t n);

    // an entry on disk starts with all of `tokens`
    bool contains(const server_tokens & tokens) const;

    // the best entry for tokens_new that beats f_keep_best and f_sim_best and has at most n_ctx tokens, 0 if none
    uint64_t find_better(const server_tokens & tokens_new, int32_t n_ctx, float & f_keep_best, float & f_sim_best, int & lcp) const;

    // restore the entry into the slot `id_slot` and delete the file (also on failure); out: the prompt of the entry
    // the state goes from the file to the contexts without a copy in RAM
    // applied: the slot state was changed, also when false is returned - then the slot must be cleared
    bool take(uint64_t seq, server_prompt & out, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool & applied);

    size_t size() const;
    size_t n_entries() const;

    // totals of the files written
    std::atomic<size_t> n_written       = 0;
    std::atomic<size_t> n_bytes_written = 0;

    const std::string dir;
    const size_t      limit_size;   // in bytes, 0 = no limit
    const double      min_free_pct; // keep this part of the file system free
    const size_t      queue_max;    // entries that wait for the writer
    const size_t      stream_min;   // in bytes, write_stream() is used for states of this size or more
    const std::string key;
    const bool        has_mtmd;

private:
    // where write() gets the state blobs: host copies, or the contexts of a slot
    struct state_src {
        const server_prompt_data * data = nullptr;

        llama_context * ctx_tgt = nullptr;
        llama_context * ctx_dft = nullptr;
        int32_t         id_slot = -1;
    };

    // log and drop on any error
    bool write(const server_prompt & prompt, const state_src & src, uint64_t seq_req);

    bool write_file(const server_prompt & prompt, const state_src & src, uint64_t seq_req);

    // delete the oldest entries for the cap and the free space floor; false if there is still no room
    bool make_room(uint64_t size_new);

    void remove_locked(std::list<entry>::iterator it);

    void writer_loop();

    mutable std::mutex mtx;
    std::list<entry>   entries; // oldest first
    uint64_t           seq_next = 1;
    int                lock_fd  = -1;

    std::mutex                           mtx_queue;
    std::condition_variable              cv_queue;
    std::deque<server_prompt_cache_state> queue;
    bool                                 writing = false;
    bool                                 stop    = false;
    std::thread                          writer;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // nullptr if disabled
    std::unique_ptr<server_prompt_cache_disk> disk;

    // no RAM tier: every saved entry goes to the disk tier, a disk hit is freed after the restore
    bool ram_off = false;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    // save the state of the slot `id_slot`; returns false if not saved
    // a large state that goes to the disk tier is written from the contexts on the calling thread, else it is copied to RAM first
    bool save(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    // n_ctx: the context of the slot it goes to, the states with more tokens are skipped (--ctx-per-slot)
    // disk_seq: != 0 when the best entry is in the disk tier, then the result is states.end()
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx, int & lcp, uint64_t & disk_seq) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();

    // write all entries to the disk tier, on the calling thread
    void flush_to_disk();

private:
    // an entry with the same lora config holds all of `prompt`
    bool has_prompt(const server_prompt & prompt) const;

    // remove the entries that are fully contained in `prompt`, they are obsolete
    void erase_prefixes(const server_prompt & prompt);

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // call after the state of the last alloc() is filled: an entry that does not fit in RAM goes to the disk tier
    void on_saved();

    // remove the oldest entry, move it to the disk tier if there is one
    void evict_front();

    bool is_over_ram(size_t size) const {
        return ram_off || (limit_size > 0 && size > limit_size);
    }
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    // kimi-k3-spark patch 0055: the slot holds a top-class conversation and the task is of a lower class: it is
    // taken only when no other slot is free
    bool keep_for_top = false;

    // the slot's context (--ctx-per-slot gives each slot its own)
    int32_t n_ctx = 0;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;

    // -1, or a free slot too small for the task that holds its prefix: its state is copied to id_slot first
    int id_slot_src = -1;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // tokens a task without n_predict is expected to generate, see n_ctx_need()
    int32_t n_ctx_headroom = 0;

    // the context a task needs: its prompt and what it generates (n_predict, else n_ctx_headroom)
    int32_t n_ctx_need(const server_task & task) const;

    // idle slots that lose the least by being reused: among the slots that fit n_ctx_need (the largest ones when none
    // does), the slots kept for the top client class last, then the smallest first, then empty slots first, then the
    // least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot, int32_t n_ctx_need) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
