#pragma once

// Remote expert boxes of the expert store: the box config file, the set files, the choice of a box among mirrors, and
// the per-box network client. Header-only so the tests can drive the same code the cache runs.

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Box config (LLAMA_EXPERT_STORE_REMOTE_CONFIG=<path>): one line per box, "key=value" fields separated by blanks,
// '#' starts a comment. A "defaults" line sets the fields every box starts from (wherever it stands in the file):
//
//   defaults deadline_us=3000
//   box name=box-a addr=box-a.example:1234 set=/srv/sets/box-a.set
//   box name=box-b addr=box-b.example:1234 set=/srv/sets/box-b.set weight=1
//   box name=box-c addr=box-c.example:1234 set=/srv/sets/box-c.set weight=3 rows=8 deadline_us=4000
//
// Box fields (all but addr and set optional; addr, set and name are per box only):
//   name         label in the logs (default box<index>)
//   addr         host:port; host is an IPv4 literal or a name resolved (IPv4) at every connect attempt, waited on
//                for at most 1 s (remote_client::resolve)
//   set          file of "layer expert" lines: the experts this box holds. A box's memory budget is the size of its
//                set (placement decides it); overlapping sets are mirrors
//   deadline_us  how long the real lookup waits for the box's reply (default 3000)
//   rows         rows per layer this box takes at most (default: single-token tier no cap, batched tier 4; max 32)
//   weight       share of mirrored experts the box gets relative to the other holders (default 1, 1..1000)
//   cpu          cpu of the box's network thread (default -1: LLAMA_EXPERT_STORE_CPUS or none)
//   stale_ms     a request unanswered this long drops the link (default 1000, min 50)
//   trip         deadline misses in a row that skip the box (default 8, min 1)
//   trip_ms      how long a tripped box is skipped before one more try (default 2000)
//   spin_us      idle time the network thread spins before it blocks (default 300)
// At most 64 boxes. Box order is box index order (logs, set bits).
struct llama_moe_remote_box_cfg {
    std::string name;
    std::string addr;
    std::string set;
    int64_t     deadline_us = 3000;
    int         rows        = 0;
    int         weight      = 1;
    int         cpu         = -1;
    int         stale_ms    = 1000;
    int         trip        = 8;
    int         trip_ms     = 2000;
    int         spin_us     = 300;
};

static constexpr int LLAMA_MOE_REMOTE_MAX_BOXES = 64;
static constexpr int LLAMA_MOE_REMOTE_MAX_ROWS  = 32;

// host:port with a non-empty host and a port in 1..65535
inline bool llama_moe_remote_split_addr(const std::string & hp, std::string & host, int & port) {
    const size_t c = hp.rfind(':');
    if (c == std::string::npos || c == 0 || c + 1 >= hp.size()) {
        return false;
    }
    long p = 0;
    for (size_t i = c + 1; i < hp.size(); ++i) {
        if (hp[i] < '0' || hp[i] > '9' || p > 65535) {
            return false;
        }
        p = p*10 + (hp[i] - '0');
    }
    if (p < 1 || p > 65535) {
        return false;
    }
    host = hp.substr(0, c);
    port = (int) p;
    return true;
}

// parse the text of a config file; on error `err` names the line and nothing is returned
inline bool llama_moe_remote_parse_config(const std::string & text, std::vector<llama_moe_remote_box_cfg> & boxes, std::string & err) {
    boxes.clear();
    err.clear();
    struct line_fields {
        int lineno;
        bool is_defaults;
        std::vector<std::pair<std::string, std::string>> kv;
    };
    std::vector<line_fields> lines;
    std::istringstream in(text);
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        lineno++;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) {
            line.resize(hash);
        }
        std::istringstream ls(line);
        std::string kind;
        if (!(ls >> kind)) {
            continue;
        }
        if (kind != "box" && kind != "defaults") {
            err = "line " + std::to_string(lineno) + ": expected 'box' or 'defaults', got '" + kind + "'";
            return false;
        }
        line_fields lf { lineno, kind == "defaults", {} };
        std::string tok;
        while (ls >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 == tok.size()) {
                err = "line " + std::to_string(lineno) + ": expected key=value, got '" + tok + "'";
                return false;
            }
            lf.kv.emplace_back(tok.substr(0, eq), tok.substr(eq + 1));
        }
        lines.push_back(std::move(lf));
    }
    auto parse_int = [](const std::string & v, long lo, long hi, long & out) {
        char * end = nullptr;
        errno = 0;
        const long n = strtol(v.c_str(), &end, 10);
        if (end == v.c_str() || *end != 0 || errno != 0 || n < lo || n > hi) {
            return false;
        }
        out = n;
        return true;
    };
    auto apply = [&](llama_moe_remote_box_cfg & b, const std::string & k, const std::string & v, bool is_defaults, int ln) {
        auto bad = [&](const char * what) {
            err = "line " + std::to_string(ln) + ": " + k + "=" + v + ": " + what;
            return false;
        };
        long n = 0;
        if (k == "name" || k == "addr" || k == "set") {
            if (is_defaults) {
                return bad("is a per-box field");
            }
            if (k == "name") {
                b.name = v;
            } else if (k == "addr") {
                std::string h;
                int p = 0;
                if (!llama_moe_remote_split_addr(v, h, p)) {
                    return bad("expected host:port with a port in 1..65535");
                }
                b.addr = v;
            } else {
                b.set = v;
            }
        } else if (k == "deadline_us") {
            if (!parse_int(v, 0, 10000000, n)) { return bad("expected 0..10000000"); }
            b.deadline_us = n;
        } else if (k == "rows") {
            if (!parse_int(v, 0, LLAMA_MOE_REMOTE_MAX_ROWS, n)) { return bad("expected 0..32"); }
            b.rows = (int) n;
        } else if (k == "weight") {
            if (!parse_int(v, 1, 1000, n)) { return bad("expected 1..1000"); }
            b.weight = (int) n;
        } else if (k == "cpu") {
            if (!parse_int(v, -1, 1023, n)) { return bad("expected -1..1023"); }
            b.cpu = (int) n;
        } else if (k == "stale_ms") {
            if (!parse_int(v, 50, 600000, n)) { return bad("expected 50..600000"); }
            b.stale_ms = (int) n;
        } else if (k == "trip") {
            if (!parse_int(v, 1, 1000000, n)) { return bad("expected 1..1000000"); }
            b.trip = (int) n;
        } else if (k == "trip_ms") {
            if (!parse_int(v, 0, 3600000, n)) { return bad("expected 0..3600000"); }
            b.trip_ms = (int) n;
        } else if (k == "spin_us") {
            if (!parse_int(v, 0, 1000000, n)) { return bad("expected 0..1000000"); }
            b.spin_us = (int) n;
        } else {
            return bad("unknown field");
        }
        return true;
    };
    llama_moe_remote_box_cfg defaults;
    for (const line_fields & lf : lines) {
        if (lf.is_defaults) {
            for (const auto & kv : lf.kv) {
                if (!apply(defaults, kv.first, kv.second, true, lf.lineno)) {
                    return false;
                }
            }
        }
    }
    std::vector<llama_moe_remote_box_cfg> out;
    for (const line_fields & lf : lines) {
        if (lf.is_defaults) {
            continue;
        }
        llama_moe_remote_box_cfg b = defaults;
        for (const auto & kv : lf.kv) {
            if (!apply(b, kv.first, kv.second, false, lf.lineno)) {
                return false;
            }
        }
        if (b.addr.empty() || b.set.empty()) {
            err = "line " + std::to_string(lf.lineno) + ": a box needs addr= and set=";
            return false;
        }
        if (b.name.empty()) {
            b.name = "box" + std::to_string(out.size());
        }
        for (const auto & o : out) {
            if (o.name == b.name) {
                err = "line " + std::to_string(lf.lineno) + ": duplicate box name '" + b.name + "'";
                return false;
            }
            if (o.addr == b.addr) {
                err = "line " + std::to_string(lf.lineno) + ": duplicate addr '" + b.addr + "' (box '" + o.name + "')";
                return false;
            }
        }
        out.push_back(std::move(b));
        if (out.size() > (size_t) LLAMA_MOE_REMOTE_MAX_BOXES) {
            err = "line " + std::to_string(lf.lineno) + ": more than 64 boxes";
            return false;
        }
    }
    if (out.empty()) {
        err = "no box lines";
        return false;
    }
    boxes = std::move(out);
    return true;
}

inline bool llama_moe_remote_load_config(const char * path, std::vector<llama_moe_remote_box_cfg> & boxes, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        err = std::string("cannot read ") + path + ": " + strerror(errno);
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    if (!llama_moe_remote_parse_config(ss.str(), boxes, err)) {
        err = std::string(path) + ": " + err;
        return false;
    }
    return true;
}

// read a set file ("layer expert" pairs) into bit `bit` of mask [n_layer*n_expert]; pairs out of range are counted in
// n_skipped. Returns false (mask untouched) if the file cannot be read or holds something else than integer pairs.
inline bool llama_moe_remote_read_set(const std::string & path, int bit, size_t n_layer, uint32_t n_expert,
        std::vector<uint64_t> & mask, size_t & n_added, size_t & n_skipped, std::string & err) {
    n_added = 0;
    n_skipped = 0;
    std::ifstream f(path);
    if (!f) {
        err = "cannot read " + path + ": " + strerror(errno);
        return false;
    }
    if (bit < 0 || bit >= LLAMA_MOE_REMOTE_MAX_BOXES || mask.size() != n_layer*(size_t) n_expert) {
        err = "bad box index or mask";
        return false;
    }
    std::vector<size_t> idx;
    long long a = 0, b = 0;
    while (f >> a >> b) {
        if (a >= 0 && (size_t) a < n_layer && b >= 0 && (uint64_t) b < n_expert) {
            idx.push_back((size_t) a*n_expert + (size_t) b);
        } else {
            n_skipped++;
        }
    }
    if (!f.eof()) {
        err = path + ": expected \"layer expert\" integer pairs";
        return false;
    }
    const uint64_t m = uint64_t(1) << bit;
    for (size_t i : idx) {
        if ((mask[i] & m) == 0) {
            mask[i] |= m;
            n_added++;
        }
    }
    return true;
}

// Select a usable box holding the expert (bit bx in mask) with the least load per weight (weight nullptr: all 1),
// skipping boxes whose load + add_load would pass cap_per_box (nullptr: no cap), ties broken round-robin from
// rr_cursor (advanced when the expert is mirrored). -1 if none.
inline int llama_moe_remote_pick_box(
        uint64_t mask,
        size_t nb,
        const uint8_t * usable,
        const int32_t * load,
        const int32_t * cap_per_box,
        const int32_t * weight,
        int32_t add_load,
        uint32_t & rr_cursor) {
    if (mask == 0 || nb == 0 || usable == nullptr || load == nullptr) {
        return -1;
    }
    const size_t n = nb > 64 ? 64 : nb;
    const size_t start = n > 1 ? (size_t) (rr_cursor % (uint32_t) n) : 0;
    int best_bx = -1;
    for (size_t step = 0; step < n; ++step) {
        const size_t bx = (start + step) % n;
        if ((mask & (uint64_t(1) << bx)) == 0 || !usable[bx]) {
            continue;
        }
        if (cap_per_box != nullptr && load[bx] + add_load > cap_per_box[bx]) {
            continue;
        }
        if (best_bx < 0) {
            best_bx = (int) bx;
            continue;
        }
        // load[bx]/w[bx] < load[best]/w[best]
        const int64_t wb = weight != nullptr ? weight[bx] : 1;
        const int64_t wbest = weight != nullptr ? weight[best_bx] : 1;
        if ((int64_t) load[bx]*wbest < (int64_t) load[best_bx]*wb) {
            best_bx = (int) bx;
        }
    }
    if (best_bx >= 0 && (mask & (mask - 1)) != 0) {
        rr_cursor++;
    }
    return best_bx;
}

// ---------------------------------------------------------------------------------------------------------------------
// The network client of one box.
namespace llama_moe_remote {

// kimi-k3-spark patch 0003: remote experts (the boxes of LLAMA_EXPERT_STORE_REMOTE_CONFIG). Each remote box holds
// a static set of records and computes those experts' rows for a single token: request = int32 [17] {k, global ids} +
// the experts' input (n_in f32), reply = k rows of n_out f32, unweighted, in request order (a server may stream them
// one by one). One remote_client per box: one persistent TCP connection (TCP_NODELAY), requests pipelined, replies
// in order, a dedicated thread that sends and busy-polls the socket while a request is in flight (idle, it blocks on a
// futex doorbell the post rings). The poller fills a slot (only when the slot is free and the box is usable) and
// later consumes it or abandons it (its reply is still drained and dropped).
// Reliability: a broken link (EOF, error, a send that stalls, or a request older than stale_ms) frees every slot in
// flight and reconnects with exponential backoff (non-blocking connect with a timeout, so a box that vanished never
// blocks); a box that misses its deadline trip_after times in a row is skipped for trip_ms (circuit breaker). The
// cache reads anything that did not arrive from its own store, which gives the same rows, so a dead, slow or
// rebooting box only costs speed.
// kimi-k3-spark patch 0003: LLAMA_EXPERT_STORE_REMOTE_TRACE=<path> (diagnostics, off by default): per request
// timestamps (CLOCK_MONOTONIC_RAW ns) at every hand-off of the remote round trip, in a ring allocated at start (the
// request path only stores integers). Written as TSV to <path>.<box> on SIGUSR1 (by the network thread, when nothing
// is in flight) and at shutdown. With the trace on, header word 16 carries the request's sequence number when k < 16
// (the server ignores ids past k), so a k3x K3X_TRACE dump can be joined request by request
// (tools/bitexact/sycl/trace_report.py).
inline uint64_t remote_ns() {
#if defined(__linux__)
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t) t.tv_sec*1000000000ull + (uint64_t) t.tv_nsec;
#else
    return 0;
#endif
}
#if defined(__linux__)
inline std::atomic<int> remote_trace_sig{0};
inline void remote_trace_on_sigusr1(int) { remote_trace_sig.store(1); }
#endif
// What to tell the user of a box that closed the link on its first request, before any reply: a box that does not
// know the request's magic does that, every time. The hint follows the kind of request in flight. A batched request
// (the batched tier, LLAMA_EXPERT_STORE_REMOTE_COLS=1 or LLAMA_EXPERT_STORE_REMOTE_MULTI=1) is known by its slot's
// flag, not by its token count: it carries the box's distinct tokens, which can be one. With the batched tier on, the
// old wire is no way out for a single-token request either, since it cannot carry that tier: the hint then says to
// unset LLAMA_EXPERT_STORE_REMOTE_MULTI first, the one of the two variables that leaves single-token requests.
enum llama_moe_remote_closed_hint {
    LLAMA_MOE_REMOTE_CLOSED_BATCHED,          // the box closed the link on a batched request
    LLAMA_MOE_REMOTE_CLOSED_SINGLE_NO_OLD,    // ... on a single-token request, the batched tier on (REMOTE_MULTI=1)
    LLAMA_MOE_REMOTE_CLOSED_SINGLE,           // ... on a single-token request, the batched tier off
};

inline llama_moe_remote_closed_hint llama_moe_remote_closed_hint_of(bool batched_inflight, bool client_batched) {
    if (batched_inflight) {
        return LLAMA_MOE_REMOTE_CLOSED_BATCHED;
    }
    return client_batched ? LLAMA_MOE_REMOTE_CLOSED_SINGLE_NO_OLD : LLAMA_MOE_REMOTE_CLOSED_SINGLE;
}

struct remote_trace_rec {
    int64_t  seq;
    int32_t  il, k, n_ok, flags;       // flags: 1 done by the deadline, 2 abandoned, 4 slot freed by a broken link
    int32_t  cpu_pick, cpu_done;       // network thread's cpu at pick-up and at the last byte
    int64_t  ivcsw_pick, ivcsw_done;   // its involuntary context switches so far (getrusage RUSAGE_THREAD)
    uint32_t sleeps;                   // network thread idle blocks (doorbell waits, 1 ms timeout) between its last work and the pick-up
    uint64_t t_early;                  // early lookup planned the candidates (poller, fill_early)
    uint64_t t_hook;                   // "moe_rpost" reached the poller (cuda_hook entry, before the cache lock); = t_early with the early post
    uint64_t t_lock;                   // remote_post entered (cache lock held)
    uint64_t t_post;                   // x copied into the slot, slot QUEUED
    uint64_t t_pick;                   // network thread saw it
    uint64_t t_sent;                   // header + x written to the socket
    uint64_t t_first;                  // first bytes of the reply
    uint64_t t_row0;                   // first row complete
    uint64_t t_done;                   // last byte of the reply
    uint64_t t_late_hook;              // the real lookup reached the poller (cuda_hook entry, before the cache lock)
    uint64_t t_resolve;                // remote_resolve entered (local reads of the layer done)
    uint64_t t_wait_end;               // stopped waiting for this box
    uint64_t t_placed;                 // rows copied into the remote rows
    uint64_t t_resolve_end;            // remote_resolve done (incl. the local reads of rows that did not arrive)
};

struct remote_client {
    static constexpr int NSLOT = 8;
    static constexpr int KMAX  = 16;
    // window nd (LLAMA_EXPERT_STORE_REMOTE_COLS=1): the batched protocol, one request per box per MoE layer of a decode
    // step for every sequence of the batch: int32 hdr[4 + 2*KND] { 0x4E440000|k, ntok, seq, layer, (gid, tok) x k }
    // + ntok inputs of n_in f32; the reply is k rows of n_out f32 in request order. The magic names the row order of
    // this engine's own expert kernel, so a box can never answer in another one (patch 0067): ND_MAGIC = the four-warp
    // ncols_dst=1 kernel (GGML_CUDA_MMVQ_EXACT_COLS=1), ND_MAGIC_MOE = the one-warp-per-token MoE kernel that
    // GGML_CUDA_BATCH_INVARIANT=1 runs at every width. A box that does not know a magic drops the connection.
    static constexpr int KND   = 32;
#if defined(__linux__)
    static constexpr int TND   = 8;
#endif
    static constexpr uint32_t ND_MAGIC = 0x4E440000u;
    static constexpr uint32_t ND_MAGIC_MOE = 0x4E450000u;
    // remote prefill: the prompt-batch request in the order of the MMQ tile kernels a prompt batch's MUL_MAT_ID runs,
    // int32 { 0x4E470000, npairs, ntok, seq, layer, T, nch, 0 } + int32 (gid, tok, z, rank) x npairs + ntok inputs
    // of n_in f32: T is the launch's token count (the ubatch), nch its expert channels (the prefill map's length with
    // the bank, n_expert staged), z the expert's channel (its index in that numbering) and rank the token's rank among the expert's tokens in token order (the box derives the tile from them).
    // The reply is npairs rows of n_out f32 in pair order, streamed per expert group. Pairs are grouped by gid,
    // gids ascending. (0x4E460000, the same without T, nch, z, rank, answers in the one-warp MoE order: decode's.)
    static constexpr uint32_t PF_MAGIC = 0x4E470000u;
    static constexpr int PF_HDR = 8;
    static constexpr int PF_PAIRS_MAX = 16384;
    static constexpr int PF_TOK_MAX = 2048;
    // a reply row is used only if every value is a finite number: a server answers NaN rows for ids it does not
    // hold, and an infinity is no result either; such a row is refused and the expert computed locally
    static bool row_ok(const float * r, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(r[i])) {
                return false;
            }
        }
        return true;
    }
    enum { FREE = 0, QUEUED = 1, SENT = 2, DONE = 3, ABANDONED = 4 };
    struct slot {
        std::atomic<int> state{FREE};
        std::atomic<int> rows_done{0}; // rows of the reply complete so far
        bool             sent = false; // net thread only
        int32_t          hdr[4 + 2*KND] = {};
        bool             pf = false;   // a prompt-batch request: the header and pairs are in phdr, not hdr
        std::vector<int32_t> phdr;     // { PF_MAGIC, npairs, ntok, seq, layer, T, nch, 0, (gid, tok, z, rank) x npairs }
        int              k = 0;        // rows the reply carries
        int              ntok = 1;     // inputs the request carries (batched protocol)
        bool             cols = false; // a request of the batched tier (window nd): k pairs over ntok tokens
        std::vector<float> x;
        std::vector<float> rows;
        std::chrono::steady_clock::time_point t_post, t_done;
        int64_t          tseq = -1;    // LLAMA_EXPERT_STORE_REMOTE_TRACE: the request's sequence number
    };
    std::string name;                    // the config's box name (logs)
    std::string host;                    // IPv4 literal or a name resolved at every connect attempt
    int         port = 0;
    int         id = 0;
    void      (*pin_default)() = nullptr; // pins the network thread when cpu < 0 (the store's CPU set)
    int         n_in = 0, n_out = 0;
    bool        nd = false;              // the window-nd wire (the single-token tier's default, and the batched tier's)
    bool        batched = false;         // the batched tier (LLAMA_EXPERT_STORE_REMOTE_COLS=1): no old-wire fallback exists
    int64_t     deadline_us = 3000;      // config deadline_us: how long the real lookup waits for a reply
    int         stale_ms = 1000;         // config stale_ms: a request unanswered this long drops the link
    int         trip_after = 8;          // config trip: consecutive deadline misses that trip the breaker
    int         trip_ms = 2000;          // config trip_ms: how long a tripped box is skipped
    int         n_boxes = 1;             // boxes in all (the trace's SIGUSR1 flag is cleared by the last one)
    std::atomic<bool> pf_ok{true};       // remote prefill: cleared (net thread) when the box drops the link on a prompt-batch request
    int         pf_inflight = 0;         // net thread: prompt-batch requests sent and not yet answered
    int         single_inflight = 0;     // net thread: single-token requests sent on this link and not yet answered
    uint64_t    n_single_done = 0;       // net thread: single-token replies received whole, over all links
    std::atomic<bool> wire_warned{false}; // the wire-mismatch error was logged (net thread writes it)
    int64_t     spin_us = 300;           // config spin_us: idle time the net thread spins before it blocks
    int         cpu = -1;                // config cpu: the net thread's cpu (-1: pin_default)
    slot        slots[NSLOT];
    uint64_t    seq_post = 0;              // poller only
    std::atomic<uint64_t> seq_queued{0};   // published by the poller after a slot is QUEUED
    // doorbell: an idle net thread blocks on it (futex, 1 ms timeout for its housekeeping) instead of napping 100 us
    // at a time, and a post wakes it (the wake costs the poller a syscall only when the thread is blocked)
    std::atomic<uint32_t> bell{0};
    std::atomic<uint32_t> blocked{0};
    std::atomic<bool> connected{false};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> n_connects{0}, n_disconnects{0}, n_stale{0};
    // poller-side state and stats
    int      misses_in_row = 0;
    std::chrono::steady_clock::time_point tripped_until{};
    uint64_t n_trips = 0, n_posts = 0, n_rows = 0, n_hits = 0, n_late = 0, n_late_rows = 0, n_partial = 0, n_nan_rows = 0,
             n_unsent = 0, n_shadow_ontime = 0;
    std::vector<uint32_t> rtt_us = std::vector<uint32_t>(16384, 0); // post -> complete reply, of the replies in time (ring)
    size_t   rtt_next = 0;
    std::thread th;
    // LLAMA_EXPERT_STORE_REMOTE_TRACE
    std::vector<remote_trace_rec> trace;   // ring, empty when off
    std::string trace_path;
    int64_t  trace_seq = 0;                // poller only
    remote_trace_rec * tr(int64_t seq) { return trace.empty() || seq < 0 ? nullptr : &trace[(size_t) seq % trace.size()]; }
#if defined(__linux__)
    void trace_dump() {
        if (trace.empty()) {
            return;
        }
        const std::string p = trace_path + "." + std::to_string(id);
        FILE * f = fopen(p.c_str(), "w");
        if (f == nullptr) {
            return;
        }
        fprintf(f, "seq\til\tk\tn_ok\tflags\tcpu_pick\tcpu_done\tivcsw_pick\tivcsw_done\tsleeps\tt_early\tt_hook\tt_lock\tt_post\tt_pick\tt_sent\tt_first\tt_row0\tt_done\tt_late_hook\tt_resolve\tt_wait_end\tt_placed\tt_resolve_end\n");
        const int64_t n = std::min<int64_t>(trace_seq, (int64_t) trace.size());
        for (int64_t j = trace_seq - n; j < trace_seq; ++j) {
            const remote_trace_rec & r = trace[(size_t) j % trace.size()];
            fprintf(f, "%lld\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%lld\t%u", (long long) r.seq, r.il, r.k, r.n_ok, r.flags, r.cpu_pick, r.cpu_done,
                (long long) r.ivcsw_pick, (long long) r.ivcsw_done, r.sleeps);
            for (uint64_t t : { r.t_early, r.t_hook, r.t_lock, r.t_post, r.t_pick, r.t_sent, r.t_first, r.t_row0, r.t_done,
                                r.t_late_hook, r.t_resolve, r.t_wait_end, r.t_placed, r.t_resolve_end }) {
                fprintf(f, "\t%llu", (unsigned long long) t);
            }
            fprintf(f, "\n");
        }
        fclose(f);
        LLAMA_LOG_INFO("expert store: remote box %d: %lld traced requests written to %s\n", id, (long long) n, p.c_str());
    }
    static int64_t thread_ivcsw() {
        rusage ru;
        return getrusage(RUSAGE_THREAD, &ru) == 0 ? (int64_t) ru.ru_nivcsw : -1;
    }

    // the address is checked here; the box itself need not be up (the net thread connects with backoff)
    bool start(const std::string & hp, int box, int nin, int nout) {
        if (!llama_moe_remote_split_addr(hp, host, port)) {
            return false;
        }
        id = box;
        if (name.empty()) {
            name = "box" + std::to_string(box);
        }
        n_in = nin;
        n_out = nout;
        for (slot & s : slots) {
            s.x.assign((size_t) n_in*(nd ? TND : 1), 0.0f);
            s.rows.assign((size_t) (nd ? KND : KMAX)*n_out, 0.0f);
        }
        th = std::thread([this] { main(); });
        return true;
    }
    void shutdown() {
        stop = true;
        ring();
        if (th.joinable()) {
            th.join();
            trace_dump();
        }
    }
    ~remote_client() { shutdown(); }

    // poller: the slot the next post would use, if the box is usable now (link up, breaker closed, slot free)
    slot * next_free() {
        if (!connected.load(std::memory_order_acquire)) {
            return nullptr;
        }
        if (misses_in_row >= trip_after) {
            const auto now = std::chrono::steady_clock::now();
            if (tripped_until == std::chrono::steady_clock::time_point{}) {
                tripped_until = now + std::chrono::milliseconds(trip_ms);
                n_trips++;
                LLAMA_LOG_WARN("expert store: remote box %d '%s' (%s:%d): %d deadline misses in a row, skipped for %d ms (its experts are read locally meanwhile)\n", id, name.c_str(), host.c_str(), port, misses_in_row, trip_ms);
            }
            if (now < tripped_until) {
                return nullptr;
            }
            // half open: one more try; a hit closes the breaker, a miss re-trips it
            tripped_until = {};
            misses_in_row = trip_after - 1;
        }
        slot & s = slots[seq_post % NSLOT];
        if (s.state.load(std::memory_order_acquire) != FREE) {
            return nullptr;
        }
        s.pf = false;
        s.cols = false;
        return &s;
    }
    // poller: a request of the batched tier (window nd). k pairs (global id, token) over nt distinct tokens, each
    // token below nt naming its input in x (nt inputs of n_in floats); the reply is k rows
    void set_cols(slot * s, uint32_t magic, int32_t il, int k, int nt, const int32_t * gids, const int32_t * toks, const float * x) const {
        s->k = k;
        s->ntok = nt;
        s->cols = true;
        s->hdr[0] = (int32_t) (magic | (uint32_t) k);
        s->hdr[1] = nt;
        s->hdr[2] = (int32_t) n_posts;
        s->hdr[3] = il;
        for (int r = 0; r < KND; ++r) {
            s->hdr[4 + 2*r] = r < k ? gids[r] : 0;
            s->hdr[5 + 2*r] = r < k ? toks[r] : 0;
        }
        memcpy(s->x.data(), x, (size_t) nt*n_in*sizeof(float));
    }

    // poller: the header of a single-token request of k <= KMAX global expert ids (layer*n_expert + expert): the
    // window-nd wire (magic|k, ntok = 1, seq, layer, (gid, 0) x KND) or, without nd, the old 17-int one (k, gids)
    void set_single(slot * s, uint32_t magic, int32_t il, int k, const int32_t * gids) const {
        s->k = k;
        s->ntok = 1;
        s->cols = false;
        if (nd) {
            s->hdr[0] = (int32_t) (magic | (uint32_t) k);
            s->hdr[1] = 1;
            s->hdr[2] = (int32_t) n_posts;
            s->hdr[3] = il;
            for (int r = 0; r < KND; ++r) {
                s->hdr[4 + 2*r] = r < k ? gids[r] : 0;
                s->hdr[5 + 2*r] = 0;
            }
        } else {
            s->hdr[0] = k;
            for (int r = 0; r < KMAX; ++r) {
                s->hdr[1 + r] = r < k ? gids[r] : 0;
            }
        }
    }
    // poller: hand a filled slot (hdr, x) to the net thread
    void post(slot * s) {
        s->t_post = std::chrono::steady_clock::now();
        s->rows_done.store(0, std::memory_order_relaxed);
        s->state.store(QUEUED, std::memory_order_release);
        seq_post++;
        seq_queued.store(seq_post, std::memory_order_seq_cst);
        ring();
    }
    // poller: wake the net thread if it is blocked (seq_cst on both sides: either it sees the new seq_queued before
    // it blocks, or the bell changed under its futex wait, or we see it blocked and wake it)
    void ring() {
        bell.fetch_add(1, std::memory_order_seq_cst);
        if (blocked.load(std::memory_order_seq_cst) != 0) {
#if defined(__linux__)
            syscall(SYS_futex, (uint32_t *) &bell, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#endif
        }
    }
    // poller: the outcome of a posted request of k rows. Waits (busy) until the reply is complete or the box's
    // deadline (from the post) passes, unless !wait, then gives up on it. Returns the rows usable from the front of
    // s->rows: k when the reply is complete (done = true; the caller frees the slot), the rows complete so far of a
    // reply still streaming in (the net thread only writes past them), 0 when the link broke and freed the slot.
    // The caller reads every row past the returned count itself.
    int collect(slot * s, int k, bool wait, bool & done) {
        const auto deadline = s->t_post + std::chrono::microseconds(deadline_us);
        int st = s->state.load(std::memory_order_acquire);
        while (wait && (st == QUEUED || st == SENT) && std::chrono::steady_clock::now() < deadline) {
            st = s->state.load(std::memory_order_acquire);
        }
        done = st == DONE;
        int n_rows = done ? k : s->rows_done.load(std::memory_order_acquire);
        if (!done) {
            if (abandon(s)) {
                done = true;
                n_rows = k;
            } else if (s->state.load(std::memory_order_acquire) == FREE) {
                n_rows = 0;
            }
        }
        return std::min(n_rows, k);
    }
    // poller: give up on a slot (deadline); true if it was done after all
    bool abandon(slot * s) {
        int st = SENT;
        if (s->state.compare_exchange_strong(st, ABANDONED)) {
            return false;
        }
        st = QUEUED;
        if (s->state.compare_exchange_strong(st, ABANDONED)) {
            return false;
        }
        return st == DONE; // DONE (consume it) or FREE (the link broke)
    }

    // the box's IPv4 address: the literal, or the name resolved now (a box that moved is found at the next connect).
    // A name is resolved on a helper thread this thread waits on for at most RESOLVE_MS (checking stop): a resolver
    // that hangs must not hold the network thread, and shutdown() that joins it, for its own timeout of seconds. A
    // lookup that is still running is waited on again at the next attempt rather than started twice; one that
    // finishes after the process is done with it frees itself.
    static constexpr int RESOLVE_MS = 1000;
    struct dns_job {
        std::mutex              mu;
        std::condition_variable cv;
        bool                    done = false;
        bool                    ok   = false;
        in_addr                 addr = {};
    };
    std::shared_ptr<dns_job> dns_pending; // net thread only
    bool resolve(sockaddr_in & a) {
        a = {};
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t) port);
        if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) == 1) {
            return true;
        }
        if (dns_pending == nullptr) {
            dns_pending = std::make_shared<dns_job>();
            std::thread([job = dns_pending, name = host] {
                addrinfo hints = {};
                hints.ai_family = AF_INET;
                hints.ai_socktype = SOCK_STREAM;
                addrinfo * res = nullptr;
                const bool ok = getaddrinfo(name.c_str(), nullptr, &hints, &res) == 0 && res != nullptr;
                std::lock_guard<std::mutex> lk(job->mu);
                if (ok) {
                    job->addr = ((const sockaddr_in *) res->ai_addr)->sin_addr;
                }
                if (res != nullptr) {
                    freeaddrinfo(res);
                }
                job->ok = ok;
                job->done = true;
                job->cv.notify_all();
            }).detach();
        }
        const std::shared_ptr<dns_job> job = dns_pending;
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(RESOLVE_MS);
        std::unique_lock<std::mutex> lk(job->mu);
        while (!job->done && !stop.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < until) {
            job->cv.wait_for(lk, std::chrono::milliseconds(10));
        }
        if (!job->done) {
            return false; // still running: the next attempt waits on it again
        }
        dns_pending.reset();
        if (!job->ok) {
            return false;
        }
        a.sin_addr = job->addr;
        return true;
    }
    // non-blocking connect with a timeout: a box that is down or rebooting must not block this thread (or shutdown)
    int try_connect(int timeout_ms) {
        int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
        if (fd < 0) {
            return -1;
        }
        sockaddr_in a = {};
        if (!resolve(a)) {
            close(fd);
            return -1;
        }
        if (connect(fd, (sockaddr *) &a, sizeof a) != 0) {
            if (errno != EINPROGRESS) {
                close(fd);
                return -1;
            }
            pollfd p = { fd, POLLOUT, 0 };
            int err = 0;
            socklen_t len = sizeof err;
            if (poll(&p, 1, timeout_ms) != 1 || getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0 || err != 0) {
                close(fd);
                return -1;
            }
        }
        // back to blocking for the sends, bounded by a send timeout; the receives use MSG_DONTWAIT
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        timeval tv = { 0, 200000 };
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        return fd;
    }

    void main() {
        if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            if (sched_setaffinity(0, sizeof(set), &set) != 0) {
                LLAMA_LOG_WARN("expert store: remote box %d: cannot pin the network thread to cpu %d: %s\n", id, cpu, strerror(errno));
            }
        } else if (pin_default != nullptr) {
            pin_default();
        }
        int fd = -1;
        uint64_t next_send = 0, next_recv = 0;
        size_t got = 0;      // bytes of the head reply received
        int backoff_ms = 50;
        bool warned = false;
        uint32_t sleeps = 0; // LLAMA_EXPERT_STORE_REMOTE_TRACE: idle blocks (doorbell waits) since the last work
        auto t_work = std::chrono::steady_clock::now(); // last work: the thread spins spin_us past it, then blocks
        // peer_closed: the box closed or reset the link (EOF, ECONNRESET, EPIPE), not a timeout of ours
        auto drop_link = [&](const char * why, bool peer_closed) {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            connected.store(false, std::memory_order_release);
            n_disconnects++;
            LLAMA_LOG_WARN("expert store: remote box %d '%s' (%s:%d): %s, reconnecting (its experts are read locally meanwhile)\n", id, name.c_str(), host.c_str(), port, why);
            if (pf_inflight > 0 && pf_ok.load(std::memory_order_relaxed)) {
                // a server that does not know the prompt-batch request drops the connection on it: stop sending them
                pf_ok.store(false, std::memory_order_release);
                LLAMA_LOG_WARN("expert store: remote box %d: the link dropped with a prompt-batch request in flight, remote prefill off for this box\n", id);
            }
            if (nd && peer_closed && single_inflight > 0 && n_single_done == 0 && !wire_warned.load(std::memory_order_relaxed)) {
                // a box that does not know the request's magic closes the link on it, every time: its experts are
                // then always read locally (exact, but the box does nothing). A stale timeout is not this (a cold or
                // hung box), only the box closing the link before its first reply.
                wire_warned.store(true, std::memory_order_release);
                // the message names the kind of request the box closed on: both tiers share this link and the nd wire
                bool batched_inflight = false;
                for (const slot & s : slots) {
                    batched_inflight = batched_inflight || (s.sent && !s.pf && s.cols);
                }
                switch (llama_moe_remote_closed_hint_of(batched_inflight, batched)) {
                case LLAMA_MOE_REMOTE_CLOSED_BATCHED:
                    LLAMA_LOG_ERROR("expert store: remote box %d '%s' (%s:%d): the box closed the link on its first batched request, "
                        "before any reply: it may not know the window-nd request (LLAMA_EXPERT_STORE_REMOTE_COLS=1 or LLAMA_EXPERT_STORE_REMOTE_MULTI=1) or this "
                        "engine's row-order magic; until then its experts are read locally\n", id, name.c_str(), host.c_str(), port);
                    break;
                case LLAMA_MOE_REMOTE_CLOSED_SINGLE_NO_OLD:
                    LLAMA_LOG_ERROR("expert store: remote box %d '%s' (%s:%d): the box closed the link on its first single-token request, "
                        "before any reply: it may not know the window-nd request or this engine's row-order magic. A box that speaks "
                        "only the old 17-int header cannot serve the batched tier: to use it for one-token steps, unset "
                        "LLAMA_EXPERT_STORE_REMOTE_MULTI and set LLAMA_EXPERT_STORE_REMOTE_WIRE=old; until then its experts are read locally\n",
                        id, name.c_str(), host.c_str(), port);
                    break;
                default:
                    LLAMA_LOG_ERROR("expert store: remote box %d '%s' (%s:%d): the box closed the link on its first single-token request, "
                        "before any reply: if this box speaks only the old 17-int header, set LLAMA_EXPERT_STORE_REMOTE_WIRE=old; "
                        "until then its experts are read locally\n", id, name.c_str(), host.c_str(), port);
                    break;
                }
            }
            pf_inflight = 0;
            single_inflight = 0;
            // everything in flight is lost: free the slots (a poller waiting on one sees FREE and reads locally)
            for (slot & s : slots) {
                s.sent = false;
                s.state.store(FREE, std::memory_order_release);
            }
            next_send = next_recv = seq_queued.load(std::memory_order_acquire);
            got = 0;
            backoff_ms = 50;
        };
        while (!stop.load(std::memory_order_relaxed)) {
            if (fd < 0) {
                fd = try_connect(500);
                if (fd < 0) {
                    if (!warned) {
                        LLAMA_LOG_WARN("expert store: remote box %d '%s' (%s:%d): not reachable, retrying with backoff (its experts are read locally meanwhile)\n", id, name.c_str(), host.c_str(), port);
                        warned = true;
                    }
                    for (int i = 0; i < backoff_ms/10 && !stop.load(); ++i) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    backoff_ms = std::min(backoff_ms*2, 2000);
                    continue;
                }
                warned = false;
                next_send = next_recv = seq_queued.load(std::memory_order_acquire);
                got = 0;
                n_connects++;
                connected.store(true, std::memory_order_release);
                // the flag before the line: a test waits for this line and then finds the box usable
                LLAMA_LOG_INFO("expert store: remote box %d '%s': connected to %s:%d (connect %llu)\n", id, name.c_str(), host.c_str(), port, (unsigned long long) n_connects.load());
            }
            bool work = false;
            // send everything queued, in order
            const uint64_t q = seq_queued.load(std::memory_order_acquire);
            bool broken = false;
            bool closed = false; // the box closed or reset the link (not a timeout)
            while (next_send < q) {
                slot & s = slots[next_send % NSLOT];
                if (s.pf && pf_inflight > 0) {
                    // one prompt-batch request in flight per box: a box that answers sequentially would block on
                    // its reply while this thread blocks on the next request's input, and the send timeout would
                    // drop the link; the reply is drained below first
                    break;
                }
                if (s.state.load(std::memory_order_acquire) == QUEUED) {
                    remote_trace_rec * t = s.pf ? nullptr : tr(s.tseq);
                    if (t != nullptr) {
                        t->t_pick = remote_ns();
                        t->sleeps = sleeps;
                        t->cpu_pick = sched_getcpu();
                        t->ivcsw_pick = thread_ivcsw();
                    }
                    const size_t hb = s.pf ? sizeof(int32_t)*s.phdr.size() : nd ? sizeof(int32_t)*(4 + 2*KND) : sizeof(int32_t)*(1 + KMAX);
                    const void * hp = s.pf ? (const void *) s.phdr.data() : (const void *) s.hdr;
                    pf_inflight += s.pf ? 1 : 0; // before the send: a box that closes on the magic fails the send
                    single_inflight += s.pf ? 0 : 1;
                    errno = 0;
                    if (!send_all2(fd, hp, hb, s.x.data(), (size_t) (s.pf || nd ? s.ntok : 1)*n_in*sizeof(float))) {
                        broken = true;
                        closed = errno == EPIPE || errno == ECONNRESET;
                        break;
                    }
                    if (t != nullptr) {
                        t->t_sent = remote_ns();
                    }
                    s.sent = true;
                    int st = QUEUED;
                    s.state.compare_exchange_strong(st, SENT); // or it was abandoned meanwhile: still drain its reply
                } // else abandoned before it was sent: nothing to receive
                next_send++;
                work = true;
            }
            if (broken) {
                drop_link("send failed", closed);
                continue;
            }
            // receive the head replies
            while (next_recv < next_send) {
                slot & s = slots[next_recv % NSLOT];
                if (!s.sent) {
                    int st = ABANDONED;
                    s.state.compare_exchange_strong(st, FREE);
                    next_recv++;
                    continue;
                }
                const size_t want = (size_t) s.k*n_out*sizeof(float);
                const ssize_t r = recv(fd, (char *) s.rows.data() + got, want - got, MSG_DONTWAIT);
                if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    broken = true;
                    closed = r == 0 || errno == ECONNRESET;
                    break;
                }
                if (r < 0) {
                    // nothing yet: a server that stopped answering (hung, paused) is dropped after stale_ms
                    if (std::chrono::steady_clock::now() - s.t_post > std::chrono::milliseconds(stale_ms)) {
                        n_stale++;
                        broken = true;
                    }
                    break;
                }
                work = true;
                remote_trace_rec * t = s.pf ? nullptr : tr(s.tseq);
                if (t != nullptr) {
                    const uint64_t now = remote_ns();
                    if (got == 0) {
                        t->t_first = now;
                    }
                    if (got < (size_t) n_out*sizeof(float) && got + (size_t) r >= (size_t) n_out*sizeof(float)) {
                        t->t_row0 = now;
                    }
                }
                got += (size_t) r;
                s.rows_done.store((int) (got/((size_t) n_out*sizeof(float))), std::memory_order_release);
                if (got < want) {
                    continue;
                }
                got = 0;
                s.sent = false;
                if (s.pf) {
                    pf_inflight--;
                } else {
                    single_inflight--;
                    n_single_done++;
                }
                s.t_done = std::chrono::steady_clock::now();
                if (t != nullptr) {
                    t->t_done = remote_ns();
                    t->cpu_done = sched_getcpu();
                    t->ivcsw_done = thread_ivcsw();
                }
                int st = SENT;
                if (!s.state.compare_exchange_strong(st, DONE)) {
                    s.state.store(FREE, std::memory_order_release); // abandoned: drop it
                }
                next_recv++;
            }
            if (broken) {
                drop_link(closed ? "connection closed by the box" : "connection lost or server not answering", closed);
                continue;
            }
            if (work || next_recv < next_send) {
                if (work) {
                    sleeps = 0;
                    t_work = std::chrono::steady_clock::now();
                }
            } else {
                if (!trace.empty() && remote_trace_sig.load(std::memory_order_relaxed)) {
                    trace_dump(); // nothing in flight; one dump per signal (the flag is shared: the last box clears it)
                    if (id + 1 >= n_boxes) {
                        remote_trace_sig.store(0);
                    }
                }
                if (std::chrono::steady_clock::now() - t_work > std::chrono::microseconds(spin_us)) {
                    // nothing in flight for a while: block on the doorbell until the next post (or 1 ms)
                    const uint32_t b = bell.load(std::memory_order_seq_cst);
                    blocked.store(1, std::memory_order_seq_cst);
                    if (seq_queued.load(std::memory_order_seq_cst) == next_send && !stop.load(std::memory_order_seq_cst)) {
#if defined(__linux__)
                        const timespec ts = { 0, 1000000 };
                        syscall(SYS_futex, (uint32_t *) &bell, FUTEX_WAIT_PRIVATE, b, &ts, nullptr, 0);
#else
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
#endif
                        sleeps++;
                    }
                    blocked.store(0, std::memory_order_relaxed);
                }
            }
        }
        if (fd >= 0) {
            close(fd);
        }
        connected.store(false);
    }
    // header and input in one sendmsg (one syscall; with TCP_NODELAY two sends put the 68-byte header in a segment
    // of its own), the rest with send_all if the socket took only part of it
    static bool send_all2(int fd, const void * a, size_t na, const void * b, size_t nb) {
        iovec iov[2] = { { const_cast<void *>(a), na }, { const_cast<void *>(b), nb } };
        msghdr m = {};
        m.msg_iov = iov;
        m.msg_iovlen = 2;
        ssize_t r;
        do {
            r = sendmsg(fd, &m, MSG_NOSIGNAL);
        } while (r < 0 && errno == EINTR);
        if (r <= 0) {
            return false;
        }
        const size_t sent = (size_t) r;
        if (sent >= na + nb) {
            return true;
        }
        if (sent < na) {
            return send_all(fd, (const char *) a + sent, na - sent) && send_all(fd, b, nb);
        }
        return send_all(fd, (const char *) b + (sent - na), nb - (sent - na));
    }
    static bool send_all(int fd, const void * p, size_t n) {
        const char * c = (const char *) p;
        while (n) {
            const ssize_t r = send(fd, c, n, MSG_NOSIGNAL);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                return false; // includes the send timeout (EAGAIN): a server that stopped reading
            }
            c += r;
            n -= (size_t) r;
        }
        return true;
    }
#else
    bool start(const std::string & hp, int box, int nin, int nout) {
        GGML_UNUSED(hp); GGML_UNUSED(box); GGML_UNUSED(nin); GGML_UNUSED(nout);
        return false;
    }
    void shutdown() {}
    ~remote_client() { shutdown(); }
    slot * next_free() { return nullptr; }
    void post(slot * s) { GGML_UNUSED(s); }
    void set_single(slot * s, uint32_t magic, int32_t il, int k, const int32_t * gids) const { GGML_UNUSED(s); GGML_UNUSED(magic); GGML_UNUSED(il); GGML_UNUSED(k); GGML_UNUSED(gids); }
    void set_cols(slot * s, uint32_t magic, int32_t il, int k, int nt, const int32_t * gids, const int32_t * toks, const float * x) const {
        GGML_UNUSED(s); GGML_UNUSED(magic); GGML_UNUSED(il); GGML_UNUSED(k); GGML_UNUSED(nt); GGML_UNUSED(gids); GGML_UNUSED(toks); GGML_UNUSED(x);
    }
    void ring() {}
    bool abandon(slot * s) { GGML_UNUSED(s); return false; }
    int collect(slot * s, int k, bool wait, bool & done) { GGML_UNUSED(s); GGML_UNUSED(k); GGML_UNUSED(wait); done = false; return 0; }
#endif
};

} // namespace llama_moe_remote
