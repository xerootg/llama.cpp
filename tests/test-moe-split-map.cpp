// Which maps the expert store's split GEMV has for a decode step: the gate of llama_moe_cache::get_split_map, as the
// pure function llama_moe_cache_split_map_kind (src/llama-moe-cache.h). The split itself needs a GPU that registers
// host banks and has no CPU path, and CI has no GPU: tests/test-moe-remote-tiers.cpp runs that part by hand on a CUDA
// host. The decision is pinned here, where CI runs it.
//
// One token, with the split on: kinds 1-5 (early, late, merge, the zero record's slot, the iota), and the remote kinds
// 6-9 (post map, input, rows, merge map) whenever boxes are configured, whatever LLAMA_EXPERT_STORE_REMOTE_COLS is.
// Several tokens (LLAMA_EXPERT_STORE_SPLIT_COLS=1, at least LLAMA_EXPERT_STORE_SPLIT_COLS_MIN, at most 8, and 8 experts
// used per token): kinds 1-5 with the misses read locally; kinds 7-9 (the batched tier) only when boxes are configured
// and LLAMA_EXPERT_STORE_REMOTE_COLS=1 as well; never kind 6.
//
// Two rows are regressions. The gate before those two fixes, as llama_moe_cache::get_split_map had it inline, is kept
// below as old_gate, and the table is run against it too: each regression row makes it disagree, no other row does.
//  - "boxes on, REMOTE_COLS unset, split columns on": before "moe-cache: boxes on no longer turn the N-token split
//    off", a step of several tokens had no map at all (kinds 1-5 included) whenever boxes were configured without
//    LLAMA_EXPERT_STORE_REMOTE_COLS, so it kept the single lookup.
//  - "boxes on, REMOTE_COLS=1, split columns on", at one token: before "moe-cache: the batched remote tier no longer
//    turns the single-token tier off", that flag turned the one-token remote kinds 6-9 off.
//
// Every row is checked for kinds -1 and 0..10; the table lists the kinds that have a map.

#include "../src/llama-moe-cache.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// the store's switches, in the order of the aggregate initializers below
struct switches {
    bool    split;          // the split GEMV is on
    bool    split_cols;     // LLAMA_EXPERT_STORE_SPLIT_COLS=1
    int64_t split_cols_min; // LLAMA_EXPERT_STORE_SPLIT_COLS_MIN
    int64_t n_expert_used;  // experts used per token
    bool    remote_on;      // boxes are configured (LLAMA_EXPERT_STORE_REMOTE_CONFIG)
    bool    remote_cols;    // LLAMA_EXPERT_STORE_REMOTE_COLS=1
};

static const switches SPLIT_ONLY    = { true,  false, 2, 8, false, false }; // the split, nothing else
static const switches COLS          = { true,  true,  2, 8, false, false }; // and the split columns
static const switches COLS_MIN3     = { true,  true,  3, 8, false, false };
static const switches COLS_MIN9     = { true,  true,  9, 8, false, false };
static const switches COLS_USED4    = { true,  true,  2, 4, false, false };
static const switches BOXES         = { true,  false, 2, 8, true,  false }; // boxes on, REMOTE_COLS unset
static const switches BOXES_COLS    = { true,  true,  2, 8, true,  false }; // boxes on, REMOTE_COLS unset
static const switches BOXES_COLS_RC = { true,  true,  2, 8, true,  true  }; // boxes on, REMOTE_COLS=1
static const switches BOXES_RC      = { true,  false, 2, 8, true,  true  }; // boxes on, REMOTE_COLS=1
static const switches RC_ONLY       = { true,  true,  2, 8, false, true  }; // REMOTE_COLS=1, no boxes
static const switches NO_SPLIT      = { false, true,  2, 8, true,  true  }; // the split off, all the rest on

struct step {
    int64_t     n_tokens;
    const char * kinds; // the kinds that have a map, as digits; "" for none
};

struct row {
    const char *     name;
    switches         s;
    std::vector<step> steps;
    bool             regression; // the gate before the two fixes disagrees on this row
};

// The gate of llama_moe_cache::get_split_map before llama_moe_cache_split_map_kind existed: its condition, and which
// kinds it handed out. With the batched tier on (boxes, REMOTE_COLS and the columns' split) a step of several tokens
// had no map unless the columns' split was on with it; a step of one token had no remote kind then; and boxes on
// turned the columns' split off unless the batched tier was on.
static bool old_gate(const switches & s, int64_t n_tokens, int kind) {
    const bool rcols = s.remote_on && s.remote_cols && s.split_cols;
    if (!s.split || n_tokens < 1 ||
        (n_tokens != 1 && (!s.split_cols || n_tokens < s.split_cols_min || n_tokens > 8 || s.n_expert_used != 8 || (s.remote_on && !rcols)))) {
        return false;
    }
    if (kind < 1 || kind > 9) {
        return false;
    }
    if (n_tokens > 1) {
        return kind <= 5 || (rcols && kind >= 7); // never kind 6
    }
    return kind <= 5 || (s.remote_on && !rcols);
}

static bool has_kind(const char * kinds, int kind) {
    for (; *kinds != 0; ++kinds) {
        if (*kinds - '0' == kind) {
            return true;
        }
    }
    return false;
}

int main() {
    const std::vector<row> rows = {
        { "no boxes, split columns off: one token takes the split, several tokens do not", SPLIT_ONLY,
            { { -1, "" }, { 0, "" }, { 1, "12345" }, { 2, "" }, { 4, "" }, { 8, "" } }, false },
        { "the split off, boxes and both column flags on: no map at all", NO_SPLIT,
            { { 1, "" }, { 2, "" }, { 8, "" } }, false },
        { "no boxes, split columns on, minimum 2", COLS,
            { { 0, "" }, { 1, "12345" }, { 2, "12345" }, { 3, "12345" }, { 8, "12345" }, { 9, "" } }, false },
        { "no boxes, split columns on, minimum 3: below it, at it, at 8", COLS_MIN3,
            { { 1, "12345" }, { 2, "" }, { 3, "12345" }, { 8, "12345" } }, false },
        { "no boxes, split columns on, minimum past 8: no step of several tokens", COLS_MIN9,
            { { 1, "12345" }, { 2, "" }, { 8, "" } }, false },
        { "no boxes, split columns on, 4 experts used: one token only", COLS_USED4,
            { { 1, "12345" }, { 2, "" }, { 4, "" }, { 8, "" } }, false },
        { "boxes on, REMOTE_COLS unset, split columns off: the one-token remote kinds", BOXES,
            { { 1, "123456789" }, { 2, "" }, { 8, "" } }, false },
        { "boxes on, REMOTE_COLS unset, split columns on: several tokens take the split (regression)", BOXES_COLS,
            { { 1, "123456789" }, { 2, "12345" }, { 4, "12345" }, { 8, "12345" } }, true },
        { "boxes on, REMOTE_COLS=1, split columns on: both tiers (regression at one token)", BOXES_COLS_RC,
            { { 1, "123456789" }, { 2, "12345789" }, { 4, "12345789" }, { 8, "12345789" } }, true },
        { "boxes on, REMOTE_COLS=1, split columns off: the one-token tier only", BOXES_RC,
            { { 1, "123456789" }, { 2, "" }, { 8, "" } }, false },
        { "REMOTE_COLS=1 without boxes, split columns on: the flag alone changes nothing", RC_ONLY,
            { { 1, "12345" }, { 2, "12345" }, { 8, "12345" } }, false },
    };

    int failures = 0;
    int regressions = 0;      // the rows marked regression
    int old_disagreements = 0; // answers on which the gate before the fixes differs from the table
    for (const row & r : rows) {
        regressions += r.regression;
    }
    for (const row & r : rows) {
        int bad = 0;
        int old_bad = 0; // where the gate before the two fixes gives another answer
        std::string lines;
        for (const step & c : r.steps) {
            for (int kind = -1; kind <= 10; ++kind) {
                const bool have = llama_moe_cache_split_map_kind(r.s.split, c.n_tokens, kind, r.s.split_cols,
                                                                 r.s.split_cols_min, r.s.n_expert_used, r.s.remote_on,
                                                                 r.s.remote_cols);
                const bool want = has_kind(c.kinds, kind);
                if (have != want) {
                    bad++;
                    lines += "    " + std::to_string(c.n_tokens) + " token(s), kind " + std::to_string(kind) + ": want " +
                        (want ? "a map" : "no map") + ", got " + (have ? "a map" : "no map") + "\n";
                }
                if (old_gate(r.s, c.n_tokens, kind) != want) {
                    old_bad++;
                    lines += "    the old gate: " + std::to_string(c.n_tokens) + " token(s), kind " + std::to_string(kind) + "\n";
                }
            }
        }
        // the old gate fails exactly the two regression rows
        if ((old_bad > 0) != r.regression) {
            bad++;
            lines += "    the gate before the fixes " + std::string(r.regression ? "agrees with the table" : "disagrees with the table") + "\n";
        }
        old_disagreements += old_bad;
        printf("%s %s%s\n", bad == 0 ? "ok  " : "FAIL", r.name, old_bad > 0 ? " (the old gate fails it)" : "");
        for (const step & c : r.steps) {
            printf("       %2lld token(s): kinds %s\n", (long long) c.n_tokens, c.kinds[0] ? c.kinds : "none");
        }
        if (bad != 0) {
            fputs(lines.c_str(), stdout);
            failures++;
        }
    }

    if (failures != 0) {
        printf("test-moe-split-map: FAILED (%d of %zu rows)\n", failures, rows.size());
        return 1;
    }
    printf("test-moe-split-map: OK, %zu rows; the gate before the fixes fails the %d regression rows, on %d answers\n", rows.size(), regressions, old_disagreements);
    return 0;
}
