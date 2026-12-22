// Which maps the expert store's split GEMV has for a decode step: the gate of llama_moe_cache::get_split_map, as the
// pure function llama_moe_cache_split_map_kind (src/llama-moe-cache.h). The split itself needs a GPU that registers
// host banks and has no CPU path, and CI has no GPU: tests/test-moe-remote-tiers.cpp runs that part by hand on a CUDA
// host. The decision is pinned here, where CI runs it.
//
// One token, with the split on: kinds 1-5 (early, late, merge, the zero record's slot, the iota), and the remote kinds
// 6-9 (post map, input, rows, merge map) whenever boxes are configured and LLAMA_EXPERT_STORE_REMOTE_COLS=1 is unset:
// that variable is the older form of the batched tier and turns the single-token tier off.
// Several tokens (LLAMA_EXPERT_STORE_SPLIT_COLS=1, at least LLAMA_EXPERT_STORE_SPLIT_COLS_MIN, at most 8, and 8 experts
// used per token): kinds 1-5 with the misses read locally, boxes configured or not; kinds 7-9 (the batched tier) only
// when boxes are configured and one of LLAMA_EXPERT_STORE_REMOTE_COLS=1 and LLAMA_EXPERT_STORE_REMOTE_MULTI=1 is set
// as well; never kind 6.
//
// One row is a regression. The gate before that fix, as llama_moe_cache::get_split_map had it inline, is kept below as
// old_gate, and the table is run against it too: the regression row makes it disagree, no other row does.
//  - "boxes on, neither variable, split columns on": before "moe-cache: boxes on no longer turn the N-token split
//    off", a step of several tokens had no map at all (kinds 1-5 included) whenever boxes were configured without
//    the batched tier, so it kept the single lookup.
//
// The rows with boxes and the split columns pin what the two variables mean, for both tiers: REMOTE_COLS=1 serves
// the passes of several tokens only, REMOTE_MULTI=1 keeps the single-token tier for the passes of one token. Set
// together, which docs/moe-cache.md rules out, the answer is the first variable's.
//
// The same file pins one other rule of the store's maps, a pure function in src/llama-moe-cache.h:
// - llama_moe_cache_rmerge_rows: the rows of the remote tiers' merge map. It is by remote row, and the batched tier's
//   rows in all can exceed the experts of a layer (two boxes of 32 rows for 32 experts); the map used to have a row
//   per expert only, so those rows were written past its end. The row marked regression fails on that old size.

// Every row is checked for kinds -1 and 0..10; the table lists the kinds that have a map.

#include "../src/llama-moe-cache.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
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
    bool    remote_multi;   // LLAMA_EXPERT_STORE_REMOTE_MULTI=1
};

static const switches SPLIT_ONLY       = { true,  false, 2, 8, false, false, false }; // the split, nothing else
static const switches COLS             = { true,  true,  2, 8, false, false, false }; // and the split columns
static const switches COLS_MIN3        = { true,  true,  3, 8, false, false, false };
static const switches COLS_MIN9        = { true,  true,  9, 8, false, false, false };
static const switches COLS_USED4       = { true,  true,  2, 4, false, false, false };
static const switches BOXES            = { true,  false, 2, 8, true,  false, false }; // boxes on, neither variable
static const switches BOXES_COLS       = { true,  true,  2, 8, true,  false, false }; // boxes on, neither variable
static const switches BOXES_COLS_RM    = { true,  true,  2, 8, true,  false, true  }; // boxes on, REMOTE_MULTI=1
static const switches BOXES_COLS_RC    = { true,  true,  2, 8, true,  true,  false }; // boxes on, REMOTE_COLS=1
static const switches BOXES_COLS_BOTH  = { true,  true,  2, 8, true,  true,  true  }; // boxes on, both variables
static const switches BOXES_RC         = { true,  false, 2, 8, true,  true,  false }; // boxes on, REMOTE_COLS=1
static const switches BOXES_RM         = { true,  false, 2, 8, true,  false, true  }; // boxes on, REMOTE_MULTI=1
static const switches BOXES_COLS_USED4 = { true,  true,  2, 4, true,  false, false }; // boxes on, neither variable, 4 experts used
static const switches RC_ONLY          = { true,  true,  2, 8, false, true,  false }; // REMOTE_COLS=1, no boxes
static const switches RM_ONLY          = { true,  true,  2, 8, false, false, true  }; // REMOTE_MULTI=1, no boxes
static const switches NO_SPLIT         = { false, true,  2, 8, true,  true,  true  }; // the split off, all the rest on

struct step {
    int64_t     n_tokens;
    const char * kinds; // the kinds that have a map, as digits; "" for none
};

struct row {
    const char *     name;
    switches         s;
    std::vector<step> steps;
    bool             regression; // the gate before the fix disagrees on this row
};

// The gate of llama_moe_cache::get_split_map before llama_moe_cache_split_map_kind existed: its condition, and which
// kinds it handed out. Boxes on turned the split of a step of several tokens off unless the batched tier was on with
// the columns' split.
static bool old_gate(const switches & s, int64_t n_tokens, int kind) {
    const bool rcols = s.remote_on && s.split_cols && (s.remote_cols || s.remote_multi);
    const bool single_remote = s.remote_on && !s.remote_cols;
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
    if (s.remote_cols && kind >= 6) {
        return false;
    }
    return kind <= 5 || single_remote;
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
        { "the split off, boxes, the split columns and both remote variables on: no map at all", NO_SPLIT,
            { { 1, "" }, { 2, "" }, { 8, "" } }, false },
        { "no boxes, split columns on, minimum 2", COLS,
            { { 0, "" }, { 1, "12345" }, { 2, "12345" }, { 3, "12345" }, { 8, "12345" }, { 9, "" } }, false },
        { "no boxes, split columns on, minimum 3: below it, at it, at 8", COLS_MIN3,
            { { 1, "12345" }, { 2, "" }, { 3, "12345" }, { 8, "12345" } }, false },
        { "no boxes, split columns on, minimum past 8: no step of several tokens", COLS_MIN9,
            { { 1, "12345" }, { 2, "" }, { 8, "" } }, false },
        { "no boxes, split columns on, 4 experts used: one token only", COLS_USED4,
            { { 1, "12345" }, { 2, "" }, { 4, "" }, { 8, "" } }, false },
        { "boxes on, neither variable, split columns off: the one-token remote kinds", BOXES,
            { { 1, "123456789" }, { 2, "" }, { 8, "" } }, false },
        { "boxes on, neither variable, split columns on: several tokens take the split (regression)", BOXES_COLS,
            { { 1, "123456789" }, { 2, "12345" }, { 4, "12345" }, { 8, "12345" } }, true },
        { "boxes on, neither variable, 4 experts used: several tokens take no map (the columns' path takes 8), one token the remote kinds", BOXES_COLS_USED4,
            { { 1, "123456789" }, { 2, "" }, { 4, "" } }, false },
        { "boxes on, REMOTE_MULTI=1, split columns on: both tiers", BOXES_COLS_RM,
            { { 1, "123456789" }, { 2, "12345789" }, { 4, "12345789" }, { 8, "12345789" } }, false },
        { "boxes on, REMOTE_COLS=1, split columns on: the batched tier only, the one-token passes local", BOXES_COLS_RC,
            { { 1, "12345" }, { 2, "12345789" }, { 4, "12345789" }, { 8, "12345789" } }, false },
        { "boxes on, REMOTE_COLS=1 and REMOTE_MULTI=1 together (docs/moe-cache.md: not at the same time): as REMOTE_COLS=1 alone", BOXES_COLS_BOTH,
            { { 1, "12345" }, { 2, "12345789" }, { 8, "12345789" } }, false },
        { "boxes on, REMOTE_COLS=1, split columns off: no remote kind", BOXES_RC,
            { { 1, "12345" }, { 2, "" }, { 8, "" } }, false },
        { "boxes on, REMOTE_MULTI=1, split columns off: the one-token remote kinds", BOXES_RM,
            { { 1, "123456789" }, { 2, "" }, { 8, "" } }, false },
        { "REMOTE_COLS=1 without boxes, split columns on: the flag alone changes nothing", RC_ONLY,
            { { 1, "12345" }, { 2, "12345" }, { 8, "12345" } }, false },
        { "REMOTE_MULTI=1 without boxes, split columns on: the flag alone changes nothing", RM_ONLY,
            { { 1, "12345" }, { 2, "12345" }, { 8, "12345" } }, false },
    };

    int failures = 0;
    int regressions = 0;       // the rows marked regression
    int old_disagreements = 0; // answers on which the gate before the fix differs from the table
    for (const row & r : rows) {
        regressions += r.regression;
    }
    for (const row & r : rows) {
        int bad = 0;
        int old_bad = 0; // where the gate before the fix gives another answer
        std::string lines;
        for (const step & c : r.steps) {
            for (int kind = -1; kind <= 10; ++kind) {
                const bool have = llama_moe_cache_split_map_kind(r.s.split, c.n_tokens, kind, r.s.split_cols,
                                                                  r.s.split_cols_min, r.s.n_expert_used, r.s.remote_on,
                                                                  r.s.remote_cols, r.s.remote_multi);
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
        // the old gate fails exactly the regression row
        if ((old_bad > 0) != r.regression) {
            bad++;
            lines += "    the gate before the fix " + std::string(r.regression ? "agrees with the table" : "disagrees with the table") + "\n";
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

    // the rows of the remote tiers' merge map
    struct map_row {
        int64_t     n_expert;
        int64_t     remote_rows_max;
        int64_t     rows;
        const char * what;
    };
    const std::vector<map_row> map_rows = {
        { 32, 0,  32, "no remote tier: the experts of the layer" },
        { 32, 8,  32, "the single-token tier, 8 used experts: the experts of the layer" },
        { 8,  12, 12, "the batched tier, 12 rows for 8 experts" },
        { 32, 64, 64, "regression: the batched tier, two boxes of 32 rows for 32 experts" },
        { 32, 40, 40, "the batched tier, 40 rows for 32 experts" },
        { 1,  1,  1,  "one expert, one row" },
    };
    int map_failures = 0;
    for (const map_row & r : map_rows) {
        const int64_t have = llama_moe_cache_rmerge_rows(r.n_expert, r.remote_rows_max);
        const bool ok = have == r.rows && have >= r.n_expert && have >= r.remote_rows_max;
        printf("%s merge map rows, %s: %lld\n", ok ? "ok  " : "FAIL", r.what, (long long) have);
        if (!ok) {
            map_failures++;
        }
        if (strstr(r.what, "regression") != nullptr) {
            // the old size, a row per expert, is short of this tier's rows: a row whose tier fits it proves nothing
            if (r.n_expert >= r.remote_rows_max) {
                map_failures++;
                printf("    FAILED the regression row holds with the old size\n");
            }
        }
    }
    failures += map_failures;

    if (failures != 0) {
        printf("test-moe-split-map: FAILED (%d of %zu rows and %d merge map rows)\n", failures, rows.size() + map_rows.size(), map_failures);
        return 1;
    }
    printf("test-moe-split-map: OK, %zu gate rows and %zu merge map rows; the gate before the fix fails the %d regression row%s, on %d answers\n",
        rows.size(), map_rows.size(), regressions, regressions == 1 ? "" : "s", old_disagreements);
    return 0;
}
