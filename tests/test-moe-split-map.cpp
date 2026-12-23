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
// the passes of several tokens only, REMOTE_MULTI=1 keeps the single-token tier for the passes of one token. They
// are not set together (the constructor refuses them: llama_moe_cache_remote_vars_ok below).
//
// The same file pins four other rules of the store, each a pure function in src/llama-moe-cache.h:
// - llama_moe_cache_rmerge_rows: the rows of the remote tiers' merge map. It is by remote row, and the batched tier's
//   rows in all can exceed the experts of a layer (two boxes of 32 rows for 32 experts); the map used to have a row
//   per expert only, so those rows were written past its end. The row marked regression fails on that old size.
// - llama_moe_cache_rrows: the rows of the remote rows buffer. With REMOTE_MULTI=1 the single-token tier writes up to
//   its cap of 8 rows into it, next to the batched tier's rows per box in all, which is 4 for one box without a rows
//   field. The buffer used to be sized for the batched tier alone, so those writes went past its end. The row marked
//   regression fails on that old size.
// - llama_moe_cache_remote_vars_ok: REMOTE_COLS=1 and REMOTE_MULTI=1 together are refused.
// - llama_moe_cache_single_rows: the single-token tier's cap, computed once per store. It used to be derived per
//   layer from the rows buffer's count of the layer before, which the batched tier raises: with REMOTE_MULTI=1, three
//   boxes of the default rows and a model that uses more than 8 experts, the second layer's cap was 12. The row
//   marked regression shows it (old_cap_after_layers below is that derivation).

// Every row is checked for kinds -1 and 0..10; the table lists the kinds that have a map.

#include "../src/llama-moe-cache.h"

#include <algorithm>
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
// the columns' split. (REMOTE_COLS and REMOTE_MULTI are never set together: the constructor refuses that.)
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

// The single-token tier's cap as the store derived it before, per layer: the rows buffer's count of the layer before,
// capped at the experts used, or the environment's value; then the batched tier, when on, raises the buffer to the
// larger of that cap and its own rows. The tiers ran with the last layer's. batched_rows: 0, the batched tier is off.
static int64_t old_cap_after_layers(bool rows_set, int64_t rows, int64_t n_expert_used, int64_t batched_rows, int layers) {
    int64_t buffer = 8;
    int64_t cap = 8;
    for (int l = 0; l < layers; ++l) {
        cap = rows_set ? std::min(std::max((int64_t) 1, rows), std::min(n_expert_used, (int64_t) 16)) : std::min(buffer, n_expert_used);
        if (batched_rows > 0) {
            buffer = std::max(batched_rows, cap);
        }
    }
    return cap;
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

    // the rows of the remote rows buffer: the batched tier's rows in all, the single-token tier's cap
    struct buf_row {
        int64_t     batched_rows;
        int64_t     single_rows;
        int64_t     rows;
        const char * what;
    };
    const std::vector<buf_row> buf_rows = {
        { 0,  0,  0,  "no remote tier" },
        { 0,  8,  8,  "no batched tier: the single-token tier's cap" },
        { 12, 0,  12, "the batched tier alone (REMOTE_COLS=1 turns the single-token tier off)" },
        { 8,  8,  8,  "REMOTE_MULTI=1, one box of 8 rows: equal" },
        { 64, 8,  64, "REMOTE_MULTI=1, two boxes of 32 rows: the batched tier's" },
        { 32, 4,  32, "REMOTE_MULTI=1, a box of 32 rows and REMOTE_ROWS=4" },
        { 4,  8,  8,  "regression: REMOTE_MULTI=1, one box without a rows field (4 rows) next to a cap of 8" },
    };
    int buf_failures = 0;
    for (const buf_row & r : buf_rows) {
        const int64_t have = llama_moe_cache_rrows(r.batched_rows, r.single_rows);
        const bool ok = have == r.rows && have >= r.batched_rows && have >= r.single_rows;
        printf("%s rows buffer, %s: %lld\n", ok ? "ok  " : "FAIL", r.what, (long long) have);
        if (!ok) {
            buf_failures++;
        }
        if (strstr(r.what, "regression") != nullptr) {
            // the old size, the batched tier's rows alone, is short of the single-token tier's: a row where both fit proves nothing
            if (r.batched_rows >= r.single_rows) {
                buf_failures++;
                printf("    FAILED the regression row holds with the old size\n");
            }
        }
    }
    failures += buf_failures;

    // the two variables of the batched tier are not set at the same time
    struct vars_row {
        bool        remote_cols;
        bool        remote_multi;
        bool        ok;
        const char * what;
    };
    const std::vector<vars_row> vars_rows = {
        { false, false, true,  "neither" },
        { true,  false, true,  "REMOTE_COLS=1 alone" },
        { false, true,  true,  "REMOTE_MULTI=1 alone" },
        { true,  true,  false, "both: refused" },
    };
    int vars_failures = 0;
    for (const vars_row & r : vars_rows) {
        const bool ok = llama_moe_cache_remote_vars_ok(r.remote_cols, r.remote_multi) == r.ok;
        printf("%s variables, %s: %s\n", ok ? "ok  " : "FAIL", r.what, r.ok ? "allowed" : "refused");
        if (!ok) {
            vars_failures++;
        }
    }
    failures += vars_failures;

    // the single-token tier's cap, with the rows buffer it writes into (16: the wire's most rows in a request);
    // batched_rows: the batched tier's rows per box in all (0: the tier is off)
    struct cap_row {
        bool        rows_set;
        int64_t     rows;
        int64_t     n_expert_used;
        int64_t     batched_rows;
        int64_t     cap;
        const char * what;
    };
    const std::vector<cap_row> cap_rows = {
        { false, 0,  8,  0,  8,  "REMOTE_ROWS unset, 8 experts used: 8" },
        { false, 0,  4,  0,  4,  "REMOTE_ROWS unset, 4 experts used: the experts used" },
        { false, 0, 32,  0,  8,  "REMOTE_ROWS unset, 32 experts used: 8" },
        { true,  4, 32,  0,  4,  "REMOTE_ROWS=4: 4" },
        { true,  12, 10, 0,  10, "REMOTE_ROWS=12, 10 experts used: the experts used" },
        { true,  64, 64,  0,  16, "REMOTE_ROWS=64: the wire's most, 16" },
        { true,  0, 32,  0,  1,  "REMOTE_ROWS=0: one row at least" },
        { true,  -3, 32,  0,  1,  "REMOTE_ROWS=-3: one row at least" },
        { false, 0, 32,  12, 8,  "regression: REMOTE_MULTI=1, three boxes of the default rows (12 rows in all), 32 experts used: the cap stays 8" },
        { false, 0, 32,  4,  8,  "REMOTE_MULTI=1, one box of the default rows, 32 experts used: 8, and the buffer holds it" },
    };
    int cap_failures = 0;
    for (const cap_row & r : cap_rows) {
        const int64_t have   = llama_moe_cache_single_rows(r.rows_set, r.rows, r.n_expert_used, 16);
        const int64_t buffer = r.batched_rows > 0 ? llama_moe_cache_rrows(r.batched_rows, have) : have;
        const bool ok = have == r.cap && buffer >= have && buffer >= r.batched_rows;
        printf("%s single-token cap, %s: %lld (rows buffer %lld)\n", ok ? "ok  " : "FAIL", r.what, (long long) have, (long long) buffer);
        if (!ok) {
            cap_failures++;
        }
        if (strstr(r.what, "regression") != nullptr) {
            // the cap as it was derived per layer before: the layers of a store make it drift, and the tiers ran with the last's
            const int64_t old3 = old_cap_after_layers(r.rows_set, r.rows, r.n_expert_used, r.batched_rows, 3);
            const int64_t old8 = old_cap_after_layers(r.rows_set, r.rows, r.n_expert_used, r.batched_rows, 8);
            const bool held = old3 != r.cap || old8 != r.cap;
            if (!held) {
                cap_failures++;
                printf("    FAILED the regression row holds with the per-layer derivation (%lld after 3 layers, %lld after 8)\n",
                    (long long) old3, (long long) old8);
            }
        }
    }
    failures += cap_failures;

    if (failures != 0) {
        printf("test-moe-split-map: FAILED (%d of %zu rows: %d merge map rows, %d rows buffer rows, %d variable rows, %d cap rows)\n", failures,
            rows.size() + map_rows.size() + buf_rows.size() + vars_rows.size() + cap_rows.size(), map_failures, buf_failures, vars_failures, cap_failures);
        return 1;
    }
    printf("test-moe-split-map: OK, %zu gate rows, %zu merge map rows, %zu rows buffer rows, %zu variable rows and %zu cap rows; the gate before the fix fails the %d regression row%s, on %d answers\n",
        rows.size(), map_rows.size(), buf_rows.size(), vars_rows.size(), cap_rows.size(), regressions, regressions == 1 ? "" : "s", old_disagreements);
    return 0;
}
