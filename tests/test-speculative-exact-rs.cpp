// Recurrent snapshot planes for exact speculation (LLAMA_SPEC_EXACT=1).
//
// Exact speculation rolls a rejected draft back with the recurrent snapshots only (a checkpoint restore would change
// how the next batch is cut). So the target context needs one snapshot plane per draft token it can verify in one
// step, whatever drafted it: the MTP head or an n-gram drafter. The step verifies at most n_cols - 1 draft tokens, so
// more planes than that are memory taken from the expert cache for nothing.

#include "common.h"
#include "speculative.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static int n_fail = 0;

static void check(const char * what, int32_t got, int32_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %d, want %d\n", what, got, want);
        n_fail++;
    } else {
        fprintf(stderr, "ok   %s: %d\n", what, got);
    }
}

static common_params_speculative spec_of(std::initializer_list<common_speculative_type> types) {
    common_params_speculative spec;
    spec.types = types;
    return spec;
}

int main() {
    // no speculation: no planes
    check("none", common_speculative_exact_n_rs_seq(spec_of({ COMMON_SPECULATIVE_TYPE_NONE }), 4), 0);

    // MTP alone: the draft length, capped by the columns of a step
    {
        auto spec = spec_of({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
        spec.draft.n_max = 3;
        check("mtp n_max 3, 4 cols", common_speculative_exact_n_rs_seq(spec, 4), 3);
        check("mtp n_max 3, 8 cols", common_speculative_exact_n_rs_seq(spec, 8), 3);
        spec.draft.n_max = 16;
        check("mtp n_max 16, 4 cols", common_speculative_exact_n_rs_seq(spec, 4), 3);
    }

    // an n-gram drafter alone needs planes too (upstream gives it none: a recurrent model then falls back to
    // checkpoints, which exact speculation refuses)
    {
        auto spec = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K });
        spec.ngram_map_k.size_m = 48;
        check("ngram-map-k m 48, 4 cols", common_speculative_exact_n_rs_seq(spec, 4), 3);
        spec.ngram_map_k.size_m = 2;
        check("ngram-map-k m 2, 8 cols", common_speculative_exact_n_rs_seq(spec, 8), 2);
    }
    {
        auto spec = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MOD });
        check("ngram-mod default, 8 cols", common_speculative_exact_n_rs_seq(spec, 8), 7);
    }

    // n-gram first, MTP when the n-gram drafter has nothing: the longer of the two, capped
    {
        auto spec = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
        spec.draft.n_max        = 2;
        spec.ngram_map_k.size_m = 5;
        check("ngram m 5 + mtp 2, 8 cols", common_speculative_exact_n_rs_seq(spec, 8), 5);
        check("ngram m 5 + mtp 2, 4 cols", common_speculative_exact_n_rs_seq(spec, 4), 3);
    }

    // one column per step leaves no room for a draft
    {
        auto spec = spec_of({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
        spec.draft.n_max = 3;
        check("mtp, 1 col", common_speculative_exact_n_rs_seq(spec, 1), 0);
    }

    // the override reaches the context parameters
    {
        auto spec = spec_of({ COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K });
        check("need_n_rs_seq ngram, no override", (int32_t) spec.need_n_rs_seq(), 0);
        spec.n_rs_seq_override = common_speculative_exact_n_rs_seq(spec, 4);
        check("need_n_rs_seq ngram, override", (int32_t) spec.need_n_rs_seq(), 3);

        auto mtp = spec_of({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP });
        mtp.draft.n_max = 3;
        check("need_n_rs_seq mtp, no override", (int32_t) mtp.need_n_rs_seq(), 3);
    }

    if (n_fail > 0) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
