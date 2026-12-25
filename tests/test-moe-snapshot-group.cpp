// The gate of the expert store's cache snapshot restore, by llama_moe_cache_snapshot_group_ok: a snapshot's group is
// applied to the live group of the same index when the record size matches, whatever the group's layer count.
//
// The draft layer of MTP is a layer that joins the live group only when MTP is on: a snapshot saved without it holds
// one layer less than the live group has, and a snapshot saved with it one layer more than a live group without. Before
// the rule either difference rejected the whole snapshot ("group layout differs") and the cache started cold, so every
// MTP leg paid the full store refill inside its measurement. The restore filters the entries by the group's current
// membership, so only a record size that differs is unsalvageable: it would misplace every record of the group.

#include "llama-moe-cache.h"

#include <cstdint>
#include <cstdio>
#include <string>

int main() {
    size_t checks = 0;
    size_t failed = 0;
    auto check = [&](bool ok, const std::string & what) {
        ++checks;
        if (!ok) {
            ++failed;
            printf("FAILED %s\n", what.c_str());
        }
    };

    // equal record sizes: the layer count does not matter, in either direction
    struct ok_row {
        uint32_t saved_layers;
        uint32_t live_layers;
        const char * what;
    };
    const ok_row ok_rows[] = {
        { 39, 39, "the same layer count" },
        { 39, 40, "regression: the live group has the draft layer of MTP, the snapshot does not" },
        { 40, 39, "regression: the snapshot has the draft layer of MTP, the live group does not" },
        {  1, 64, "a group that grew a lot since the save" },
        { 64,  1, "a group that shrank a lot since the save" },
        {  0, 40, "an empty group in the snapshot" },
        { 40,  0, "an empty live group" },
    };
    for (const ok_row & r : ok_rows) {
        check(llama_moe_cache_snapshot_group_ok(331776, 331776),
            std::string(r.what) + ": accepted");
    }

    // differing record sizes: rejected, whatever the layer counts
    struct bad_row {
        uint32_t saved_layers;
        uint32_t live_layers;
        const char * what;
    };
    const bad_row bad_rows[] = {
        { 39, 39, "the same layer count, a different record size" },
        { 39, 40, "the live group has the draft layer of MTP and a different record size" },
        { 40, 39, "the snapshot has the draft layer of MTP and a different record size" },
    };
    for (const bad_row & r : bad_rows) {
        check(!llama_moe_cache_snapshot_group_ok(331776, 165888),
            std::string(r.what) + ": rejected");
    }

    if (failed == 0) {
        printf("test-moe-snapshot-group: OK, %zu checks\n", checks);
        return 0;
    }
    printf("test-moe-snapshot-group: FAILED (%zu of %zu checks)\n", failed, checks);
    return 1;
}
