// The two decisions of the expert store's cache snapshot restore. llama_moe_cache_snapshot_group_ok: a snapshot's
// group is applied to the live group of the same index when the record size matches, whatever the group's layer count.
// llama_moe_cache_snapshot_entry_ok: an entry is kept only when its layer is in that live group now.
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
#include <vector>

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

    // the group gate: only the record size decides
    check(llama_moe_cache_snapshot_group_ok(331776, 331776), "equal record sizes: accepted");
    check(!llama_moe_cache_snapshot_group_ok(331776, 165888), "a different record size: rejected");

    // the entry filter, on a model of 46 layers and 288 experts. Group 0 holds layers 0..38; layer 45 is the draft
    // layer of MTP, which is in group 0 only when MTP is on; layers 39..44 are group 1.
    const uint32_t n_expert = 288;
    auto membership = [](bool mtp) {
        std::vector<int32_t> ig(46, 1);
        for (int il = 0; il < 39; ++il) {
            ig[il] = 0;
        }
        ig[45] = mtp ? 0 : -1;
        return ig;
    };
    auto key = [&](int32_t il, int32_t ex) { return il * (int32_t) n_expert + ex; };
    const std::vector<int32_t> plain = membership(false);
    const std::vector<int32_t> mtp   = membership(true);

    // regression: a snapshot saved without the draft layer (39 layers in group 0), restored where the group has 40.
    // Every entry of the 39 layers is kept; the draft layer has no entries and starts cold.
    for (int32_t il : { 0, 7, 38 }) {
        check(llama_moe_cache_snapshot_entry_ok(key(il, 0), n_expert, mtp, 0) &&
              llama_moe_cache_snapshot_entry_ok(key(il, 287), n_expert, mtp, 0),
            "saved without MTP, restored with: layer " + std::to_string(il) + " is kept");
    }

    // regression: a snapshot saved with the draft layer, restored where it is in no group: its entries are dropped,
    // the others are kept
    check(llama_moe_cache_snapshot_entry_ok(key(45, 3), n_expert, mtp, 0), "saved with MTP, restored with: the draft layer is kept");
    check(!llama_moe_cache_snapshot_entry_ok(key(45, 3), n_expert, plain, 0), "saved with MTP, restored without: the draft layer is dropped");
    check(llama_moe_cache_snapshot_entry_ok(key(38, 3), n_expert, plain, 0), "saved with MTP, restored without: layer 38 is kept");

    // an entry never crosses groups, and a key outside the model is dropped
    check(!llama_moe_cache_snapshot_entry_ok(key(40, 3), n_expert, mtp, 0), "a layer of group 1 is not restored into group 0");
    check(llama_moe_cache_snapshot_entry_ok(key(40, 3), n_expert, mtp, 1), "a layer of group 1 is restored into group 1");
    check(!llama_moe_cache_snapshot_entry_ok(-1, n_expert, mtp, 0), "a negative key is dropped");
    check(!llama_moe_cache_snapshot_entry_ok(key(46, 0), n_expert, mtp, 0), "a key one past the last layer is dropped");
    check(!llama_moe_cache_snapshot_entry_ok(INT32_MAX, n_expert, mtp, 0), "the largest key is dropped");
    check(!llama_moe_cache_snapshot_entry_ok(key(0, 0), 0, mtp, 0), "no experts: dropped, no division by zero");
    check(!llama_moe_cache_snapshot_entry_ok(key(45, 3), n_expert, plain, -1), "group -1 matches no layer, not even one without a group");

    if (failed == 0) {
        printf("test-moe-snapshot-group: OK, %zu checks\n", checks);
        return 0;
    }
    printf("test-moe-snapshot-group: FAILED (%zu of %zu checks)\n", failed, checks);
    return 1;
}
