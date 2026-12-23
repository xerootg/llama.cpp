// The remote expert boxes of the expert store (src/llama-moe-remote.h): the box config file, the set files, the
// choice of a box among mirrors, and the network client's fallback against fake boxes run as separate processes.
//
// The fallback checks drive the client the way the cache's single-token tier does (set_single, post, collect, the
// NaN-row refusal) and compute every row that did not arrive locally. The rows of the fake box and the local rows come
// from the same function, so the digest of all rows must equal the local-only digest whatever the box does: up,
// down from the start, killed in the middle of a request, restarted on the same address, slower than its deadline,
// streaming a partial reply, or answering NaN for experts it does not hold.

#include "../src/llama-moe-remote.h"
#include "llama.h"

#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/wait.h>
#endif

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); fflush(stderr); abort(); } } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// config, sets, picker

static void test_config_parse() {
    printf("config: parse\n");
    std::vector<llama_moe_remote_box_cfg> b;
    std::string err;

    // three boxes of different sizes, defaults anywhere in the file, comments, a host name
    const std::string ok =
        "# boxes\n"
        "box name=box-a addr=box-a.example:1234 set=/sets/a.set\n"
        "\n"
        "box addr=box-b.example:1234 set=/sets/b.set weight=1 rows=4   # trailing comment\n"
        "box name=box-c addr=box-c.example:1235 set=/sets/c.set weight=3 rows=8 deadline_us=4000 cpu=5 stale_ms=500 trip=4 trip_ms=100 spin_us=0\n"
        "defaults deadline_us=2500 trip=6\n";
    CHECK(llama_moe_remote_parse_config(ok, b, err));
    CHECK(b.size() == 3);
    CHECK(b[0].name == "box-a" && b[0].addr == "box-a.example:1234" && b[0].set == "/sets/a.set");
    CHECK(b[0].deadline_us == 2500 && b[0].trip == 6 && b[0].rows == 0 && b[0].weight == 1 && b[0].cpu == -1);
    CHECK(b[0].stale_ms == 1000 && b[0].trip_ms == 2000 && b[0].spin_us == 300);
    CHECK(b[1].name == "box1" && b[1].addr == "box-b.example:1234" && b[1].rows == 4);
    CHECK(b[2].weight == 3 && b[2].rows == 8 && b[2].deadline_us == 4000 && b[2].cpu == 5);
    CHECK(b[2].stale_ms == 500 && b[2].trip == 4 && b[2].trip_ms == 100 && b[2].spin_us == 0);

    // without defaults: the built-in ones
    CHECK(llama_moe_remote_parse_config("box addr=127.0.0.1:1 set=x\n", b, err));
    CHECK(b.size() == 1 && b[0].deadline_us == 3000 && b[0].trip == 8 && b[0].name == "box0");

    // 64 boxes are fine, 65 are not
    std::string many;
    for (int i = 0; i < 65; ++i) {
        many += "box addr=127.0.0.1:" + std::to_string(1000 + i) + " set=s" + std::to_string(i) + "\n";
        if (i == 63) {
            CHECK(llama_moe_remote_parse_config(many, b, err));
            CHECK(b.size() == 64);
        }
    }
    CHECK(!llama_moe_remote_parse_config(many, b, err));
    CHECK(err.find("64") != std::string::npos);
    CHECK(b.empty());

    const char * bad[] = {
        "",                                                         // no boxes
        "# only a comment\n",
        "defaults deadline_us=1\n",
        "boxx addr=127.0.0.1:1 set=x\n",                            // unknown line kind
        "box addr=127.0.0.1:1\n",                                   // no set
        "box set=x\n",                                              // no addr
        "box addr=127.0.0.1 set=x\n",                               // no port
        "box addr=:1 set=x\n",                                      // no host
        "box addr=127.0.0.1:0 set=x\n",                             // port 0
        "box addr=127.0.0.1:65536 set=x\n",                         // port too big
        "box addr=127.0.0.1:12a set=x\n",                           // port not a number
        "box addr=127.0.0.1:1 set=x weight=0\n",                    // weight out of range
        "box addr=127.0.0.1:1 set=x rows=33\n",                     // rows out of range
        "box addr=127.0.0.1:1 set=x deadline_us=-1\n",
        "box addr=127.0.0.1:1 set=x deadline_us=12x\n",
        "box addr=127.0.0.1:1 set=x stale_ms=10\n",
        "box addr=127.0.0.1:1 set=x colour=blue\n",                 // unknown field
        "box addr=127.0.0.1:1 set=x weight\n",                      // not key=value
        "box addr=127.0.0.1:1 set=x weight=\n",
        "defaults addr=127.0.0.1:1\nbox addr=127.0.0.1:2 set=x\n",  // per-box field in defaults
        "box name=a addr=127.0.0.1:1 set=x\nbox name=a addr=127.0.0.1:2 set=y\n", // duplicate name
        "box addr=127.0.0.1:1 set=x\nbox addr=127.0.0.1:1 set=y\n", // duplicate addr
    };
    for (const char * t : bad) {
        b.assign(1, llama_moe_remote_box_cfg{});
        CHECK(!llama_moe_remote_parse_config(t, b, err));
        CHECK(!err.empty());
        CHECK(b.empty());
    }
    // errors name the line
    CHECK(!llama_moe_remote_parse_config("box addr=127.0.0.1:1 set=x\n\nbox addr=127.0.0.1:2 set=y rows=99\n", b, err));
    CHECK(err.find("line 3") != std::string::npos);

    CHECK(!llama_moe_remote_load_config("/nonexistent/boxes.conf", b, err));
    CHECK(err.find("/nonexistent/boxes.conf") != std::string::npos);
}

static std::string tmp_path(const char * name) {
    const char * d = getenv("TMPDIR");
    return std::string(d && d[0] ? d : "/tmp") + "/test-moe-remote-" +
        std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + name;
}

static void write_file(const std::string & p, const std::string & text) {
    FILE * f = fopen(p.c_str(), "w");
    CHECK(f != nullptr);
    fputs(text.c_str(), f);
    fclose(f);
}

static void test_sets() {
    printf("sets: read into the mask\n");
    const size_t n_layer = 4;
    const uint32_t n_expert = 8;
    std::vector<uint64_t> mask(n_layer*n_expert, 0);
    std::string err;
    size_t n_added = 0, n_skipped = 0;

    const std::string a = tmp_path("a.set"), b = tmp_path("b.set"), bad = tmp_path("bad.set");
    write_file(a, "0 1\n0 2\n3 7\n3 7\n9 0\n0 8\n-1 0\n");   // a duplicate and three pairs out of range
    write_file(b, "0 2\n1 0\n");
    write_file(bad, "0 1\n0 x\n");

    CHECK(llama_moe_remote_read_set(a, 0, n_layer, n_expert, mask, n_added, n_skipped, err));
    CHECK(n_added == 3 && n_skipped == 3);
    CHECK(llama_moe_remote_read_set(b, 63, n_layer, n_expert, mask, n_added, n_skipped, err));
    CHECK(n_added == 2 && n_skipped == 0);
    CHECK(mask[0*n_expert + 1] == 1);
    CHECK(mask[0*n_expert + 2] == (1 | (uint64_t(1) << 63)));  // mirrored on box 0 and box 63
    CHECK(mask[3*n_expert + 7] == 1);
    CHECK(mask[1*n_expert + 0] == uint64_t(1) << 63);

    // a malformed or missing file leaves the mask alone
    const std::vector<uint64_t> before = mask;
    CHECK(!llama_moe_remote_read_set(bad, 1, n_layer, n_expert, mask, n_added, n_skipped, err));
    CHECK(mask == before);
    CHECK(!llama_moe_remote_read_set(tmp_path("missing.set"), 1, n_layer, n_expert, mask, n_added, n_skipped, err));
    CHECK(mask == before);
    CHECK(!llama_moe_remote_read_set(a, 64, n_layer, n_expert, mask, n_added, n_skipped, err));
    CHECK(mask == before);

    remove(a.c_str());
    remove(b.c_str());
    remove(bad.c_str());
}

static void test_picker() {
    printf("picker: least load per weight, caps, failover\n");
    const uint8_t both_up[4] = { 1, 1, 0, 0 };
    const uint8_t only_b1[4] = { 0, 1, 0, 0 };
    const uint8_t all_down[4] = { 0, 0, 0, 0 };
    int32_t load[4] = { 0, 0, 0, 0 };
    uint32_t rr = 0;

    // empty mask or no usable box: -1, rr untouched
    CHECK(llama_moe_remote_pick_box(0ULL, 2, both_up, load, nullptr, nullptr, 1, rr) == -1);
    CHECK(rr == 0);
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, all_down, load, nullptr, nullptr, 1, rr) == -1);
    CHECK(rr == 0);

    // a single holder is picked and rr does not move
    CHECK(llama_moe_remote_pick_box(0x2ULL, 2, both_up, load, nullptr, nullptr, 1, rr) == 1);
    CHECK(rr == 0);

    // mirrored at equal load alternates
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, both_up, load, nullptr, nullptr, 1, rr) == 0);
    load[0] = 1;
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, both_up, load, nullptr, nullptr, 1, rr) == 1);
    load[1] = 1;
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, both_up, load, nullptr, nullptr, 1, rr) == 0);
    load[0] = 2;
    rr = 0;
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, both_up, load, nullptr, nullptr, 1, rr) == 1);

    // a holder that is down: the other one
    load[0] = 0;
    load[1] = 3;
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, only_b1, load, nullptr, nullptr, 1, rr) == 1);

    // per-box caps with add_load > 1
    const int32_t caps[4] = { 3, 4, 0, 0 };
    load[0] = 2;
    load[1] = 2;
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, both_up, load, caps, nullptr, 2, rr) == 1);
    load[1] = 3;
    CHECK(llama_moe_remote_pick_box(0x3ULL, 2, both_up, load, caps, nullptr, 2, rr) == -1);

    // bit 63 of 64 boxes
    uint8_t u64[64] = {};
    int32_t l64[64] = {};
    u64[63] = 1;
    CHECK(llama_moe_remote_pick_box(uint64_t(1) << 63, 64, u64, l64, nullptr, nullptr, 1, rr) == 63);

    // weights: a box of weight 3 next to one of weight 1 takes three of every four mirrored experts
    {
        const uint8_t up3[3] = { 1, 1, 1 };
        const int32_t w[3] = { 1, 3, 1 };
        int32_t l[3] = { 0, 0, 0 };
        uint32_t r = 0;
        for (int i = 0; i < 400; ++i) {
            const int bx = llama_moe_remote_pick_box(0x3ULL, 3, up3, l, nullptr, w, 1, r);
            CHECK(bx == 0 || bx == 1);
            l[bx]++;
        }
        CHECK(l[0] == 100 && l[1] == 300 && l[2] == 0);
        // three holders, weights 1:3:1 -> 1:3:1 shares
        l[0] = l[1] = l[2] = 0;
        for (int i = 0; i < 500; ++i) {
            const int bx = llama_moe_remote_pick_box(0x7ULL, 3, up3, l, nullptr, w, 1, r);
            CHECK(bx >= 0);
            l[bx]++;
        }
        CHECK(l[0] == 100 && l[1] == 300 && l[2] == 100);
        // the heavy box is down: the rest share evenly
        const uint8_t no1[3] = { 1, 0, 1 };
        l[0] = l[1] = l[2] = 0;
        for (int i = 0; i < 100; ++i) {
            const int bx = llama_moe_remote_pick_box(0x7ULL, 3, no1, l, nullptr, w, 1, r);
            CHECK(bx == 0 || bx == 2);
            l[bx]++;
        }
        CHECK(l[0] == 50 && l[2] == 50);
    }
}

#if defined(__linux__)
// ---------------------------------------------------------------------------------------------------------------------
// fallback against fake boxes

using llama_moe_remote::remote_client;

static constexpr int N_IN = 64;
static constexpr int N_OUT = 32;
static constexpr int N_EXPERT = 16;
static constexpr int N_LAYER = 3;
static constexpr int K = 4;        // rows per request
static constexpr uint32_t MAGIC = remote_client::ND_MAGIC_MOE;

// the expert row both the fake box and the "local read" compute: the same code, so the same bits
static void expert_row(int32_t gid, const float * x, float * out) {
    for (int j = 0; j < N_OUT; ++j) {
        float acc = 0.0f;
        for (int i = 0; i < N_IN; ++i) {
            const int w = (int) (((uint32_t) gid*2654435761u + (uint32_t) i*40503u + (uint32_t) j*9973u) % 31u) - 15;
            acc += x[i]*((float) w*0.0625f);
        }
        out[j] = acc;
    }
}

static void step_input(int step, int il, float * x) {
    for (int i = 0; i < N_IN; ++i) {
        x[i] = (float) ((int) (((uint32_t) step*7919u + (uint32_t) il*104729u + (uint32_t) i*31u) % 201u) - 100)/37.0f;
    }
}

static void step_gids(int step, int il, int32_t * gids) {
    for (int r = 0; r < K; ++r) {
        gids[r] = il*N_EXPERT + (int) (((uint32_t) step*5u + (uint32_t) r*3u + (uint32_t) il) % N_EXPERT);
    }
}

struct fake_box_opts {
    int port = 0;
    int hold_lo = 0, hold_hi = N_LAYER*N_EXPERT; // gids held; others get NaN rows
    int delay_us = 0;                            // before the reply
    int row_delay_us = 0;                        // between rows (streamed reply)
    int die_after = -1;                          // after this many replies, SIGKILL itself on the next request, unanswered
    int old_wire = 0;                            // 1: knows only the old 17-int header, closes the link on the nd magic
};

// fake box process: one connection at a time, the window-nd wire
static int fake_box_main(const fake_box_opts & o) {
    signal(SIGPIPE, SIG_IGN);
    const int lfd = socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t) o.port);
    if (bind(lfd, (sockaddr *) &a, sizeof a) != 0 || listen(lfd, 4) != 0) {
        perror("fake box: bind");
        return 2;
    }
    auto recv_all = [](int fd, void * p, size_t n) {
        char * c = (char *) p;
        while (n > 0) {
            const ssize_t r = recv(fd, c, n, 0);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                return false;
            }
            c += r;
            n -= (size_t) r;
        }
        return true;
    };
    auto send_all = [](int fd, const void * p, size_t n) {
        const char * c = (const char *) p;
        while (n > 0) {
            const ssize_t r = send(fd, c, n, MSG_NOSIGNAL);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                return false;
            }
            c += r;
            n -= (size_t) r;
        }
        return true;
    };
    int replies = 0;
    for (;;) {
        const int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            continue;
        }
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        int32_t hdr[4 + 2*remote_client::KND];
        std::vector<float> x(N_IN), rows;
        while (recv_all(cfd, hdr, sizeof hdr)) {
            const uint32_t magic = (uint32_t) hdr[0] & 0xffff0000u;
            const int k = hdr[0] & 0xffff;
            if (o.old_wire) {
                break; // an old server reads the magic as a bad k and closes the link
            }
            if (magic != MAGIC || k < 1 || k > remote_client::KND || hdr[1] != 1 || !recv_all(cfd, x.data(), sizeof(float)*N_IN)) {
                break;
            }
            if (o.die_after >= 0 && replies >= o.die_after) {
                raise(SIGKILL); // killed with a request in flight
            }
            if (o.delay_us > 0) {
                usleep((useconds_t) o.delay_us);
            }
            rows.assign((size_t) k*N_OUT, 0.0f);
            for (int r = 0; r < k; ++r) {
                const int gid = hdr[4 + 2*r];
                if (gid >= o.hold_lo && gid < o.hold_hi) {
                    expert_row(gid, x.data(), rows.data() + (size_t) r*N_OUT);
                } else {
                    for (int j = 0; j < N_OUT; ++j) {
                        rows[(size_t) r*N_OUT + j] = std::numeric_limits<float>::quiet_NaN();
                    }
                }
            }
            bool ok = true;
            if (o.row_delay_us > 0) {
                for (int r = 0; r < k && ok; ++r) {
                    ok = send_all(cfd, rows.data() + (size_t) r*N_OUT, sizeof(float)*N_OUT);
                    usleep((useconds_t) o.row_delay_us);
                }
            } else {
                ok = send_all(cfd, rows.data(), sizeof(float)*rows.size());
            }
            if (!ok) {
                break;
            }
            replies++;
        }
        close(cfd);
    }
}

static const char * g_self = nullptr;

struct fake_box {
    pid_t pid = -1;
    void spawn(const fake_box_opts & o) {
        CHECK(pid < 0);
        fflush(nullptr);
        pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            const std::string args[] = { std::to_string(o.port), std::to_string(o.hold_lo), std::to_string(o.hold_hi),
                std::to_string(o.delay_us), std::to_string(o.row_delay_us), std::to_string(o.die_after), std::to_string(o.old_wire) };
            execl("/proc/self/exe", g_self, "--fake-box", args[0].c_str(), args[1].c_str(), args[2].c_str(),
                args[3].c_str(), args[4].c_str(), args[5].c_str(), args[6].c_str(), (char *) nullptr);
            _exit(127);
        }
    }
    // true if it exited (killed itself)
    bool reap(bool block) {
        if (pid < 0) {
            return true;
        }
        int st = 0;
        const pid_t r = waitpid(pid, &st, block ? 0 : WNOHANG);
        if (r == pid) {
            pid = -1;
            return true;
        }
        return false;
    }
    void kill_now() {
        if (pid > 0) {
            kill(pid, SIGKILL);
            reap(true);
        }
    }
    ~fake_box() { kill_now(); }
};

static int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(bind(fd, (sockaddr *) &a, sizeof a) == 0);
    socklen_t len = sizeof a;
    CHECK(getsockname(fd, (sockaddr *) &a, &len) == 0);
    close(fd);
    return ntohs(a.sin_port);
}

static bool wait_for(const std::function<bool()> & f, int ms) {
    for (int i = 0; i < ms; ++i) {
        if (f()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return f();
}

struct run_stats {
    uint64_t posts = 0, rows_remote = 0, rows_local = 0, nan_rows = 0, partial = 0;
};

static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const uint8_t * c = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ c[i])*1099511628211ull;
    }
    return h;
}

// decode steps the way the cache's single-token tier runs a layer: post to the box if it is usable, wait for it up to
// its deadline, take the rows that arrived whole and valid (in order: the first NaN row ends them), read the rest
// locally. rc == nullptr: everything local (the reference). The digest covers every row of every layer of every step.
static uint64_t run_steps(remote_client * rc, int step0, int n_steps, run_stats & st) {
    uint64_t h = 1469598103934665603ull;
    float x[N_IN];
    int32_t gids[K];
    std::vector<float> out((size_t) K*N_OUT);
    for (int step = step0; step < step0 + n_steps; ++step) {
        for (int il = 0; il < N_LAYER; ++il) {
            step_input(step, il, x);
            step_gids(step, il, gids);
            int n_ok = 0;
            remote_client::slot * s = rc != nullptr ? rc->next_free() : nullptr;
            if (s != nullptr) {
                rc->set_single(s, MAGIC, il, K, gids);
                memcpy(s->x.data(), x, sizeof x);
                rc->post(s);
                rc->n_posts++;
                st.posts++;
                bool done = false;
                const int n_rows = rc->collect(s, K, true, done);
                for (int r = 0; r < n_rows; ++r) {
                    const float * src = s->rows.data() + (size_t) r*N_OUT;
                    if (!remote_client::row_ok(src, N_OUT)) {
                        st.nan_rows++;
                        break;
                    }
                    memcpy(out.data() + (size_t) r*N_OUT, src, sizeof(float)*N_OUT);
                    n_ok++;
                }
                st.partial += !done && n_ok > 0;
                if (done) {
                    s->state.store(remote_client::FREE, std::memory_order_release);
                }
                // the cache's breaker bookkeeping: whole and valid replies reset it
                rc->misses_in_row = n_ok == K ? 0 : rc->misses_in_row + 1;
            }
            for (int r = n_ok; r < K; ++r) {
                expert_row(gids[r], x, out.data() + (size_t) r*N_OUT); // the local fallback
            }
            st.rows_remote += n_ok;
            st.rows_local += K - n_ok;
            h = fnv(h, out.data(), sizeof(float)*out.size());
        }
    }
    return h;
}

static std::unique_ptr<remote_client> make_client(int port, int64_t deadline_us, int trip = 1000000, int trip_ms = 2000,
        int stale_ms = 1000, bool batched = false) {
    auto rc = std::make_unique<remote_client>();
    rc->name = "box-a";
    rc->nd = true;
    rc->batched = batched;
    rc->deadline_us = deadline_us;
    rc->trip_after = trip;
    rc->trip_ms = trip_ms;
    rc->stale_ms = stale_ms;
    rc->spin_us = 50;
    CHECK(rc->start("127.0.0.1:" + std::to_string(port), 0, N_IN, N_OUT));
    return rc;
}

static void test_fallback() {
    const int S = 40;
    run_stats ref_st;
    const uint64_t ref_a = run_steps(nullptr, 0, S, ref_st);
    const uint64_t ref_b = run_steps(nullptr, S, S, ref_st);
    const uint64_t ref_c = run_steps(nullptr, 2*S, S, ref_st);

    {
        printf("fallback: box down at startup, then comes up\n");
        const int port = free_port();
        auto rc = make_client(port, 200000);
        run_stats st;
        CHECK(run_steps(rc.get(), 0, S, st) == ref_a);
        CHECK(st.rows_remote == 0 && st.posts == 0);
        CHECK(!rc->connected.load());
        fake_box box;
        box.spawn({ port });
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000)); // reconnects by itself (backoff <= 2 s)
        run_stats st2;
        CHECK(run_steps(rc.get(), S, S, st2) == ref_b);
        CHECK(st2.rows_remote == (uint64_t) S*N_LAYER*K && st2.rows_local == 0);
        printf("  down: %" PRIu64 " rows local; up: %" PRIu64 " rows remote, connects %" PRIu64 "\n",
            st.rows_local, st2.rows_remote, rc->n_connects.load());
        rc->shutdown();
    }
    {
        printf("fallback: box killed with a request in flight, then restarted on the same address\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.die_after = 25;
        box.spawn(o);
        auto rc = make_client(port, 200000);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st;
        CHECK(run_steps(rc.get(), 0, S, st) == ref_a);
        CHECK(box.reap(true));                    // it did die
        CHECK(st.rows_remote == 25*K);            // the replies before the kill were used
        CHECK(st.rows_local == (uint64_t) S*N_LAYER*K - 25*K);
        CHECK(rc->n_disconnects.load() >= 1);
        CHECK(!rc->connected.load());
        CHECK(!rc->wire_warned.load()); // it answered before: not a wire mismatch
        box.spawn({ port });
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st2;
        CHECK(run_steps(rc.get(), S, S, st2) == ref_b);
        CHECK(st2.rows_remote == (uint64_t) S*N_LAYER*K);
        CHECK(rc->n_connects.load() == 2);
        printf("  rows remote before the kill %" PRIu64 ", local after it %" PRIu64 ", remote after the restart %" PRIu64 "; drops %" PRIu64 ", connects %" PRIu64 "\n",
            st.rows_remote, st.rows_local, st2.rows_remote, rc->n_disconnects.load(), rc->n_connects.load());
        rc->shutdown();
    }
    {
        printf("fallback: box killed from outside mid-decode\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.delay_us = 300;
        box.spawn(o);
        auto rc = make_client(port, 200000);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        std::thread killer([&] { std::this_thread::sleep_for(std::chrono::milliseconds(15)); box.kill_now(); });
        run_stats st;
        CHECK(run_steps(rc.get(), 0, S, st) == ref_a);
        killer.join();
        CHECK(st.rows_remote > 0 && st.rows_local > 0);
        CHECK(rc->n_disconnects.load() >= 1);
        printf("  rows remote %" PRIu64 ", local %" PRIu64 "\n", st.rows_remote, st.rows_local);
        rc->shutdown();
    }
    {
        printf("fallback: box slower than its deadline, breaker\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.delay_us = 20000;
        box.spawn(o);
        auto rc = make_client(port, 2000, /*trip*/ 4, /*trip_ms*/ 300);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st;
        CHECK(run_steps(rc.get(), 0, 10, st) == run_steps(nullptr, 0, 10, ref_st));
        CHECK(st.rows_remote == 0);
        // after 4 misses in a row the box is skipped for trip_ms: fewer posts than layers
        CHECK(rc->n_trips >= 1);
        CHECK(st.posts < (uint64_t) 10*N_LAYER);
        CHECK(rc->connected.load()); // slow is not dead: the link stays
        printf("  posts %" PRIu64 " of %d layers, trips %" PRIu64 ", rows local %" PRIu64 "\n", st.posts, 10*N_LAYER, rc->n_trips, st.rows_local);
        rc->shutdown();
    }
    {
        printf("fallback: partial (streamed) replies at the deadline\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.row_delay_us = 4000;
        box.spawn(o);
        auto rc = make_client(port, 6000);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st;
        CHECK(run_steps(rc.get(), 0, 10, st) == run_steps(nullptr, 0, 10, ref_st));
        CHECK(st.partial > 0 && st.rows_remote > 0 && st.rows_local > 0);
        printf("  partial replies %" PRIu64 ", rows remote %" PRIu64 ", local %" PRIu64 "\n", st.partial, st.rows_remote, st.rows_local);
        rc->shutdown();
    }
    {
        printf("fallback: NaN rows for experts the box does not hold\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.hold_lo = N_EXPERT;          // layer 0 is not held
        box.spawn(o);
        auto rc = make_client(port, 200000);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st;
        CHECK(run_steps(rc.get(), 2*S, S, st) == ref_c);
        CHECK(st.nan_rows == (uint64_t) S);   // one refusal per layer-0 request
        CHECK(st.rows_remote == (uint64_t) S*(N_LAYER - 1)*K);
        printf("  NaN rows refused %" PRIu64 ", rows remote %" PRIu64 "\n", st.nan_rows, st.rows_remote);
        rc->shutdown();
    }
    {
        printf("fallback: a box that speaks only the old 17-int header drops every window-nd request\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.old_wire = 1;
        box.spawn(o);
        auto rc = make_client(port, 200000);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st;
        CHECK(run_steps(rc.get(), 0, 10, st) == run_steps(nullptr, 0, 10, ref_st));
        CHECK(st.rows_remote == 0 && st.posts > 0);
        CHECK(rc->n_disconnects.load() >= 1);
        CHECK(rc->wire_warned.load()); // the one ERROR line naming LLAMA_EXPERT_STORE_REMOTE_WIRE=old
        printf("  posts %" PRIu64 ", rows remote %" PRIu64 ", drops %" PRIu64 ", wire mismatch reported\n", st.posts, st.rows_remote, rc->n_disconnects.load());
        rc->shutdown();
    }
    {
        printf("fallback: a box too slow for stale_ms on its first request is not reported as a wire mismatch\n");
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.delay_us = 300000;           // every reply 300 ms late, stale_ms 100: the link is dropped as stale
        box.spawn(o);
        auto rc = make_client(port, 1000, 1000000, 2000, 100);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        run_stats st;
        CHECK(run_steps(rc.get(), 0, 10, st) == run_steps(nullptr, 0, 10, ref_st));
        CHECK(wait_for([&] { return rc->n_stale.load() >= 1; }, 5000));
        CHECK(!rc->wire_warned.load()); // a stale timeout is ours, not the box closing the link on the magic
        printf("  stale drops %" PRIu64 ", rows remote %" PRIu64 ", no wire mismatch reported\n", rc->n_stale.load(), st.rows_remote);
        rc->shutdown();
    }
    {
        printf("client: host names resolve at connect, bad addresses are refused\n");
        remote_client rc;
        CHECK(!rc.start("127.0.0.1", 0, N_IN, N_OUT));
        CHECK(!rc.start("127.0.0.1:0", 0, N_IN, N_OUT));
        const int port = free_port();
        fake_box box;
        box.spawn({ port });
        auto c = std::make_unique<remote_client>();
        c->nd = true;
        CHECK(c->start("localhost:" + std::to_string(port), 0, N_IN, N_OUT));
        CHECK(wait_for([&] { return c->connected.load(); }, 5000));
        c->shutdown();
        // a name that does not resolve never connects, and shutdown does not wait out the resolver (the lookup is
        // bounded by RESOLVE_MS and stop is checked while waiting)
        auto d = std::make_unique<remote_client>();
        d->nd = true;
        CHECK(d->start("box-a.invalid:" + std::to_string(port), 0, N_IN, N_OUT));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(!d->connected.load());
        const auto t0 = std::chrono::steady_clock::now();
        d->shutdown();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < remote_client::RESOLVE_MS + 600); // at most one connect attempt (500 ms) after the lookup wait
        printf("  unresolvable name: not connected, shutdown in %lld ms\n", (long long) ms);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the wire hint

static std::string g_hint_log;
static std::mutex g_hint_mutex;

static void hint_log_cb(ggml_log_level level, const char * text, void *) {
    GGML_UNUSED(level);
    std::lock_guard<std::mutex> lock(g_hint_mutex);
    g_hint_log += text;
}

// A box that closes the link on its first request gets one error whose hint follows the request that was in flight. A
// batched request is known by the slot's flag, not by its token count: it carries the box's distinct tokens, which
// can be one (a box whose pairs all belong to one token). Before the flag it was told by ntok > 1, so a batched
// request of one token got the single-token hint.
static void test_wire_hint() {
    printf("wire hint: the message follows the request in flight; a batched one by its flag, not its token count\n");
    using llama_moe_remote::llama_moe_remote_closed_hint_of;
    using llama_moe_remote::LLAMA_MOE_REMOTE_CLOSED_BATCHED;
    using llama_moe_remote::LLAMA_MOE_REMOTE_CLOSED_SINGLE_NO_OLD;
    using llama_moe_remote::LLAMA_MOE_REMOTE_CLOSED_SINGLE;
    CHECK(llama_moe_remote_closed_hint_of(true,  true)  == LLAMA_MOE_REMOTE_CLOSED_BATCHED);
    CHECK(llama_moe_remote_closed_hint_of(true,  false) == LLAMA_MOE_REMOTE_CLOSED_BATCHED);
    CHECK(llama_moe_remote_closed_hint_of(false, true)  == LLAMA_MOE_REMOTE_CLOSED_SINGLE_NO_OLD);
    CHECK(llama_moe_remote_closed_hint_of(false, false) == LLAMA_MOE_REMOTE_CLOSED_SINGLE);

    auto hint_of = [&](bool client_batched, bool batched_request) {
        const int port = free_port();
        fake_box box;
        fake_box_opts o;
        o.port = port;
        o.old_wire = 1;                 // closes the link on the window-nd magic
        box.spawn(o);
        auto rc = make_client(port, 200000, 1000000, 2000, 1000, client_batched);
        CHECK(wait_for([&] { return rc->connected.load(); }, 5000));
        {
            std::lock_guard<std::mutex> lock(g_hint_mutex);
            g_hint_log.clear();
        }
        remote_client::slot * s = rc->next_free();
        CHECK(s != nullptr);
        float x[N_IN];
        int32_t gids[K];
        step_input(0, 0, x);
        step_gids(0, 0, gids);
        if (batched_request) {
            int32_t toks[K] = {};       // every pair of one token: the request carries that one input
            rc->set_cols(s, MAGIC, 0, K, 1, gids, toks, x);
        } else {
            rc->set_single(s, MAGIC, 0, K, gids);
            memcpy(s->x.data(), x, sizeof x);
        }
        CHECK(s->cols == batched_request);
        rc->post(s);
        rc->n_posts++;
        CHECK(wait_for([&] { return rc->wire_warned.load(); }, 5000));
        rc->shutdown();
        std::string text;
        {
            std::lock_guard<std::mutex> lock(g_hint_mutex);
            text = g_hint_log;
        }
        return text;
    };

    llama_log_set(hint_log_cb, nullptr);
    const std::string batched_one_token = hint_of(true, true);
    const std::string single_with_batched  = hint_of(true, false);
    const std::string single            = hint_of(false, false);
    llama_log_set(nullptr, nullptr);

    const char * old = "LLAMA_EXPERT_STORE_REMOTE_WIRE=old";
    const char * unset = "unset LLAMA_EXPERT_STORE_REMOTE_MULTI";
    // a batched request of one token is a batched request: its hint names the batched tier, not the old wire
    CHECK(batched_one_token.find("closed the link on its first batched request") != std::string::npos);
    CHECK(batched_one_token.find(old) == std::string::npos);
    // a single-token request with the batched tier on: the old wire is no way out while that tier is on
    CHECK(single_with_batched.find("closed the link on its first single-token request") != std::string::npos);
    CHECK(single_with_batched.find(unset) != std::string::npos);
    CHECK(single_with_batched.find(old) != std::string::npos);
    // without the batched tier it is
    CHECK(single.find("closed the link on its first single-token request") != std::string::npos);
    CHECK(single.find(old) != std::string::npos);
    CHECK(single.find(unset) == std::string::npos);
    printf("  a batched request of one token: the batched hint; a single-token request: the old wire with the batched tier off only\n");
}
#endif

int main(int argc, char ** argv) {
#if defined(__linux__)
    g_self = argv[0];
    if (argc == 9 && strcmp(argv[1], "--fake-box") == 0) {
        fake_box_opts o;
        o.port = atoi(argv[2]);
        o.hold_lo = atoi(argv[3]);
        o.hold_hi = atoi(argv[4]);
        o.delay_us = atoi(argv[5]);
        o.row_delay_us = atoi(argv[6]);
        o.die_after = atoi(argv[7]);
        o.old_wire = atoi(argv[8]);
        return fake_box_main(o);
    }
#else
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
#endif
    test_config_parse();
    test_sets();
    test_picker();
#if defined(__linux__)
    signal(SIGPIPE, SIG_IGN);
    test_fallback();
    test_wire_hint();
#endif
    printf("test-moe-remote: OK\n");
    return 0;
}
