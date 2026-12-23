"""RKNPU_PROFILE: also a table by weight name (digits folded to N) of each matrix product's time on the decode
path, split into the work before the NPU call (rotation, quantization, digit rows), the NPU call and the work after
it (de-quantization). Printed when the process ends. For one computing thread only (not HARU_PIPELINE).

usage: patch_prof_names.py <ggml-rknpu2>/ggml-rknpu2.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "rknpu_profile_names" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)


rep("static rknpu_profile g_rknpu_profile;", '''static rknpu_profile g_rknpu_profile;

// RKNPU_PROFILE's table by weight name: calls, and the time before, inside and after the NPU call
struct rknpu_profile_names {
    struct row { uint64_t n = 0, prep = 0, run = 0, total = 0; };
    std::map<std::string, row> rows;
    std::chrono::steady_clock::time_point mark;   // the node's start, then the end of its last NPU call
    uint64_t prep = 0, run = 0;                   // of the node being computed
    void begin(std::chrono::steady_clock::time_point t) { mark = t; prep = run = 0; }
    void run_span(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
        prep += rknpu_profile::ns(mark, t0);
        run += rknpu_profile::ns(t0, t1);
        mark = t1;
    }
    void end(const char* name, std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
        std::string key;
        for (const char* c = name; *c; ++c) {
            if (*c == ' ') { key += c; break; }   // what follows a space is kept as it is
            if (*c >= '0' && *c <= '9') { if (key.empty() || key.back() != 'N') key += 'N'; }
            else key += *c;
        }
        row& r = rows[key];
        r.n++; r.prep += prep; r.run += run; r.total += rknpu_profile::ns(t0, t1);
    }
    ~rknpu_profile_names() {
        if (rows.empty()) return;
        fprintf(stderr, "RKNPU_PROFILE by name: calls, total ms, before / NPU / after the call\\n");
        for (const auto& kv : rows) {
            const row& r = kv.second;
            fprintf(stderr, "  %-44s n=%-6llu %9.1f  %9.1f %9.1f %9.1f\\n", kv.first.c_str(), (unsigned long long)r.n,
                    r.total / 1e6, r.prep / 1e6, r.run / 1e6, (r.total - r.prep - r.run) / 1e6);
        }
    }
};
static rknpu_profile_names g_rknpu_profile_names;''')

rep('''        if (g_rknpu_profile.on) g_rknpu_profile.nodes++;
''', '''        if (g_rknpu_profile.on) g_rknpu_profile.nodes++;
        if (g_rknpu_profile.on) g_rknpu_profile_names.begin(t_node);
''')

rep('''                if (g_rknpu_profile.on) g_rknpu_profile.run_ns += rknpu_profile::ns(t_run, std::chrono::steady_clock::now());

                // ===========================================
                // ========== 5. Collecting results ==========''',
    '''                if (g_rknpu_profile.on) {
                    const auto t_ran = std::chrono::steady_clock::now();
                    g_rknpu_profile.run_ns += rknpu_profile::ns(t_run, t_ran);
                    g_rknpu_profile_names.run_span(t_run, t_ran);
                }

                // ===========================================
                // ========== 5. Collecting results ==========''')

rep('''        rknpu_lmhead_rescore(node, n_omp);
        if (g_rknpu_profile.on) g_rknpu_profile.node_ns += rknpu_profile::ns(t_node, std::chrono::steady_clock::now());''',
    '''        rknpu_lmhead_rescore(node, n_omp);
        if (g_rknpu_profile.on) {
            const auto t_done = std::chrono::steady_clock::now();
            g_rknpu_profile.node_ns += rknpu_profile::ns(t_node, t_done);
            g_rknpu_profile_names.end(node->src[0]->name, t_node, t_done);
        }''')

if "#include <map>" not in s:
    s = s.replace("#include <vector>", "#include <map>\n#include <vector>", 1)
open(p, "w").write(s)
print("patched")
