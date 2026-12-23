"""RKNPU_PROFILE's table by name, with the time before the NPU call split by the node's stages: contexts,
A matrix (activation), C matrix, and what is left before the run.

usage: patch_prof_stages.py <ggml-rknpu2>/ggml-rknpu2.cpp      (after patch_prof_names.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "stage_mark" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


rep("    struct row { uint64_t n = 0, prep = 0, run = 0, total = 0; };",
    "    struct row { uint64_t n = 0, prep = 0, run = 0, total = 0, st[4] = {0, 0, 0, 0}; };\n"
    "    uint64_t st[4] = {0, 0, 0, 0};                // of the node being computed: before stage 1, stages 1, 2, 3\n"
    "    std::chrono::steady_clock::time_point stage_mark;\n"
    "    void stage(int i) {\n"
    "        const auto t = std::chrono::steady_clock::now();\n"
    "        st[i] += rknpu_profile::ns(stage_mark, t);\n"
    "        stage_mark = t;\n"
    "    }")
rep("    void begin(std::chrono::steady_clock::time_point t) { mark = t; prep = run = 0; }",
    "    void begin(std::chrono::steady_clock::time_point t) { mark = stage_mark = t; prep = run = 0; st[0] = st[1] = st[2] = st[3] = 0; }")
rep("        r.n++; r.prep += prep; r.run += run; r.total += rknpu_profile::ns(t0, t1);",
    "        r.n++; r.prep += prep; r.run += run; r.total += rknpu_profile::ns(t0, t1);\n"
    "        for (int i = 0; i < 4; ++i) r.st[i] += st[i];")
rep('''                    r.total / 1e6, r.prep / 1e6, r.run / 1e6, (r.total - r.prep - r.run) / 1e6);''',
    '''                    r.total / 1e6, r.prep / 1e6, r.run / 1e6, (r.total - r.prep - r.run) / 1e6);
            fprintf(stderr, "  %-44s          before-ctx %.1f  ctx %.1f  A %.1f  C %.1f\\n", "", r.st[0] / 1e6, r.st[1] / 1e6, r.st[2] / 1e6, r.st[3] / 1e6);''')
for i, title in enumerate(["// ========== 1. Preparing Contexts ==========", "// ========== 2. Preparing A-matrix ==========",
                           "// ========== 3. Preparing C-matrix ==========", "// ========== 4. Running operation =========="]):
    rep(title, title + "\n                if (g_rknpu_profile.on) g_rknpu_profile_names.stage(%d);" % i)
open(p, "w").write(s)
print("patched")
