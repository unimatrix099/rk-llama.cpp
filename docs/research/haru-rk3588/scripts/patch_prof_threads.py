"""RKNPU_PROFILE's table by name with several computing threads (HARU_PIPELINE): the node being computed is
per-thread state, the table is locked, and the rows of every thread but the first carry "t<n>:" before the name.

usage: patch_prof_threads.py <ggml-rknpu2>/ggml-rknpu2.cpp      (after patch_prof_stages.py and patch_prof_after.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "profile_thread_index" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


rep("    uint64_t st[4] = {0, 0, 0, 0};                // of the node being computed: before stage 1, stages 1, 2, 3\n"
    "    std::chrono::steady_clock::time_point stage_mark;\n",
    "    inline static thread_local uint64_t st[4] = {0, 0, 0, 0};   // of the node being computed: before stage 1, stages 1, 2, 3\n"
    "    inline static thread_local std::chrono::steady_clock::time_point stage_mark;\n"
    "    std::mutex rows_mutex;\n"
    "    static int profile_thread_index() {\n"
    "        static std::atomic<int> next{0};\n"
    "        static thread_local const int mine = next++;\n"
    "        return mine;\n"
    "    }\n")
rep("    std::chrono::steady_clock::time_point mark;   // the node's start, then the end of its last NPU call\n"
    "    uint64_t prep = 0, run = 0;                   // of the node being computed\n",
    "    inline static thread_local std::chrono::steady_clock::time_point mark;   // the node's start, then the end of its last NPU call\n"
    "    inline static thread_local uint64_t prep = 0, run = 0;                   // of the node being computed\n")
rep("        std::string key;\n        for (const char* c = name; *c; ++c) {",
    "        std::string key = profile_thread_index() > 0 ? \"t\" + std::to_string(profile_thread_index()) + \":\" : std::string();\n"
    "        const size_t head = key.size();\n"
    "        for (const char* c = name; *c; ++c) {")
rep("if (key.empty() || key.back() != 'N') key += 'N'; }", "if (key.size() == head || key.back() != 'N') key += 'N'; }")
rep("        row& r = rows[key];\n", "        std::lock_guard<std::mutex> lock(rows_mutex);\n        row& r = rows[key];\n")
open(p, "w").write(s)
print("patched")
