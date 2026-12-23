"""RKNPU_PROFILE_AFTER=<seconds>: RKNPU_PROFILE's table by name counts only what runs that long after the first product
(leaves out the creation of the NPU contexts at each matrix's first use).

usage: patch_prof_after.py <ggml-rknpu2>/ggml-rknpu2.cpp      (after patch_prof_stages.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "RKNPU_PROFILE_AFTER" in s:
    print("already patched")
    sys.exit(0)
old = "        row& r = rows[key];\n"
assert s.count(old) == 1
s = s.replace(old, '''        static const std::chrono::steady_clock::time_point first = t0;   // the first product computed
        static const double after = std::getenv("RKNPU_PROFILE_AFTER") ? std::atof(std::getenv("RKNPU_PROFILE_AFTER")) : 0.0;
        if (rknpu_profile::ns(first, t0) / 1e9 < after) return;
''' + old)
open(p, "w").write(s)
print("patched")
