"""SPEECH_THREADS=<n>: the number of CPU threads default_threads() gives (haru-timing takes no thread count).

usage: patch_threads_env.py <speech.cpp>/src/common/backend.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "SPEECH_THREADS" in s:
    print("already patched")
    sys.exit(0)
old = "int default_threads() {\n"
assert s.count(old) == 1
s = s.replace(old, old + '''    if (const char * env = std::getenv("SPEECH_THREADS")) {
        if (std::atoi(env) > 0) return std::min(max_threads(), std::atoi(env));
    }
''')
open(p, "w").write(s)
print("patched")
