import sys
p = sys.argv[1]
s = open(p).read()
if "HARU_CODEC_CORES" in s:
    print("already patched"); sys.exit(0)
a = "    void loop() {\n        for (;;) {"
assert s.count(a) == 1
s = s.replace(a, """    void loop() {
#ifdef __linux__
        // HARU_CODEC_CORES=<first>-<last>: the codec threads (and the OpenMP teams they start) run on these cores,
        // whatever cores the process was started on, so that they do not take the text model's
        if (const char * cores = std::getenv("HARU_CODEC_CORES")) {
            int first = 0, last = 0;
            if (std::sscanf(cores, "%d-%d", &first, &last) == 2 && first >= 0 && last >= first) {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int c = first; c <= last; c++) CPU_SET(c, &set);
                sched_setaffinity(0, sizeof set, &set);
            }
        }
#endif
        for (;;) {""")
s = s.replace('#include "dialogue.h"\n', '#include "dialogue.h"\n\n#ifdef __linux__\n#include <sched.h>\n#endif\n', 1)
open(p, "w").write(s)
print("patched")
