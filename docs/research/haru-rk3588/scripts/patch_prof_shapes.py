"""GGML_OP_PROF=2: the profile's key also carries the node's shape and its sources' shapes, to tell unnamed
products and activations apart.

usage: patch_prof_shapes.py <ggml>/src/ggml-cpu/ggml-cpu.c      (after the GGML_OP_PROF patch)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "GGML_OP_PROF=2" in s:
    print("already patched")
    sys.exit(0)
old = "    key[k] = 0;\n    for (int i = 0; i < g_op_prof_n; i++) if (!strcmp(g_op_prof[i].key, key))"
assert s.count(old) == 1
s = s.replace(old, '''    key[k] = 0;
    if (g_op_prof_on > 1) {   // GGML_OP_PROF=2: shapes
        k += snprintf(key + k, sizeof key - k, " [%d,%d,%d]", (int) node->ne[0], (int) node->ne[1], (int) node->ne[2]);
        for (int i = 0; i < 2 && k < (int) sizeof key - 1; i++) {
            if (node->src[i]) k += snprintf(key + k, sizeof key - k, " <%d,%d,%d>", (int) node->src[i]->ne[0], (int) node->src[i]->ne[1], (int) node->src[i]->ne[2]);
        }
        key[sizeof key - 1] = 0;
    }
    for (int i = 0; i < g_op_prof_n; i++) if (!strcmp(g_op_prof[i].key, key))''')
old = 'g_op_prof_on = getenv("GGML_OP_PROF") != NULL;'
assert s.count(old) == 1
s = s.replace(old, 'g_op_prof_on = getenv("GGML_OP_PROF") ? (atoi(getenv("GGML_OP_PROF")) > 1 ? 2 : 1) : 0;')
s = s.replace("static struct ggml_op_prof_entry g_op_prof[512];", "static struct ggml_op_prof_entry g_op_prof[2048];").replace("if (g_op_prof_n < 512)", "if (g_op_prof_n < 2048)")
s = s.replace("struct ggml_op_prof_entry { char key[96];", "struct ggml_op_prof_entry { char key[160];").replace("    char key[96];\n    const char * name", "    char key[160];\n    const char * name")
open(p, "w").write(s)
print("patched")
