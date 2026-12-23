"""RKNPU_PROFILE's table by name also carries the IOMMU domain of the weight (name@domain), and with
RKNPU_PROFILE_SHAPES=1 the product's rows and the matrix's shape.

usage: patch_prof_domain.py <ggml-rknpu2>/ggml-rknpu2.cpp      (after patch_prof_names.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "name_at_domain" in s:
    print("already patched")
    sys.exit(0)
old = "            g_rknpu_profile_names.end(node->src[0]->name, t_node, t_done);"
assert s.count(old) == 1
s = s.replace(old, '''            const std::string name_at_domain = std::string(node->src[0]->name) + "@" + (char)('a' + b_domain_id) +
                                                   (std::getenv("RKNPU_PROFILE_SHAPES") ? " M" + std::to_string(M) + "xK" + std::to_string(K) + "xN" + std::to_string(N) + "x" : std::string());
            g_rknpu_profile_names.end(name_at_domain.c_str(), t_node, t_done);''')
open(p, "w").write(s)
print("patched")
