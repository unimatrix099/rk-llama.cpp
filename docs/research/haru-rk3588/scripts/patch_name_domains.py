"""RKNPU_NAME_DOMAINS=<name prefix>=<domain>,...: weights whose name starts with a prefix go to that IOMMU domain
when it has room (otherwise, and for every other weight, the first domain with room, as before). The NPU runs jobs
of one domain at a time, so weights that compute at the same time on different threads belong in one domain.

usage: patch_name_domains.py <ggml-rknpu2>/ggml-rknpu2.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "RKNPU_NAME_DOMAINS" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:70], s.count(old))
    s = s.replace(old, new)


rep('''    int32_t assign_domain_memory(size_t size) {
        std::lock_guard<std::mutex> lock(mutex);
''', '''    // The domain RKNPU_NAME_DOMAINS gives the weight `name`, or -1
    static int32_t named_domain(const char* name) {
        static const std::vector<std::pair<std::string, int32_t>> rules = []() {
            std::vector<std::pair<std::string, int32_t>> r;
            const char* e = std::getenv("RKNPU_NAME_DOMAINS");
            std::stringstream ss(e ? e : "");
            std::string item;
            while (std::getline(ss, item, ',')) {
                const size_t eq = item.rfind('=');
                if (eq != std::string::npos && eq > 0) r.emplace_back(item.substr(0, eq), (int32_t)std::atoi(item.c_str() + eq + 1));
            }
            return r;
        }();
        if (!name) return -1;
        for (const auto& rule : rules) {
            if (std::strncmp(name, rule.first.c_str(), rule.first.size()) == 0 && rule.second >= 0 && rule.second <= 15) return rule.second;
        }
        return -1;
    }

    int32_t assign_domain_memory(size_t size, int32_t preferred = -1) {
        std::lock_guard<std::mutex> lock(mutex);
        if (preferred >= 0 && allowed_domains.empty() && domain_sizes[preferred] + size <= max_domain_size) {
            domain_sizes[preferred] += size;
            ensure_allocator_context(preferred);
            return preferred;
        }
''')
rep("    TensorAllocation get_tensor_allocation(size_t tensor_offset, size_t size) {",
    "    TensorAllocation get_tensor_allocation(size_t tensor_offset, size_t size, const char* name = nullptr) {")
rep("                it->second.iommu_domain_id = g_domain_manager.assign_domain_memory(size);",
    "                it->second.iommu_domain_id = g_domain_manager.assign_domain_memory(size, IOMMUDomainManager::named_domain(name));")
rep("        int32_t domain_id = g_domain_manager.assign_domain_memory(size);",
    "        int32_t domain_id = g_domain_manager.assign_domain_memory(size, IOMMUDomainManager::named_domain(name));")
rep("        ctx->get_tensor_allocation(offset, size);", "        ctx->get_tensor_allocation(offset, size, tensor->name);")
rep("        auto alloc = ctx->get_tensor_allocation(tensor_offset_in_virtual, required_size);",
    "        auto alloc = ctx->get_tensor_allocation(tensor_offset_in_virtual, required_size, tensor->name);")
if "#include <sstream>" not in s:
    s = s.replace("#include <vector>", "#include <sstream>\n#include <vector>", 1)
if "#include <cstring>" not in s:
    s = s.replace("#include <vector>", "#include <cstring>\n#include <vector>", 1)
open(p, "w").write(s)
print("patched")
