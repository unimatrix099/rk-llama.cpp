#include "ggml-impl.h"

#include "rknpu2-configuration.h"

#include <algorithm>
#include <arm_neon.h>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace {
    // Function for parsing ENV variable
    std::vector<std::string> split_string(const std::string& str, char delimiter) {
        std::vector<std::string> tokens;
        std::string token;
        std::istringstream tokenStream(str);
        while (std::getline(tokenStream, token, delimiter)) {
            if(!token.empty()) tokens.push_back(token);
        }
        return tokens;
    }

    // Function for parsing complex integer lists
    std::vector<int> parse_int_list(const std::string& str) {
        std::vector<int> result;
        if (str.empty()) return result;
        std::stringstream ss(str);
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (token.empty()) continue;
            auto dash_pos = token.find('-');
            if (dash_pos != std::string::npos) {
                int start = std::strtol(token.substr(0, dash_pos).c_str(), nullptr, 10);
                int end = std::strtol(token.substr(dash_pos + 1).c_str(), nullptr, 10);
                for (int i = start; i <= end; ++i) result.push_back(i);
            } else {
                result.push_back(std::strtol(token.c_str(), nullptr, 10));
            }
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }
} // anonymous namespace

namespace rknpu2_configuration {

Rknpu2ConfigManager& Rknpu2ConfigManager::get_instance() {
    static Rknpu2ConfigManager instance;
    return instance;
}

const std::vector<std::string>* Rknpu2DeviceConfig::get_active_pattern(int tensor_type) const {
    auto it = default_patterns.find(tensor_type);
    if (it == default_patterns.end()) {
        return nullptr;
    }

    if (use_custom_pattern && !custom_hybrid_pattern.empty()) {
        return &custom_hybrid_pattern;
    }

    return &it->second;
}

// RKNPU_EXCLUDE=<substr>[,<substr>...] - diagnostic filter. Any weight
// whose name contains one of the substrings is never offloaded: it keeps
// its original bytes (get_tensor_packed_size falls back to ggml_nbytes and
// set_tensor to a plain memcpy) and its ops are rejected by supports_op, so
// the CPU computes from valid data. Exists because `--override-tensor` does
// not move tensors out of this backend's buffers - the RKNPU allocation is
// unchanged by `-ot ".*=CPU"` - which makes it useless for bisecting which
// tensor class is responsible for a wrong-output bug.
static const std::vector<std::string>& excluded_name_substrings() {
    static const std::vector<std::string> list = []() {
        std::vector<std::string> v;
        const char* env = std::getenv("RKNPU_EXCLUDE");
        if (env != nullptr) v = split_string(env, ',');
        return v;
    }();
    return list;
}

// RKNPU_EXCLUDE_TYPES=<type>[,<type>...] - same as RKNPU_EXCLUDE, but keyed
// on the weight's ggml type name (e.g. "f16"). Exists for speculative
// decoding: an MTP drafter shares block names with its target (blk.0 ...),
// so a name filter cannot keep the drafter on the CPU without also taking
// the target's first layers with it, while the type cleanly separates an
// F16 drafter from a Q4_0 target.
static const std::vector<std::string>& excluded_type_names() {
    static const std::vector<std::string> list = []() {
        std::vector<std::string> v;
        const char* env = std::getenv("RKNPU_EXCLUDE_TYPES");
        if (env != nullptr) v = split_string(env, ',');
        return v;
    }();
    return list;
}

// RKNPU_W8A8_NAMES=<substr>[,<substr>...] - mixed precision: weights whose name contains one of the
// substrings run on W8A8_STANDARD; all others keep their usual pipeline
static const std::vector<std::string>& w8a8_name_substrings() {
    static const std::vector<std::string> list = []() {
        std::vector<std::string> v;
        const char* env = std::getenv("RKNPU_W8A8_NAMES");
        if (env != nullptr) v = split_string(env, ',');
        return v;
    }();
    return list;
}

// RKNPU_NAME_PIPELINES=<substr>=<pipeline>[,<substr>=<pipeline>...] - per-name pipelines: a weight whose name
// contains a substring runs on that pipeline (the first match wins; an unknown pipeline name, such as CPU, keeps
// the weight off the NPU); all others keep their usual pipeline
static const std::vector<std::pair<std::string, std::string>>& name_pipelines() {
    static const std::vector<std::pair<std::string, std::string>> list = []() {
        std::vector<std::pair<std::string, std::string>> v;
        const char* env = std::getenv("RKNPU_NAME_PIPELINES");
        if (env != nullptr) {
            for (const auto& item : split_string(env, ',')) {
                const size_t eq = item.find('=');
                if (eq != std::string::npos) v.emplace_back(item.substr(0, eq), item.substr(eq + 1));
            }
        }
        return v;
    }();
    return list;
}

const Rknpu2HardwarePipeline* Rknpu2DeviceConfig::resolve_op_support(const struct ggml_tensor* w_tensor) const {
    if (!w_tensor) return nullptr;

    // NOTE: the RKNPU_EXCLUDE test is applied *after* the sequence number is
    // assigned, further down. Rejecting here would skip the
    // tensor_sequence_map insert, shifting the sequence number of every
    // later tensor and therefore its position in a cyclic pattern (Q6_K maps
    // to {W8A8_STANDARD, W4A4_HADAMARD}). A bisection tool that silently
    // re-assigns the pipelines of the tensors it is *not* excluding measures
    // the wrong thing.
    auto find_pipeline = [this](const std::string& name) -> const Rknpu2HardwarePipeline* {
        for (const auto& pipe : hardware_pipelines) {
            if (pipe.pipeline_name == name) return &pipe;
        }
        return nullptr;
    };

    // Retrieve active quantization pattern based on tensor type (or custom ENV variable)
    const std::vector<std::string>* pattern_ptr = get_active_pattern((int)w_tensor->type);

    // If no pattern is registered for this type and no global override exists, reject operation
    if (!pattern_ptr || pattern_ptr->empty()) {
        return nullptr;
    }

    const auto& pattern = *pattern_ptr;

    // Acquiring the lock on the pattern mutex for thread-safe tensor tracking
    std::lock_guard<std::mutex> lock(*pattern_mutex);

    // Retrieving the unique tensor name
    std::string name = w_tensor->name;
    if (name.empty()) {
        name = "ptr_" + std::to_string(reinterpret_cast<uintptr_t>(w_tensor));
    }

    // Assigning the next sequence number if this tensor is seen for the first time
    if (tensor_sequence_map.find(name) == tensor_sequence_map.end()) {
        tensor_sequence_map[name] = global_tensor_counter++;
    }

    // Diagnostic exclusion, applied only now that the sequence number is
    // fixed, so excluding a tensor cannot change any other tensor's pipeline
    const auto& excludes = excluded_name_substrings();
    if (!excludes.empty() && w_tensor->name[0] != '\0') {
        for (const auto& sub : excludes) {
            if (std::strstr(w_tensor->name, sub.c_str()) != nullptr) return nullptr;
        }
    }
    for (const auto& type_name : excluded_type_names()) {
        if (type_name == ggml_type_name(w_tensor->type)) return nullptr;
    }

    if (w_tensor->name[0] != '\0') {
        for (const auto& np : name_pipelines()) {
            if (std::strstr(w_tensor->name, np.first.c_str()) != nullptr) return find_pipeline(np.second);
        }
    }

    if (w_tensor->name[0] != '\0') {
        for (const auto& sub : w8a8_name_substrings()) {
            if (std::strstr(w_tensor->name, sub.c_str()) != nullptr) return find_pipeline("W8A8_STANDARD");
        }
    }

    // The Q8_0 LM head (only it: models stored entirely in Q8_0 have many Q8_0 weights, and the
    // re-scoring keeps one host copy, so it must be the vocabulary projection)
    if (lmhead_w4 && !use_custom_pattern && w_tensor->type == GGML_TYPE_Q8_0 &&
        (name == "output.weight" || name == "token_embd.weight")) {
        return find_pipeline("W4A4_HADAMARD");
    }

    // Selecting the pipeline cyclically based on the defined pattern
    int seq_id = tensor_sequence_map[name];
    size_t pattern_idx = seq_id % pattern.size();

    const std::string& selected_pipeline = pattern[pattern_idx];
    const auto* pipeline = find_pipeline(selected_pipeline);

    // If no hardware pipeline exists with this name, reject operation
    if (!pipeline) {
        return nullptr;
    }

    return pipeline;
}

Rknpu2ConfigManager::Rknpu2ConfigManager() {
    // Reading custom hybrid pattern ENV variable
    const char* env_pattern = std::getenv("RKNPU_HYBRID");
    bool use_custom_pattern = false;
    std::vector<std::string> custom_pattern;

    if (env_pattern != nullptr) {
        custom_pattern = split_string(env_pattern, ',');
        use_custom_pattern = true;
    }

    // Reading specific active cores ENV variable
    const char* env_cores = std::getenv("RKNPU_CORES");
    std::vector<int> custom_cores;
    if (env_cores != nullptr) {
        custom_cores = parse_int_list(env_cores);
    }

    // Native A/C layout for the INT4 pipelines (default on; set
    // RKNPU_AC_NATIVE=0 to opt out). Removes the runtime's serial per-run
    // A repack that caps INT4 matmul throughput at ~44 GOPS with the NORM
    // layout; with NATIVE the same matmuls reach 3.6-3.9 TOPS (E4B Q4_0
    // prefill 7.7 -> 31.9 t/s end to end, bit-identical results - see
    // docs/backend/RKNPU2-native-layout-plan.md). Read once - the value
    // must not change at runtime because created matmul contexts and
    // cached A/C buffers depend on it.
    const char* env_ac_native = std::getenv("RKNPU_AC_NATIVE");
    const rknn_matmul_layout w4a4_ac_layout =
        (env_ac_native != nullptr && std::atoi(env_ac_native) == 0)
            ? RKNN_MM_LAYOUT_NORM
            : RKNN_MM_LAYOUT_NATIVE;

    // RKNPU_W4A4_KSEG=<n> (research): split W4A4_HADAMARD matmuls into K-segments of n, so that
    // activations and weights get one scale per n values along K (0 = hardware limit only)
    const char* env_w4a4_kseg = std::getenv("RKNPU_W4A4_KSEG");
    const int w4a4_kseg = env_w4a4_kseg != nullptr ? std::max(0, std::atoi(env_w4a4_kseg)) : 0;

    // --- Define RK3588 Configuration ---
    Rknpu2DeviceConfig rk3588_config;
    rk3588_config.device_name = "RK3588";
    rk3588_config.active_cores = custom_cores.empty() ? std::vector<int>{0, 1, 2} : custom_cores;
    rk3588_config.max_k_limit = 8192;
    rk3588_config.hardware_pipelines = {
        {
            /* .pipeline_name = */ "W16A16_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_FP16,
            /* .npu_type_b    = */ NPU_TYPE_FP16,
            /* .npu_type_c    = */ NPU_TYPE_FP32,
            /* .mm_type       = */ RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 16,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NORM
        },
        {
            /* .pipeline_name = */ "W16A16_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_FP16,
            /* .npu_type_b    = */ NPU_TYPE_FP16,
            /* .npu_type_c    = */ NPU_TYPE_FP32,
            /* .mm_type       = */ RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 16,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NORM
        },
        {
            /* .pipeline_name = */ "W8A8_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_INT8,
            /* .npu_type_b    = */ NPU_TYPE_INT8,
            /* .npu_type_c    = */ NPU_TYPE_INT32,
            /* .mm_type       = */ RKNN_INT8_MM_INT8_TO_INT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 32,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NORM
        },
        {
            /* .pipeline_name = */ "W8A8_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT8,
            /* .npu_type_b    = */ NPU_TYPE_INT8,
            /* .npu_type_c    = */ NPU_TYPE_INT32,
            /* .mm_type       = */ RKNN_INT8_MM_INT8_TO_INT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 32,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NORM
        },
        {
            /* .pipeline_name = */ "W4A4_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false,
            /* .ac_layout     = */ w4a4_ac_layout
        },
        {
            /* .pipeline_name = */ "W4A4_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ w4a4_ac_layout
        },
        {
            /* .pipeline_name = */ "W4A8_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NATIVE,
            /* .a_digits      = */ 2
        },
        {
            /* .pipeline_name = */ "W4A12_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NATIVE,
            /* .a_digits      = */ 3
        }
    };

    // Assigning custom variables
    rk3588_config.use_custom_pattern = use_custom_pattern;
    rk3588_config.custom_hybrid_pattern = custom_pattern;

    // Defining default quantization sequences for each supported ggml_type
    rk3588_config.default_patterns[(int)GGML_TYPE_F16]  = {"W16A16_STANDARD"};
    // RKNPU_LMHEAD_W4 (default 1): a Q8_0 LM head on W4A4 (see resolve_op_support); the backend then
    // re-scores the near-top logits exactly from the Q8_0 bytes (decode research #1r)
    static const bool lmhead_w4 = []() {
        const char* e = std::getenv("RKNPU_LMHEAD_W4");
        return e == nullptr || std::atoi(e) != 0;
    }();
    rk3588_config.lmhead_w4 = lmhead_w4;
    rk3588_config.default_patterns[(int)GGML_TYPE_Q8_0] = {"W8A8_STANDARD"};
    // BF16 weights (Gemma-4's per_layer_model_proj, 2560x10752) otherwise
    // run on the CPU, where ggml has no SIMD bf16 GEMM: at pp512 that one
    // tensor was a third of all CPU samples. int8 per-channel is the
    // pipeline that measures ~2% from CPU quality on every model tried.
    rk3588_config.default_patterns[(int)GGML_TYPE_BF16] = {"W8A8_STANDARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q6_K] = {"W8A8_STANDARD", "W4A4_HADAMARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q4_0] = {"W4A4_HADAMARD"};

    device_configs["RK3588"] = rk3588_config;

    // --- Define RK3576 Configuration (Placeholder) ---
    // Rknpu2DeviceConfig rk3576_config;
    // ... fill config for RK3576 ...
    // device_configs["RK3576"] = rk3576_config;

    // --- Define RK3566 Configuration (Placeholder) ---
    // Rknpu2DeviceConfig rk3566_config;
    // ... fill config for RK3566 ...
    // device_configs["RK3566"] = rk3566_config;

    // Select a default device
    if (!device_configs.empty()) {
        select_device(device_configs.begin()->first);
    }
}

bool Rknpu2ConfigManager::select_device(const std::string& device_name) {
    auto it = device_configs.find(device_name);
    if (it != device_configs.end()) {
        current_config = &it->second;
        return true;
    }
    return false;
}

const Rknpu2DeviceConfig& Rknpu2ConfigManager::get_current_config() const {
    GGML_ASSERT(current_config != nullptr && "No device configuration selected or available.");
    return *current_config;
}

} // namespace rknpu2_configuration
