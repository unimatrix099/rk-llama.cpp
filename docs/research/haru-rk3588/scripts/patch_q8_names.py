"""SPEECH_Q8_NAMES=<regular expression>: the F16 matrices of a model file whose names match are converted to Q8_0
as the file loads (Q8_0 products use the CPU's int8 dot-product kernels and read half the bytes).

For Haru's codec, whose GGUF files keep every codec weight in F16:
    SPEECH_Q8_NAMES='^codec\\.(enc|dec)\\.blk\\.[0-9]+\\.[0-9]+\\.fc[12]\\.weight$'

usage: patch_q8_names.py <speech.cpp>/src/common/model-file.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "SPEECH_Q8_NAMES" in s:
    print("already patched")
    sys.exit(0)

a = '''void ModelFile::allocate(const std::function<ggml_backend_t(const std::string & name)> & place) {'''
assert s.count(a) == 1
s = s.replace(a, '''namespace {

/** Whether SPEECH_Q8_NAMES asks for the F16 matrix `t` named `name` in Q8_0. */
bool wants_q8(const std::string & name, const ggml_tensor * t) {
    static const char * env = std::getenv("SPEECH_Q8_NAMES");
    if (!env || !*env) return false;
    static const std::regex pattern(env);
    return t->type == GGML_TYPE_F16 && ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0 && std::regex_search(name, pattern);
}

}  // namespace

''' + a, 1)

a = '''        ggml_tensor * t = ggml_dup_tensor(kept_[at].get(), ggml_get_tensor(ctx_.get(), name));
        ggml_set_name(t, name);'''
assert s.count(a) == 1
s = s.replace(a, '''        const ggml_tensor * in_file = ggml_get_tensor(ctx_.get(), name);
        ggml_tensor * t = wants_q8(name, in_file) ? ggml_new_tensor_2d(kept_[at].get(), GGML_TYPE_Q8_0, in_file->ne[0], in_file->ne[1])
                                                  : ggml_dup_tensor(kept_[at].get(), in_file);
        ggml_set_name(t, name);''', 1)

a = '''        ggml_tensor * t = it->second;
        const size_t size = ggml_nbytes(t);
        bool read = seek_file(f.get(), data_offset + gguf_get_tensor_offset(gguf_.get(), i));'''
assert s.count(a) == 1
s = s.replace(a, '''        ggml_tensor * t = it->second;
        const ggml_tensor * in_file = ggml_get_tensor(ctx_.get(), name);
        if (t->type != in_file->type) {   // SPEECH_Q8_NAMES: the file's F16 values, quantized to Q8_0
            const size_t count = (size_t) ggml_nelements(in_file);
            std::vector<ggml_fp16_t> half(count);
            std::vector<float> values(count);
            std::vector<uint8_t> q8(ggml_nbytes(t));
            const bool whole_read = seek_file(f.get(), data_offset + gguf_get_tensor_offset(gguf_.get(), i)) &&
                                    std::fread(half.data(), sizeof(ggml_fp16_t), count, f.get()) == count;
            if (!whole_read) throw file_error(std::string("cannot read the tensor ") + name + " of " + path_ + "; the file is shorter than its header says");
            ggml_fp16_to_fp32_row(half.data(), values.data(), (int64_t) count);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), q8.data(), 0, in_file->ne[1], in_file->ne[0], nullptr);
            ggml_backend_tensor_set(t, q8.data(), 0, q8.size());
            continue;
        }
        const size_t size = ggml_nbytes(t);
        bool read = seek_file(f.get(), data_offset + gguf_get_tensor_offset(gguf_.get(), i));''', 1)

if "#include <regex>" not in s:
    s = s.replace("#include <set>", "#include <regex>\n#include <set>", 1)
if "#include <cstdlib>" not in s:
    s = s.replace("#include <cstring>", "#include <cstdlib>\n#include <cstring>", 1)
open(p, "w").write(s)
print("patched")
