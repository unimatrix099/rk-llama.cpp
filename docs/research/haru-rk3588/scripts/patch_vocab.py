"""HARU_VOCAB=ascii|latin: Haru's text logits over the tokens of the conversation's script only.

The logits are the product of the 248,320 x 2,560 embedding table with the hidden state, 675 MB read at every
step (34 ms on the RK3588's CPU). With HARU_VOCAB the product runs over a copy of the rows of the tokens whose
text is ASCII ("ascii") or ASCII and Latin letters with diacritics ("latin"), plus the pad, end-of-padding and
end-of-sequence tokens; every other token gets a logit of -1e30 and is never sampled.

usage: patch_vocab.py <speech.cpp>/src/families/haru/dialogue.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "HARU_VOCAB" in s:
    print("already patched")
    sys.exit(0)

a = '''}  // namespace

void SeededRandomness::normal(float * out, size_t n) {'''
assert s.count(a) == 1
s = s.replace(a, '''/** The rows of the embedding table HARU_VOCAB keeps, as a matrix of their own on the model's device. */
struct Subvocabulary {
    std::vector<int32_t> tokens;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * rows = nullptr;
    int64_t vocabulary = 0;
};

/** The subvocabulary of HARU_VOCAB, built at its first use, or null without it. */
const Subvocabulary * subvocabulary(const ModelFile & m, ggml_backend_t backend, const Qwen2Tokenizer & tokenizer, const TextIds & ids) {
    static const char * mode = std::getenv("HARU_VOCAB");
    static Subvocabulary sub;
    static bool built = false;
    if (!mode || !*mode) return nullptr;
    if (built) return &sub;
    built = true;
    const std::string which = mode;
    if (which != "ascii" && which != "latin") throw Error(Fault::InvalidArgument, "HARU_VOCAB is ascii or latin", "HARU_VOCAB");
    ggml_tensor * table = m.tensor("token_embd");
    const int64_t width = table->ne[0];
    sub.vocabulary = table->ne[1];
    for (int32_t t = 0; t < (int32_t) sub.vocabulary; t++) {
        bool keep = t == ids.pad || t == ids.eop || t == ids.eos;
        if (!keep) {
            const std::string text = tokenizer.decode({t});
            keep = !text.empty();
            for (size_t i = 0; i < text.size() && keep; i++) {
                const unsigned char c = (unsigned char) text[i];
                // UTF-8 leads 0xC2..0xC9 with one continuation byte are U+0080..U+024F: Latin-1 and Latin Extended
                if (c < 0x80) continue;
                if (which == "latin" && c >= 0xC2 && c <= 0xC9 && i + 1 < text.size() && ((unsigned char) text[i + 1] & 0xC0) == 0x80) i++;
                else keep = false;
            }
        }
        if (keep) sub.tokens.push_back(t);
    }
    ggml_init_params params = {ggml_tensor_overhead() * 2, nullptr, true};
    sub.ctx = ggml_init(params);
    if (!sub.ctx) throw Error(Fault::OutOfMemory, "cannot create a ggml context");
    sub.rows = ggml_new_tensor_2d(sub.ctx, table->type, width, (int64_t) sub.tokens.size());
    sub.buffer = ggml_backend_alloc_ctx_tensors(sub.ctx, backend);
    if (!sub.buffer) throw Error(Fault::OutOfMemory, "cannot allocate the subvocabulary's rows");
    const size_t row_bytes = ggml_row_size(table->type, width);
    std::vector<uint8_t> row(row_bytes);
    for (size_t i = 0; i < sub.tokens.size(); i++) {
        ggml_backend_tensor_get(table, row.data(), (size_t) sub.tokens[i] * row_bytes, row_bytes);
        ggml_backend_tensor_set(sub.rows, row.data(), i * row_bytes, row_bytes);
    }
    std::fprintf(stderr, "HARU_VOCAB=%s: logits over %zu of %lld tokens\\n", mode, sub.tokens.size(), (long long) sub.vocabulary);
    return &sub;
}

}  // namespace

void SeededRandomness::normal(float * out, size_t n) {''', 1)

a = '''    ggml_tensor * logits = build_logits(g, m_, hidden);'''
assert s.count(a) == 1
s = s.replace(a, '''    const Subvocabulary * sub = subvocabulary(m_, backend_, *tokenizer_, ids_);
    ggml_tensor * logits = sub ? mul_mat(g.ctx(), sub->rows, hidden) : build_logits(g, m_, hidden);''', 1)

a = '''    std::vector<float> l = Graph::read(logits);
    const std::vector<float> two = Graph::read(silent), z = Graph::read(latent);'''
assert s.count(a) == 1
s = s.replace(a, '''    std::vector<float> l = Graph::read(logits);
    if (sub) {   // the tokens left out are never sampled
        std::vector<float> all((size_t) sub->vocabulary, -1e30f);
        for (size_t i = 0; i < sub->tokens.size(); i++) all[(size_t) sub->tokens[i]] = l[i];
        l.swap(all);
    }
    const std::vector<float> raw_logits = l;
    const std::vector<float> two = Graph::read(silent), z = Graph::read(latent);''', 1)

a = '''        const std::vector<float> raw = (dump || force) ? Graph::read(logits) : std::vector<float>();'''
assert s.count(a) == 1
s = s.replace(a, '''        const std::vector<float> & raw = raw_logits;''', 1)
open(p, "w").write(s)
print("patched")
