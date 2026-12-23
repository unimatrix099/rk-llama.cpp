"""HARU_VOCAB=corpus:<text file>: Haru's text logits over the tokens a text corpus uses.

Added to patch_vocab.py's modes. The subvocabulary is the tokens of the corpus's lines (the model's own tokenizer),
every token whose text is at most three ASCII characters (so that any word can still be spelled from pieces), and
the pad, end-of-padding and end-of-sequence tokens. The list is cached beside the corpus as <text file>.haru-vocab.

usage: patch_vocab_corpus.py <speech.cpp>/src/families/haru/dialogue.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "corpus:" in s:
    print("already patched")
    sys.exit(0)

a = '''    if (which != "ascii" && which != "latin" && which != "words") throw Error(Fault::InvalidArgument, "HARU_VOCAB is ascii, latin or words", "HARU_VOCAB");
    ggml_tensor * table = m.tensor("token_embd");
    const int64_t width = table->ne[0];
    sub.vocabulary = table->ne[1];
    for (int32_t t = 0; t < (int32_t) sub.vocabulary; t++) {'''
assert s.count(a) == 1, s.count(a)
s = s.replace(a, '''    const bool corpus = which.rfind("corpus:", 0) == 0;
    if (!corpus && which != "ascii" && which != "latin" && which != "words") {
        throw Error(Fault::InvalidArgument, "HARU_VOCAB is ascii, latin, words or corpus:<text file>", "HARU_VOCAB");
    }
    ggml_tensor * table = m.tensor("token_embd");
    const int64_t width = table->ne[0];
    sub.vocabulary = table->ne[1];
    if (corpus) {
        const std::string path = which.substr(7), cache = path + ".haru-vocab";
        std::vector<char> keep((size_t) sub.vocabulary, 0);
        if (FILE * f = std::fopen(cache.c_str(), "r")) {
            int t = 0;
            while (std::fscanf(f, "%d", &t) == 1) {
                if (t >= 0 && t < (int) sub.vocabulary) keep[(size_t) t] = 1;
            }
            std::fclose(f);
        } else {
            FILE * text = std::fopen(path.c_str(), "r");
            if (!text) throw Error(Fault::Io, "cannot open " + path, "HARU_VOCAB");
            std::vector<char> line(1 << 16);
            while (std::fgets(line.data(), (int) line.size(), text)) {
                std::string l = line.data();
                while (!l.empty() && (l.back() == '\\n' || l.back() == '\\r')) l.pop_back();
                if (l.empty()) continue;
                // a sentence as it stands, and as it follows another (its first word then has the leading space)
                for (const std::string & variant : {l, " " + l}) {
                    for (int32_t t : tokenizer.encode(variant)) keep[(size_t) t] = 1;
                }
            }
            std::fclose(text);
            for (int32_t t = 0; t < (int32_t) sub.vocabulary; t++) {
                const std::string piece = tokenizer.decode({t});
                bool ascii = !piece.empty() && piece.size() <= 3;
                for (size_t i = 0; i < piece.size() && ascii; i++) ascii = (unsigned char) piece[i] < 0x80;
                if (ascii) keep[(size_t) t] = 1;
            }
            if (FILE * f = std::fopen(cache.c_str(), "w")) {
                for (int32_t t = 0; t < (int32_t) sub.vocabulary; t++) {
                    if (keep[(size_t) t]) std::fprintf(f, "%d\\n", t);
                }
                std::fclose(f);
            }
        }
        for (int32_t t : {ids.pad, ids.eop, ids.eos}) keep[(size_t) t] = 1;
        for (int32_t t = 0; t < (int32_t) sub.vocabulary; t++) {
            if (keep[(size_t) t]) sub.tokens.push_back(t);
        }
    }
    for (int32_t t = 0; t < (int32_t) sub.vocabulary && !corpus; t++) {''', 1)
open(p, "w").write(s)
print("patched")
