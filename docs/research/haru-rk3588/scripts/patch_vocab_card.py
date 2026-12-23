"""A corpus subvocabulary (HARU_VOCAB=corpus:...) also keeps the tokens of the conversation's character card: the
character's name is the first word a text corpus lacks. The rows are gathered again when the card changes.

usage: patch_vocab_card.py <speech.cpp>/src/families/haru/dialogue.cpp   (after patch_vocab_corpus.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "g_card_tokens" in s:
    print("already patched")
    sys.exit(0)

a = "/** The subvocabulary of HARU_VOCAB, built at its first use, or null without it. */"
assert s.count(a) == 1
s = s.replace(a, """/** The tokens of the conversation's character card, which a corpus subvocabulary also keeps (the name above all). */
std::vector<int32_t> g_card_tokens, g_built_card_tokens;

""" + a)

a = """    if (!mode || !*mode) return nullptr;
    if (built) return &sub;
    built = true;"""
assert s.count(a) == 1
s = s.replace(a, """    if (!mode || !*mode) return nullptr;
    if (built && g_built_card_tokens == g_card_tokens) return &sub;
    if (built) {   // another card: the rows are gathered again
        ggml_backend_buffer_free(sub.buffer);
        ggml_free(sub.ctx);
        sub = Subvocabulary();
    }
    built = true;
    g_built_card_tokens = g_card_tokens;""")

a = """        for (int32_t t : {ids.pad, ids.eop, ids.eos}) keep[(size_t) t] = 1;"""
assert s.count(a) == 1
s = s.replace(a, a + """
        for (int32_t t : g_card_tokens) {
            if (t >= 0 && t < (int32_t) sub.vocabulary) keep[(size_t) t] = 1;
        }""")

a = """    if (s.max_frames < 1) throw Error(Fault::OutOfRange, "a conversation runs one frame at least", "max_frames");"""
assert s.count(a) == 1
s = s.replace(a, a + """
    g_card_tokens = card;""")
open(p, "w").write(s)
print("patched")
