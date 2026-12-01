// Dumps the input activations of every weight MUL_MAT of one 512-token prefill, run on the CPU,
// for the W4A4 simulator (w4a4-sim.cpp). One file per weight: <out>/<weight name>.act with header
// int32 K, int32 rows, then rows x K floats (every STRIDE-th token of the ubatch).
// Build on the board against a CPU build (upstream llama.cpp):
//   g++ -O2 -std=c++17 dump-acts.cpp -I$UP/include -I$UP/ggml/include -L$UP/build/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,$UP/build/bin -o dump-acts
//   ./dump-acts <model.gguf> <text file> <out dir> [text offset]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static const int N_TOK = 512;
static int STRIDE = 4;   // DUMP_STRIDE=1 keeps every token (calibration sets)
static std::string g_out;
static std::set<std::string> g_done;

static bool cb(struct ggml_tensor* t, bool ask, void*) {
    if (t->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor* w = t->src[0];
    const ggml_tensor* x = t->src[1];
    const std::string name = w->name;
    const bool weight = name.rfind("blk.", 0) == 0 || name == "output.weight" || name == "token_embd.weight";
    if (!weight || x->type != GGML_TYPE_F32) return false;
    if (ask) return true;
    if (g_done.count(name)) return true;
    const int64_t K = x->ne[0], rows = x->ne[1] * x->ne[2] * x->ne[3];
    std::vector<float> all(K * rows);
    ggml_backend_tensor_get(x, all.data(), 0, ggml_nbytes(x));   // contiguous F32 in the graphs used here
    const int32_t k32 = (int32_t)K, r32 = (int32_t)((rows + STRIDE - 1) / STRIDE);
    FILE* f = fopen((g_out + "/" + name + ".act").c_str(), "wb");
    fwrite(&k32, 4, 1, f); fwrite(&r32, 4, 1, f);
    for (int64_t r = 0; r < rows; r += STRIDE) fwrite(all.data() + r * K, sizeof(float), K, f);
    fclose(f);
    g_done.insert(name);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf text out_dir [offset]\n", argv[0]); return 2; }
    g_out = argv[3];
    if (const char* e = std::getenv("DUMP_STRIDE")) STRIDE = std::max(1, atoi(e));
    const size_t off = argc > 4 ? std::stoul(argv[4]) : 100000;
    std::ifstream in(argv[2]); std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str().substr(off, 8000);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = N_TOK; cp.n_batch = N_TOK; cp.n_ubatch = N_TOK; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tok(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int)text.size(), tok.data(), (int)tok.size(), true, false);
    if (n < N_TOK) { fprintf(stderr, "only %d tokens\n", n); return 1; }
    if (llama_decode(ctx, llama_batch_get_one(tok.data(), N_TOK)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    printf("dumped %zu weights' activations to %s\n", g_done.size(), g_out.c_str());
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
