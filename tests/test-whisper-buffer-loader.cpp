#include "whisper.h"
#include "ggml.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

struct buffer_source {
    const std::vector<uint8_t> & data;
    size_t pos;
};

static size_t buffer_read(void * ctx, void * output, size_t read_size) {
    auto * src = (buffer_source *) ctx;
    const size_t n = std::min(read_size, src->data.size() - src->pos);
    memcpy(output, src->data.data() + src->pos, n);
    src->pos += n;
    return n;
}

static bool buffer_eof(void * ctx) {
    auto * src = (buffer_source *) ctx;
    return src->pos >= src->data.size();
}

static void buffer_close(void *) {}

static std::vector<uint8_t> read_file(const char * path) {
    std::ifstream f(path, std::ios::binary);
    assert(f);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static void append_i32(std::vector<uint8_t> & data, int32_t v) {
    const auto * p = (const uint8_t *) &v;
    data.insert(data.end(), p, p + sizeof(v));
}

static std::vector<uint8_t> with_n_vocab(std::vector<uint8_t> model, int32_t n_vocab) {
    memcpy(model.data() + 1 * sizeof(int32_t), &n_vocab, sizeof(n_vocab));
    return model;
}

static std::vector<uint8_t> with_tensor_header(std::vector<uint8_t> model, const std::string & name, int32_t n_dims, const std::vector<int32_t> & shape, int32_t ttype) {
    append_i32(model, n_dims);
    append_i32(model, (int32_t) name.size());
    append_i32(model, ttype);
    for (int32_t ne : shape) {
        append_i32(model, ne);
    }
    model.insert(model.end(), name.begin(), name.end());
    return model;
}

// A 1-d tensor header followed by its f32 data: n_dims, name length, ttype, ne[0], name, data.
static std::vector<uint8_t> with_tensor(std::vector<uint8_t> model, const std::string & name, int32_t ne0, int32_t ttype) {
    model = with_tensor_header(std::move(model), name, 1, { ne0 }, ttype);
    model.resize(model.size() + ne0 * sizeof(float));
    return model;
}

static whisper_context * load_whisper(const std::vector<uint8_t> & model) {
    buffer_source src = { model, 0 };
    whisper_model_loader loader = { &src, buffer_read, buffer_eof, buffer_close };
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    return whisper_init_with_params(&loader, cparams);
}

static whisper_vad_context * load_vad(const std::vector<uint8_t> & model) {
    buffer_source src = { model, 0 };
    whisper_model_loader loader = { &src, buffer_read, buffer_eof, buffer_close };
    struct whisper_vad_context_params vparams = whisper_vad_default_context_params();
    vparams.use_gpu = false;
    return whisper_vad_init_with_params(&loader, vparams);
}

int main() {
    struct whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;

    struct whisper_context * ctx_empty = whisper_init_from_buffer_with_params(nullptr, 1, cparams);
    assert(ctx_empty == nullptr);

    uint8_t truncated[8] = { 0 };
    struct whisper_context * ctx_trunc = whisper_init_from_buffer_with_params(truncated, sizeof(truncated), cparams);
    assert(ctx_trunc == nullptr);

    // Tensor types outside [0, GGML_TYPE_COUNT) must be rejected before they index ggml's type
    // table (CVE-2026-110810). Each tensor's name and shape are valid, so only its type is wrong.
    std::string log;
    whisper_log_set([](ggml_log_level, const char * text, void * user_data) {
        *(std::string *) user_data += text;
    }, &log);

    // The test model holds the hparams, mel filters and vocab but no tensors.
    std::vector<uint8_t> whisper_model = read_file(WHISPER_MODEL_PATH);
    int32_t n_audio_state;
    memcpy(&n_audio_state, whisper_model.data() + 3 * sizeof(int32_t), sizeof(n_audio_state));

    // The VAD test model is complete; a repeated tensor at the end is read like any other.
    const std::vector<uint8_t> vad_model = read_file(VAD_MODEL_PATH);

    for (int32_t ttype : { -1, (int32_t) GGML_TYPE_COUNT, INT32_MAX }) {
        log.clear();
        assert(load_whisper(with_tensor(whisper_model, "encoder.ln_post.weight", n_audio_state, ttype)) == nullptr);
        assert(log.find("invalid ttype " + std::to_string(ttype)) != std::string::npos);

        log.clear();
        assert(load_vad(with_tensor(vad_model, "_model.decoder.decoder.2.bias", 1, ttype)) == nullptr);
        assert(log.find("invalid ttype " + std::to_string(ttype)) != std::string::npos);
    }

    // Tensor headers with invalid dimension counts must be rejected by both loaders.
    for (int32_t n_dims : { -1, 5 }) {
        log.clear();
        assert(load_whisper(with_tensor_header(whisper_model, "encoder.ln_post.weight", n_dims, {}, GGML_TYPE_F32)) == nullptr);
        assert(log.find("invalid n_dims " + std::to_string(n_dims)) != std::string::npos);

        log.clear();
        assert(load_vad(with_tensor_header(vad_model, "_model.encoder.0.reparam_conv.weight", n_dims, {}, GGML_TYPE_F16)) == nullptr);
        assert(log.find("invalid n_dims " + std::to_string(n_dims)) != std::string::npos);
    }

    // The element count and shape checks are distinct: a wrong count must be rejected
    // before reading tensor data, while a matching count with a wrong shape must also fail.
    log.clear();
    assert(load_whisper(with_tensor_header(whisper_model, "encoder.ln_post.weight", 1, { n_audio_state + 1 }, GGML_TYPE_F32)) == nullptr);
    assert(log.find("has wrong size in model file") != std::string::npos);
    log.clear();
    assert(load_whisper(with_tensor_header(whisper_model, "encoder.ln_post.weight", 2, { 1, n_audio_state }, GGML_TYPE_F32)) == nullptr);
    assert(log.find("has wrong shape in model file") != std::string::npos);

    log.clear();
    assert(load_vad(with_tensor_header(vad_model, "_model.encoder.0.reparam_conv.weight", 3, { 3, 129, 127 }, GGML_TYPE_F16)) == nullptr);
    assert(log.find("has wrong size in model file") != std::string::npos);
    log.clear();
    assert(load_vad(with_tensor_header(vad_model, "_model.encoder.0.reparam_conv.weight", 3, { 129, 3, 128 }, GGML_TYPE_F16)) == nullptr);
    assert(log.find("has wrong shape in model file") != std::string::npos);

    // Vocab sizes at or below token_beg must be rejected so special token ids remain valid
    // indices into the logits buffer (ggml-org/whisper.cpp#4097).
    for (int32_t bad_n_vocab : { -1, 0, 100, 50363 }) {
        log.clear();
        assert(load_whisper(with_n_vocab(whisper_model, bad_n_vocab)) == nullptr);
        assert(log.find("must be greater than token_beg") != std::string::npos);
    }

    // The multilingual shift makes n_vocab <= token_beg unreachable in this branch.
    whisper_context * multilingual = whisper_init_from_buffer_with_params_no_state(whisper_model.data(), whisper_model.size(), cparams);
    assert(multilingual != nullptr);
    assert(whisper_is_multilingual(multilingual) == 1);
    const int32_t n_vocab = whisper_n_vocab(multilingual);
    assert(n_vocab == 51865);
    assert(whisper_token_beg(multilingual) == n_vocab - 1501);
    const int32_t n_text_state = whisper_model_n_text_state(multilingual);
    whisper_free(multilingual);

    log.clear();
    assert(load_whisper(with_tensor_header(whisper_model, "decoder.token_embedding.weight", 2, { n_text_state, n_vocab - 1 }, GGML_TYPE_F16)) == nullptr);
    assert(log.find("tensor 'decoder.token_embedding.weight' has wrong size in model file") != std::string::npos);

    whisper_log_set(nullptr, nullptr);

    printf("test-whisper-buffer-loader: OK\n");
    return 0;
}
