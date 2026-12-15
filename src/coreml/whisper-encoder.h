// Wrapper of the Core ML Whisper Encoder model
//
// Code is derived from the work of Github user @wangchou
// ref: https://github.com/wangchou/callCoreMLFromCpp

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if __cplusplus
extern "C" {
#endif

struct whisper_coreml_context;

struct whisper_coreml_context * whisper_coreml_init(const char * path_model);
void whisper_coreml_free(struct whisper_coreml_context * ctx);

// Returns false, with the reason in error, when Core ML can't run the encoder.
// Core ML reports some failures by raising an Objective-C exception, which
// this catches so it can't unwind through whisper's C++ frames.
bool whisper_coreml_encode(
        const whisper_coreml_context * ctx,
                             int64_t   n_ctx,
                             int64_t   n_mel,
                               float * mel,
                               float * out,
                                char * error,
                              size_t   error_size);

#if __cplusplus
}
#endif
