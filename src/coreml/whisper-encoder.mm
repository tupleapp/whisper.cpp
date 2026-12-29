#if !__has_feature(objc_arc)
#error This file must be compiled with automatic reference counting enabled (-fobjc-arc)
#endif

#import "whisper-encoder.h"
#import "whisper-encoder-impl.h"

#import <CoreML/CoreML.h>

#include <stdio.h>
#include <stdlib.h>

#if __cplusplus
extern "C" {
#endif

struct whisper_coreml_context {
    const void * data;
};

struct whisper_coreml_context * whisper_coreml_init(const char * path_model) {
    NSString * path_model_str = [[NSString alloc] initWithUTF8String:path_model];

    NSURL * url_model = [NSURL fileURLWithPath: path_model_str];

    // select which device to run the Core ML model on
    MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
    // config.computeUnits = MLComputeUnitsCPUAndGPU;
    //config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    config.computeUnits = MLComputeUnitsAll;

    const void * data = CFBridgingRetain([[whisper_encoder_impl alloc] initWithContentsOfURL:url_model configuration:config error:nil]);

    if (data == NULL) {
        return NULL;
    }

    whisper_coreml_context * ctx = new whisper_coreml_context;

    ctx->data = data;

    return ctx;
}

void whisper_coreml_free(struct whisper_coreml_context * ctx) {
    CFRelease(ctx->data);
    delete ctx;
}

static void whisper_coreml_set_error(char * error, size_t error_size, NSString * message) {
    snprintf(error, error_size, "%s", message.UTF8String);
}

bool whisper_coreml_encode(
        const whisper_coreml_context * ctx,
                             int64_t   n_ctx,
                             int64_t   n_mel,
                               float * mel,
                               float * out,
                                char * error,
                              size_t   error_size) {
    @autoreleasepool {
        NSError * err = nil;
        MLMultiArray * inMultiArray = [
            [MLMultiArray alloc] initWithDataPointer: mel
                                               shape: @[@1, @(n_mel), @(n_ctx)]
                                            dataType: MLMultiArrayDataTypeFloat32
                                             strides: @[@(n_ctx*n_mel), @(n_ctx), @1]
                                         deallocator: nil
                                               error: &err
        ];
        if (!inMultiArray) {
            whisper_coreml_set_error(error, error_size, err.localizedDescription ?: @"input array not created");
            return false;
        }

        whisper_encoder_implOutput * outCoreML = nil;
        @try {
            outCoreML = [(__bridge id) ctx->data predictionFromLogmel_data:inMultiArray error:&err];
        } @catch (NSException * exception) {
            whisper_coreml_set_error(error, error_size, [NSString stringWithFormat:@"%@: %@", exception.name, exception.reason]);
            return false;
        }
        MLMultiArray * output = outCoreML.output;
        const void * output_data = output ? output.dataPointer : nullptr;
        if (!output_data) {
            whisper_coreml_set_error(error, error_size, err.localizedDescription ?: @"no output");
            return false;
        }

        memcpy(out, output_data, output.count * sizeof(float));
    }

    return true;
}

#if __cplusplus
}
#endif
