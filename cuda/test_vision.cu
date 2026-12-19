// Standalone shared library for tests/vision_reference.py. Exercise the
// production entry points and expose one intermediate without changing the ABI.
#include "vision.cuh"

extern "C" const char *nc_test_vision_first(void *ctx, const float *pixels, int width, int height,
                                            uint16_t *out) {
    nc_vision::Image image(*static_cast<nc_vision::Encoder *>(ctx), width, height);
    if (auto *error = image.embed(pixels))
        return error;
    if (auto *error = image.block(0))
        return error;
    return nc_vision::check(cudaMemcpy(out, image.x, image.n * nc_vision::hidden * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost));
}
