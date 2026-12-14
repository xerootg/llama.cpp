#include "ggml-threading.h"
#include "ggml-quants.h"
#include "ggml-kt-trellis.h"
#include <mutex>

std::mutex ggml_critical_section_mutex;

static kt_trellis_lut g_ggml_kt_lut;
static std::once_flag g_ggml_kt_lut_once;

void ggml_critical_section_start() {
    ggml_critical_section_mutex.lock();
}

void ggml_critical_section_end(void) {
    ggml_critical_section_mutex.unlock();
}

const struct kt_trellis_lut * ggml_kt_trellis_get_lut(void) {
    std::call_once(g_ggml_kt_lut_once, []() {
        kt_trellis_lut_init(&g_ggml_kt_lut);
    });
    return &g_ggml_kt_lut;
}
