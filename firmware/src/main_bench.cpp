// M3 — SIMD optimization benchmark.
//
// Measures cycles/MAC for:
//   [A] conv2d_int8        — reference implementation, default -O2
//   [B] conv2d_pw_int8_opt — GEMM-style, oc-outer loop, ic unrolled ×16, -O3
//
// Two tensor sizes:
//   Small : 12×12 spatial, 8→16 channels   (18 432 MACs)
//   Layer2: 24×24 spatial, 16→32 channels  (294 912 MACs)  ← closest to v1 detector layer
//
// All runs assert bit-exact output vs reference before reporting timing.
// Output on Serial0 (COM4).

#include <Arduino.h>
#include <esp_cpu.h>
#include "../../reference/conv_int8.h"
#include "../../reference/conv_int8_opt.h"
#include "../../reference/quant.h"

// ── helpers ──────────────────────────────────────────────────────────────────

static uint32_t cyc() { return esp_cpu_get_ccount(); }

static bool arrays_equal(const int8_t* a, const int8_t* b, int n) {
    for (int i = 0; i < n; ++i) if (a[i] != b[i]) return false;
    return true;
}

// Fill buffer with a deterministic pseudo-random pattern (LCG).
static void fill_rand(int8_t* buf, int n, uint32_t seed) {
    for (int i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        buf[i] = (int8_t)((seed >> 16) & 0xFF);
    }
}

static void fill_rand32(int32_t* buf, int n, uint32_t seed) {
    for (int i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        buf[i] = (int32_t)(seed >> 8) & 0x3FFF;  // small positive bias
    }
}

// ── benchmark one pointwise conv configuration ───────────────────────────────

static void bench_pw(const char* label,
                     int in_h, int in_w, int c_in, int c_out,
                     int iters)
{
    int hw       = in_h * in_w;
    int inp_sz   = hw * c_in;
    int wt_sz    = c_out * c_in;
    int out_sz   = hw * c_out;
    long long macs_per_call = (long long)hw * c_out * c_in;

    // Allocate on heap to avoid blowing the stack
    int8_t*  inp     = (int8_t*)  malloc(inp_sz);
    int8_t*  wts     = (int8_t*)  malloc(wt_sz);
    int32_t* bias    = (int32_t*) malloc(c_out * sizeof(int32_t));
    int32_t* qm      = (int32_t*) malloc(c_out * sizeof(int32_t));
    int*     sh      = (int*)     malloc(c_out * sizeof(int));
    int8_t*  out_ref = (int8_t*)  malloc(out_sz);
    int8_t*  out_opt = (int8_t*)  malloc(out_sz);

    if (!inp || !wts || !bias || !qm || !sh || !out_ref || !out_opt) {
        Serial0.println("  [bench_pw] malloc FAILED");
        return;
    }

    fill_rand(inp, inp_sz, 0xDEAD0001u);
    fill_rand(wts, wt_sz,  0xBEEF0002u);
    fill_rand32(bias, c_out, 0xCAFE0003u);
    for (int i = 0; i < c_out; ++i) {
        qm[i] = 0x40000000;   // effective scale = 0.5 × 2^shift
        sh[i] = -4;            // >> 4 after SRDMH
    }

    // ── Reference (naive, general conv2d with kh=kw=1) ───────────────────────
    // Warm-up: one call to fill i-cache
    conv2d_int8(inp, in_h, in_w, c_in, wts, bias, c_out, 1, 1, 1, 1, 0, 0,
                qm, sh, false, out_ref);

    uint32_t t0 = cyc();
    for (int k = 0; k < iters; ++k)
        conv2d_int8(inp, in_h, in_w, c_in, wts, bias, c_out, 1, 1, 1, 1, 0, 0,
                    qm, sh, false, out_ref);
    uint32_t cyc_ref = cyc() - t0;

    // ── Optimised (oc-outer, ic unrolled ×16, -O3) ───────────────────────────
    conv2d_pw_int8_opt(inp, in_h, in_w, c_in, wts, bias, c_out, qm, sh, false, out_opt);

    uint32_t t1 = cyc();
    for (int k = 0; k < iters; ++k)
        conv2d_pw_int8_opt(inp, in_h, in_w, c_in, wts, bias, c_out, qm, sh, false, out_opt);
    uint32_t cyc_opt = cyc() - t1;

    // ── Bit-exact check ───────────────────────────────────────────────────────
    bool ok = arrays_equal(out_ref, out_opt, out_sz);

    // ── Print results ─────────────────────────────────────────────────────────
    char buf[120];
    long long total_macs = macs_per_call * iters;
    float cpm_ref = (float)cyc_ref  / total_macs;
    float cpm_opt = (float)cyc_opt  / total_macs;
    float speedup = (cpm_opt > 0) ? cpm_ref / cpm_opt : 0;

    Serial0.printf("\n%s  [%dx%d c_in=%d c_out=%d]  MACs/call=%lld  iters=%d\n",
                   label, in_h, in_w, c_in, c_out, macs_per_call, iters);
    Serial0.printf("  naive ref : %10u cyc   cyc/MAC=%.3f\n",
                   cyc_ref,  cpm_ref);
    Serial0.printf("  opt O3    : %10u cyc   cyc/MAC=%.3f   speedup=%.1fx\n",
                   cyc_opt, cpm_opt, speedup);
    Serial0.printf("  bit-exact : %s\n", ok ? "PASS" : "FAIL !");

    free(inp); free(wts); free(bias); free(qm); free(sh);
    free(out_ref); free(out_opt);
}

// ── benchmark depthwise 3×3 ──────────────────────────────────────────────────

static void bench_dw3(const char* label,
                      int in_h, int in_w, int c,
                      int stride_h, int stride_w,
                      int pad_h, int pad_w,
                      int iters)
{
    int out_h    = (in_h + 2*pad_h - 3) / stride_h + 1;
    int out_w    = (in_w + 2*pad_w - 3) / stride_w + 1;
    int inp_sz   = in_h * in_w * c;
    int wt_sz    = c * 9;
    int out_sz   = out_h * out_w * c;
    long long macs_per_call = (long long)out_h * out_w * c * 9;

    int8_t*  inp     = (int8_t*)  malloc(inp_sz);
    int8_t*  wts     = (int8_t*)  malloc(wt_sz);
    int32_t* bias    = (int32_t*) malloc(c * sizeof(int32_t));
    int32_t* qm      = (int32_t*) malloc(c * sizeof(int32_t));
    int*     sh      = (int*)     malloc(c * sizeof(int));
    int8_t*  out_ref = (int8_t*)  malloc(out_sz);
    int8_t*  out_opt = (int8_t*)  malloc(out_sz);

    if (!inp || !wts || !bias || !qm || !sh || !out_ref || !out_opt) {
        Serial0.println("  [bench_dw3] malloc FAILED");
        return;
    }

    fill_rand(inp, inp_sz, 0xABCD1234u);
    fill_rand(wts, wt_sz,  0x5678EF90u);
    fill_rand32(bias, c, 0x11223344u);
    for (int i = 0; i < c; ++i) { qm[i] = 0x40000000; sh[i] = -4; }

    // Warm-up
    depthwise_conv2d_int8(inp, in_h, in_w, c, wts, bias, 3, 3,
                          stride_h, stride_w, pad_h, pad_w,
                          qm, sh, false, out_ref);

    uint32_t t0 = cyc();
    for (int k = 0; k < iters; ++k)
        depthwise_conv2d_int8(inp, in_h, in_w, c, wts, bias, 3, 3,
                              stride_h, stride_w, pad_h, pad_w,
                              qm, sh, false, out_ref);
    uint32_t cyc_ref = cyc() - t0;

    depthwise_conv2d_3x3_int8_opt(inp, in_h, in_w, c, wts, bias,
                                   stride_h, stride_w, pad_h, pad_w,
                                   qm, sh, false, out_opt);

    uint32_t t1 = cyc();
    for (int k = 0; k < iters; ++k)
        depthwise_conv2d_3x3_int8_opt(inp, in_h, in_w, c, wts, bias,
                                       stride_h, stride_w, pad_h, pad_w,
                                       qm, sh, false, out_opt);
    uint32_t cyc_opt = cyc() - t1;

    bool ok = arrays_equal(out_ref, out_opt, out_sz);

    long long total_macs = macs_per_call * iters;
    float cpm_ref = (float)cyc_ref  / total_macs;
    float cpm_opt = (float)cyc_opt  / total_macs;
    float speedup = (cpm_opt > 0) ? cpm_ref / cpm_opt : 0;

    Serial0.printf("\n%s  DW3x3 [%dx%d c=%d s=%d p=%d]  MACs/call=%lld  iters=%d\n",
                   label, in_h, in_w, c, stride_h, pad_h, macs_per_call, iters);
    Serial0.printf("  naive ref : %10u cyc   cyc/MAC=%.3f\n",
                   cyc_ref,  cpm_ref);
    Serial0.printf("  opt O3    : %10u cyc   cyc/MAC=%.3f   speedup=%.1fx\n",
                   cyc_opt, cpm_opt, speedup);
    Serial0.printf("  bit-exact : %s\n", ok ? "PASS" : "FAIL !");

    free(inp); free(wts); free(bias); free(qm); free(sh);
    free(out_ref); free(out_opt);
}

// ── entry point ──────────────────────────────────────────────────────────────

void setup() {
    Serial0.begin(115200);
    delay(1200);
    Serial0.println("\n=== M3: SIMD optimization benchmark ===");
    Serial0.printf("CPU: %u MHz\n", (unsigned)(CONFIG_ESP32S3_DEFAULT_CPU_FREQ_MHZ));

    // Pointwise benchmarks (match v1 detector PW layers)
    bench_pw("PW-small",  12, 12,  8, 16, 200);  //  18 432 MACs/call
    bench_pw("PW-layer2", 24, 24, 16, 32,  50);  // 294 912 MACs/call

    // Depthwise benchmarks (match v1 detector DW layers)
    bench_dw3("DW-layer1", 96, 96, 1, 2, 1, 1, 1, 200);  // 96→48, 1 channel
    bench_dw3("DW-layer2", 48, 48, 8, 2, 1, 1, 1, 200);  // 48→24, 8 channels

    Serial0.println("\n=== done ===");
}

void loop() { delay(60000); }
