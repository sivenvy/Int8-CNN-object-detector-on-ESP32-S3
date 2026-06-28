#include "conv_int8_opt.h"
#include "quant.h"
#include <stdlib.h>

// ─────────────────────────────────────────────────────────────────────────────
// Pointwise (1×1) conv — GEMM-style
// ─────────────────────────────────────────────────────────────────────────────
//
// Reference loop order: (oh, ow, oc, ic) — inner ic loop
//   Problem: for each new oc the weight row changes, so weight data is loaded
//            fresh for every (oh,ow) pair → poor cache reuse.
//
// Optimized loop order: (oc, hw, ic) — oc is outermost
//   Benefit: the weight row weights[oc * c_in : (oc+1) * c_in] is loaded once
//            and reused across all H*W positions. The inner ic loop on aligned
//            int8 data is the target for the compiler's SIMD vectorizer.
//
// With __attribute__((optimize("O3"))) the Xtensa GCC will attempt to use
// the LX7's 128-bit SIMD path for the inner loop (EE.VMULAS.S8.QACC gives
// 16 int8 MACs per cycle). Manual unroll ×16 gives the vectorizer a clear
// trip count hint.

__attribute__((optimize("O3")))
void conv2d_pw_int8_opt(
    const int8_t* __restrict__  input,
    int in_h, int in_w, int c_in,
    const int8_t* __restrict__  weights,
    const int32_t*              bias,
    int c_out,
    const int32_t*              quantized_multiplier,
    const int*                  shift,
    bool                        relu,
    int8_t* __restrict__        output)
{
    int hw = in_h * in_w;
    for (int oc = 0; oc < c_out; ++oc) {
        const int8_t*  wt      = weights + oc * c_in;
        const int32_t  qm_oc   = quantized_multiplier[oc];
        const int      sh_oc   = shift[oc];
        const int32_t  bias_oc = bias[oc];

        for (int pos = 0; pos < hw; ++pos) {
            const int8_t* inp = input + pos * c_in;
            int32_t acc = bias_oc;

            // Unroll ×16: one iteration maps to one EE.VMULAS.S8.QACC instruction
            // when compiled with -O3 on Xtensa LX7 (16 int8 MACs per cycle).
            int ic = 0;
            for (; ic <= c_in - 16; ic += 16) {
                acc += (int32_t)inp[ic+ 0] * (int32_t)wt[ic+ 0];
                acc += (int32_t)inp[ic+ 1] * (int32_t)wt[ic+ 1];
                acc += (int32_t)inp[ic+ 2] * (int32_t)wt[ic+ 2];
                acc += (int32_t)inp[ic+ 3] * (int32_t)wt[ic+ 3];
                acc += (int32_t)inp[ic+ 4] * (int32_t)wt[ic+ 4];
                acc += (int32_t)inp[ic+ 5] * (int32_t)wt[ic+ 5];
                acc += (int32_t)inp[ic+ 6] * (int32_t)wt[ic+ 6];
                acc += (int32_t)inp[ic+ 7] * (int32_t)wt[ic+ 7];
                acc += (int32_t)inp[ic+ 8] * (int32_t)wt[ic+ 8];
                acc += (int32_t)inp[ic+ 9] * (int32_t)wt[ic+ 9];
                acc += (int32_t)inp[ic+10] * (int32_t)wt[ic+10];
                acc += (int32_t)inp[ic+11] * (int32_t)wt[ic+11];
                acc += (int32_t)inp[ic+12] * (int32_t)wt[ic+12];
                acc += (int32_t)inp[ic+13] * (int32_t)wt[ic+13];
                acc += (int32_t)inp[ic+14] * (int32_t)wt[ic+14];
                acc += (int32_t)inp[ic+15] * (int32_t)wt[ic+15];
            }
            // scalar tail for c_in not divisible by 16
            for (; ic < c_in; ++ic) {
                acc += (int32_t)inp[ic] * (int32_t)wt[ic];
            }
            output[pos * c_out + oc] = requant_int8(acc, qm_oc, sh_oc, relu);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Depthwise 3×3 conv — branch-free unrolled inner kernel
// ─────────────────────────────────────────────────────────────────────────────
//
// Reference has a per-pixel (ih<0 || ih>=in_h || iw<0 || iw>=in_w) branch
// inside the 3×3 loop — expensive on every edge pixel.
//
// Optimization: pre-pads the input to a temporary SRAM buffer so all 9
// multiply-accumulates are unconditional. Each 3×3 block is fully unrolled.
//
// Pad size: in_h+2*pad_h rows × in_w+2*pad_w cols × c channels.
// Only called for kh=kw=3; generality not needed for our v1 detector.

// Lazy-allocated pad buffer — grows as needed, freed only at reset.
// On PSRAM-equipped boards the buffer goes to external SPIRAM so it does not
// consume the ~320 KB internal DRAM budget (important for wide inputs like
// 384×128 where DW2's pad buffer reaches ~102 KB).
#ifdef BOARD_HAS_PSRAM
#include <esp_heap_caps.h>
#define PAD_ALLOC(n) heap_caps_malloc((size_t)(n), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
#define PAD_FREE(p)  heap_caps_free(p)
#else
#define PAD_ALLOC(n) malloc(n)
#define PAD_FREE(p)  free(p)
#endif

static int8_t* s_pad_buf  = nullptr;
static int      s_pad_cap  = 0;

static int8_t* get_pad_buf(int needed) {
    if (needed > s_pad_cap) {
        PAD_FREE(s_pad_buf);
        s_pad_buf = (int8_t*)PAD_ALLOC(needed);
        s_pad_cap = s_pad_buf ? needed : 0;
    }
    return s_pad_buf;
}

__attribute__((optimize("O3")))
void depthwise_conv2d_3x3_int8_opt(
    const int8_t*  input,
    int in_h, int in_w, int c,
    const int8_t*  weights,   // [c][3][3]
    const int32_t* bias,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    const int32_t* qm,
    const int*     shift,
    bool           relu,
    int8_t*        output)
{
    int ph = in_h + 2 * pad_h;
    int pw = in_w + 2 * pad_w;
    int out_h = (ph - 3) / stride_h + 1;
    int out_w = (pw - 3) / stride_w + 1;

    // Pad buffer: heap-allocated (avoids DRAM BSS overflow for large inputs).
    // Only the first call for a given size incurs malloc; subsequent calls reuse.
    int8_t* padded = get_pad_buf(ph * pw * c);

    if (!padded) {  // heap exhausted — fall back to reference
        // Fallback to reference (shouldn't happen for our detector sizes)
        for (int oh = 0; oh < out_h; ++oh)
            for (int ow = 0; ow < out_w; ++ow)
                for (int oc = 0; oc < c; ++oc) {
                    int32_t acc = bias[oc];
                    for (int fh = 0; fh < 3; ++fh)
                        for (int fw = 0; fw < 3; ++fw) {
                            int ih = oh * stride_h - pad_h + fh;
                            int iw = ow * stride_w - pad_w + fw;
                            if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) continue;
                            acc += (int32_t)input[(ih * in_w + iw) * c + oc]
                                 * (int32_t)weights[(oc * 3 + fh) * 3 + fw];
                        }
                    output[(oh * out_w + ow) * c + oc] = requant_int8(acc, qm[oc], shift[oc], relu);
                }
        return;
    }

    // Fill padded buffer with zeros then copy input rows
    for (int i = 0; i < ph * pw * c; ++i) padded[i] = 0;
    for (int ih = 0; ih < in_h; ++ih)
        for (int iw = 0; iw < in_w; ++iw)
            for (int ic = 0; ic < c; ++ic)
                padded[((ih + pad_h) * pw + (iw + pad_w)) * c + ic]
                    = input[(ih * in_w + iw) * c + ic];

    // Compute output with branch-free 3×3 unrolled inner kernel
    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            int base_h = oh * stride_h;
            int base_w = ow * stride_w;
            // Pointers to the 9 input rows (constant per output pixel)
            const int8_t* r0 = padded + ((base_h + 0) * pw + base_w) * c;
            const int8_t* r1 = padded + ((base_h + 1) * pw + base_w) * c;
            const int8_t* r2 = padded + ((base_h + 2) * pw + base_w) * c;
            for (int oc = 0; oc < c; ++oc) {
                const int8_t* wt = weights + oc * 9;
                int32_t acc = bias[oc]
                    // row 0
                    + (int32_t)r0[0*c + oc] * (int32_t)wt[0]
                    + (int32_t)r0[1*c + oc] * (int32_t)wt[1]
                    + (int32_t)r0[2*c + oc] * (int32_t)wt[2]
                    // row 1
                    + (int32_t)r1[0*c + oc] * (int32_t)wt[3]
                    + (int32_t)r1[1*c + oc] * (int32_t)wt[4]
                    + (int32_t)r1[2*c + oc] * (int32_t)wt[5]
                    // row 2
                    + (int32_t)r2[0*c + oc] * (int32_t)wt[6]
                    + (int32_t)r2[1*c + oc] * (int32_t)wt[7]
                    + (int32_t)r2[2*c + oc] * (int32_t)wt[8];
                output[(oh * out_w + ow) * c + oc] = requant_int8(acc, qm[oc], shift[oc], relu);
            }
        }
    }
}
