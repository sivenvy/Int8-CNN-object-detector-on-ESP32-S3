#include "detector.h"
#include "conv_int8.h"
#include "conv_int8_opt.h"
#include "model_weights.h"
#include <string.h>
#include <stdlib.h>

// ─────────────────────────────────────────────────────────────────────────────
// Intermediate activation buffers (PSRAM)
//
// Input:  384×128×1 = 49 152 bytes
//
// Spatial sizes through the 3× stride-2 DW-sep blocks:
//   DW1+PW1:  384×128×1  → 192×64×8   = 98 304 bytes  ← ACT_MAX
//   DW2+PW2:  192×64×8   →  96×32×16  = 49 152 bytes
//   DW3+PW3:   96×32×16  →  48×16×32  = 24 576 bytes
//   Head:       48×16×32  →  48×16×1   =    768 bytes
//
// ACT_MAX = 98 304.  Two ping-pong buffers × 98 304 = 192 KB.
// Internal DRAM budget is ~320 KB; putting these in PSRAM leaves it free.
// ─────────────────────────────────────────────────────────────────────────────

#define ACT_MAX 98304

#ifdef BOARD_HAS_PSRAM
#include <esp_heap_caps.h>
#define ACT_ALLOC(n) heap_caps_malloc((size_t)(n), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
#define ACT_FREE(p)  heap_caps_free(p)
#else
#define ACT_ALLOC(n) malloc(n)
#define ACT_FREE(p)  free(p)
#endif

static int8_t* buf_a = nullptr;
static int8_t* buf_b = nullptr;

static void ensure_bufs() {
    if (!buf_a) buf_a = (int8_t*)ACT_ALLOC(ACT_MAX);
    if (!buf_b) buf_b = (int8_t*)ACT_ALLOC(ACT_MAX);
}

DetResult detector_run(const int8_t* input_49152) {
    ensure_bufs();
    if (!buf_a || !buf_b) {
        // allocation failed — return a sentinel value
        DetResult r = {0, 0, -128};
        return r;
    }

    // Dimensions are passed as (height, width). The ROI is 384 wide × 128 tall, so the
    // row-major HWC input is H=128, W=384. (Spatial layers care about H/W; pointwise 1×1
    // does not, but we pass the true dims everywhere for clarity and correctness.)
    //
    // ── Layer 1 (v2: standard conv, MobileNet-style first layer) ──────────────
    // Conv 3×3  H128×W384×1 → H64×W192×8  (stride=2, pad=1, relu)
    // A single-channel input carries too little for a depthwise first stage, so L1 is a
    // full conv 1→8 (8 independent input features). Bit-exact via conv2d_int8 (M2 TC1/TC2).
    conv2d_int8(
        input_49152, 128, 384, 1,
        l1_w, l1_b, 8, 3, 3, 2, 2, 1, 1,
        l1_qm, l1_sh, true, buf_b);

    // ── Layer 2 ──────────────────────────────────────────────────────────────
    // DW  H64×W192×8 → H32×W96×8  (stride=2, pad=1, relu)
    depthwise_conv2d_3x3_int8_opt(
        buf_b, 64, 192, 8,
        l2_dw_w, l2_dw_b, 2, 2, 1, 1,
        l2_dw_qm, l2_dw_sh, true, buf_a);

    // PW  H32×W96×8 → H32×W96×16  (relu)
    conv2d_pw_int8_opt(
        buf_a, 32, 96, 8,
        l2_pw_w, l2_pw_b, 16,
        l2_pw_qm, l2_pw_sh, true, buf_b);

    // ── Layer 3 ──────────────────────────────────────────────────────────────
    // DW  H32×W96×16 → H16×W48×16  (stride=2, pad=1, relu)
    depthwise_conv2d_3x3_int8_opt(
        buf_b, 32, 96, 16,
        l3_dw_w, l3_dw_b, 2, 2, 1, 1,
        l3_dw_qm, l3_dw_sh, true, buf_a);

    // PW  H16×W48×16 → H16×W48×32  (relu)
    conv2d_pw_int8_opt(
        buf_a, 16, 48, 16,
        l3_pw_w, l3_pw_b, 32,
        l3_pw_qm, l3_pw_sh, true, buf_b);

    // ── Head ─────────────────────────────────────────────────────────────────
    // PW  H16×W48×32 → H16×W48×1  (no relu — allow negative heatmap values)
    conv2d_pw_int8_opt(
        buf_b, 16, 48, 32,
        hd_w, hd_b, 1,
        hd_qm, hd_sh, false, buf_a);

    // ── Peak detection on 48×16 heatmap ──────────────────────────────────────
    // Layout: buf_a[gy * 48 + gx]  (c=1, HW row-major, gx in [0,47], gy in [0,15])
    const int HM_W = 48, HM_H = 16;
    int8_t best_val = -128;
    int    best_idx = 0;
    for (int i = 0; i < HM_W * HM_H; ++i) {
        if (buf_a[i] > best_val) { best_val = buf_a[i]; best_idx = i; }
    }
    int gy = best_idx / HM_W;
    int gx = best_idx % HM_W;

    DetResult r;
    r.cx   = (int16_t)(gx * 8 + 4);  // grid_stride=8, center_offset=4, range 4..380
    r.cy   = (int16_t)(gy * 8 + 4);  // range 4..124
    r.conf = best_val;
    return r;
}
