#pragma once
#include <stdint.h>

// Optimized int8 conv kernels — specialized variants for on-device benchmarking.
// All produce bit-identical output to the reference in conv_int8.h.

// Pointwise (1×1) conv treated as GEMM.
// Specialization assumptions:
//   kh = kw = 1, stride_h = stride_w = 1, pad_h = pad_w = 0
//   out_h = in_h, out_w = in_w
//
// Layout: input [in_h][in_w][c_in], weights [c_out][c_in], output [in_h][in_w][c_out]
//
// Optimization: oc outermost → weight row [c_out][c_in] stays hot in cache across all HW.
//               ic inner loop unrolled ×16 → compiler generates SIMD MACs (EE.VMULAS.S8.QACC
//               on Xtensa LX7 with -O3).
void conv2d_pw_int8_opt(
    const int8_t*  input,
    int in_h, int in_w, int c_in,
    const int8_t*  weights,
    const int32_t* bias,
    int c_out,
    const int32_t* quantized_multiplier,
    const int*     shift,
    bool           relu,
    int8_t*        output
);

// Depthwise conv with stride=1 and symmetric padding — unrolled 3×3 inner kernel.
// Avoids the pad-check branch in the reference by pre-padding the input slice.
void depthwise_conv2d_3x3_int8_opt(
    const int8_t*  input,
    int in_h, int in_w, int c,
    const int8_t*  weights,
    const int32_t* bias,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    const int32_t* quantized_multiplier,
    const int*     shift,
    bool           relu,
    int8_t*        output
);
