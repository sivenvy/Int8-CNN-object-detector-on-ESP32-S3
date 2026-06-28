#pragma once
#include <stdint.h>

// Portable int8 conv2d primitives — bit-accurate C++ reference.
// No SIMD, no threading. Same integer arithmetic as the on-device optimized kernel.
// All layouts are channels-last (NHWC / HWC).

// Standard conv2d
//   input   : [in_h][in_w][c_in]           int8
//   weights : [c_out][kh][kw][c_in]        int8
//   bias    : [c_out]                       int32
//   output  : [out_h][out_w][c_out]        int8
//   out_h = (in_h + 2*pad_h - kh) / stride_h + 1  (same for w)
//   quantized_multiplier[oc], shift[oc] : per-channel requant params (see quant.h)
void conv2d_int8(
    const int8_t*  input,
    int in_h, int in_w, int c_in,
    const int8_t*  weights,
    const int32_t* bias,
    int c_out, int kh, int kw,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    const int32_t* quantized_multiplier,
    const int*     shift,
    bool           relu,
    int8_t*        output
);

// Depthwise conv2d  (groups == c_in == c_out)
//   input   : [in_h][in_w][c]              int8
//   weights : [c][kh][kw]                  int8  (one filter per channel)
//   bias    : [c]                           int32
//   output  : [out_h][out_w][c]            int8
void depthwise_conv2d_int8(
    const int8_t*  input,
    int in_h, int in_w, int c,
    const int8_t*  weights,
    const int32_t* bias,
    int kh, int kw,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    const int32_t* quantized_multiplier,
    const int*     shift,
    bool           relu,
    int8_t*        output
);
