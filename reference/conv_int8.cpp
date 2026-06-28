#include "conv_int8.h"
#include "quant.h"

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
    bool relu,
    int8_t* output)
{
    int out_h = (in_h + 2*pad_h - kh) / stride_h + 1;
    int out_w = (in_w + 2*pad_w - kw) / stride_w + 1;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int oc = 0; oc < c_out; ++oc) {
                int32_t acc = bias[oc];
                for (int fh = 0; fh < kh; ++fh) {
                    for (int fw = 0; fw < kw; ++fw) {
                        int ih = oh * stride_h - pad_h + fh;
                        int iw = ow * stride_w - pad_w + fw;
                        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) continue;
                        for (int ic = 0; ic < c_in; ++ic) {
                            int8_t iv = input  [(ih * in_w + iw) * c_in + ic];
                            int8_t wv = weights [((oc * kh + fh) * kw + fw) * c_in + ic];
                            acc += (int32_t)iv * (int32_t)wv;
                        }
                    }
                }
                output[(oh * out_w + ow) * c_out + oc] =
                    requant_int8(acc, quantized_multiplier[oc], shift[oc], relu);
            }
        }
    }
}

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
    bool relu,
    int8_t* output)
{
    int out_h = (in_h + 2*pad_h - kh) / stride_h + 1;
    int out_w = (in_w + 2*pad_w - kw) / stride_w + 1;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int oc = 0; oc < c; ++oc) {
                int32_t acc = bias[oc];
                for (int fh = 0; fh < kh; ++fh) {
                    for (int fw = 0; fw < kw; ++fw) {
                        int ih = oh * stride_h - pad_h + fh;
                        int iw = ow * stride_w - pad_w + fw;
                        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) continue;
                        int8_t iv = input  [(ih * in_w + iw) * c + oc];
                        int8_t wv = weights [(oc * kh + fh) * kw + fw];
                        acc += (int32_t)iv * (int32_t)wv;
                    }
                }
                output[(oh * out_w + ow) * c + oc] =
                    requant_int8(acc, quantized_multiplier[oc], shift[oc], relu);
            }
        }
    }
}
