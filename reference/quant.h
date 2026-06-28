#pragma once
#include <stdint.h>
#include <limits.h>

// gemmlowp-compatible requantization primitives — bit-accurate C++ reference.
//
// Convention used throughout this project:
//   activations        : int8, symmetric (zero_point = 0)
//   weights            : int8, symmetric per-output-channel
//   accumulator        : int32
//   quantized_multiplier : Q0.31 fixed-point in [0x40000000, 0x7FFFFFFF]
//   shift              : additional left-shift before SRDMH; negative = right-shift after
//
// These three functions must produce identical output to the on-device kernel
// (M2 onward). Do NOT change the rounding or saturation rules without updating
// golden.py and the firmware kernel in lockstep.

static inline int32_t SaturatingRoundingDoublingHighMul(int32_t a, int32_t b) {
    // Computes round((a * b) / 2^31), saturating at INT32_MAX when a==b==INT32_MIN.
    bool overflow = (a == b) && (a == INT32_MIN);
    int64_t ab = (int64_t)a * (int64_t)b;
    // nudge: round half away from zero
    int64_t nudge = (ab >= 0) ? (1LL << 30) : (1LL - (1LL << 30));
    int32_t result = (int32_t)((ab + nudge) >> 31);
    return overflow ? INT32_MAX : result;
}

static inline int32_t RoundingDivideByPOT(int32_t x, int exponent) {
    // Right-shifts x by exponent bits with round-half-away-from-zero.
    // exponent must be in [0, 31].
    if (exponent == 0) return x;
    int32_t mask      = (int32_t)((1 << exponent) - 1);
    int32_t remainder = x & mask;
    int32_t threshold = (mask >> 1) + (int32_t)(x < 0 ? 1 : 0);
    return (x >> exponent) + (int32_t)(remainder > threshold ? 1 : 0);
}

static inline int32_t MultiplyByQuantizedMultiplier(int32_t x,
                                                     int32_t quantized_multiplier,
                                                     int     shift) {
    // shift > 0: left-shift x before SRDMH (expand range).
    // shift < 0: right-shift result after SRDMH (the common case for int8 output).
    int left_shift  = (shift > 0) ? shift : 0;
    int right_shift = (shift < 0) ? -shift : 0;
    return RoundingDivideByPOT(
        SaturatingRoundingDoublingHighMul(x * (int32_t)(1 << left_shift),
                                          quantized_multiplier),
        right_shift);
}

static inline int8_t saturate_int8(int32_t x) {
    if (x >  127) return  (int8_t) 127;
    if (x < -128) return  (int8_t)-128;
    return (int8_t)x;
}

// Requantize int32 accumulator → int8, with optional fused ReLU.
static inline int8_t requant_int8(int32_t acc,
                                   int32_t quantized_multiplier,
                                   int     shift,
                                   bool    relu) {
    int32_t r = MultiplyByQuantizedMultiplier(acc, quantized_multiplier, shift);
    if (relu && r < 0) r = 0;
    return saturate_int8(r);
}
