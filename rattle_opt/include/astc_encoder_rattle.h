#ifndef ASTC_ENCODER_RATTLE_H
#define ASTC_ENCODER_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float* ptr;
    size_t len;
} RattleSliceF32;

typedef struct {
    float* ptr;
    size_t len;
} RattleMutSliceF32;

void astc_enc_conv_x_row_base(
    const float* row_ptr, size_t row_len,
    const float* coeffs_ptr, size_t coeffs_len,
    size_t xdim, size_t radius,
    float* out_ptr, size_t out_len);

void astc_enc_conv_x_row_opt(
    const float* row_ptr, size_t row_len,
    const float* coeffs_ptr, size_t coeffs_len,
    size_t xdim, size_t radius,
    float* out_ptr, size_t out_len);

void astc_enc_conv_yz_row_base(
    const float* input_ptr, size_t input_len,
    const float* coeffs_ptr, size_t coeffs_len,
    size_t xdim, size_t row_off, size_t stride,
    size_t radius, size_t t0, size_t count,
    float* out_ptr, size_t out_len);

void astc_enc_conv_yz_row_opt(
    const float* input_ptr, size_t input_len,
    const float* coeffs_ptr, size_t coeffs_len,
    size_t xdim, size_t row_off, size_t stride,
    size_t radius, size_t t0, size_t count,
    float* out_ptr, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif
