#pragma once

#include <cstddef>
#include <cstdint>
#include <ggml.h>

class Runtime {
public:
    virtual ~Runtime() = default;

    // True when the runtime shards tensors across multiple devices.
    virtual bool use_sharding() const { return false; }

    // -------------------------------------------------------------------------
    // Tensor creation / initialization
    // -------------------------------------------------------------------------

    virtual ggml_tensor* new_tensor(
        ggml_type type,
        int n_dims,
        const int64_t* ne
    ) = 0;

    virtual ggml_tensor* new_tensor_1d(
        ggml_type type,
        int64_t ne0
    ) = 0;

    virtual void set_input(
        ggml_tensor* tensor
    ) = 0;

    virtual void set_param(
        ggml_tensor* tensor
    ) = 0;

    virtual void set_output(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* fill(
        ggml_tensor* tensor,
        float value
    ) = 0;

    // -------------------------------------------------------------------------
    // Copy / cast
    // -------------------------------------------------------------------------

    virtual ggml_tensor* cont(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* dup(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* cast(
        ggml_tensor* tensor,
        ggml_type type
    ) = 0;

    virtual ggml_tensor* cpy(
        ggml_tensor* src,
        ggml_tensor* dst
    ) = 0;

    // -------------------------------------------------------------------------
    // Unary arithmetic
    // -------------------------------------------------------------------------

    virtual ggml_tensor* sqrt(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* exp(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* log(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* sin(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* cos(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor* sigmoid(
        ggml_tensor* tensor
    ) = 0;
    virtual ggml_tensor* tanh(
        ggml_tensor* tensor
    ) = 0;

    // -------------------------------------------------------------------------
    // Binary arithmetic
    // -------------------------------------------------------------------------

    virtual ggml_tensor* add(
        ggml_tensor* lhs,
        ggml_tensor* rhs
    ) = 0;

    virtual ggml_tensor* sub(
        ggml_tensor* lhs,
        ggml_tensor* rhs
    ) = 0;

    virtual ggml_tensor* mul(
        ggml_tensor* lhs,
        ggml_tensor* rhs
    ) = 0;

    virtual ggml_tensor* div(
        ggml_tensor* lhs,
        ggml_tensor* rhs
    ) = 0;

    // -------------------------------------------------------------------------
    // Scalar arithmetic
    // -------------------------------------------------------------------------

    virtual ggml_tensor* scale(
        ggml_tensor* tensor,
        float value
    ) = 0;

    virtual ggml_tensor* clamp(
        ggml_tensor* tensor,
        float min,
        float max
    ) = 0;

    // -------------------------------------------------------------------------
    // Matrix operations
    // -------------------------------------------------------------------------

    virtual ggml_tensor* mul_mat(
        ggml_tensor* lhs,
        ggml_tensor* rhs
    ) = 0;

    // -------------------------------------------------------------------------
    // Reshape
    // -------------------------------------------------------------------------

    virtual ggml_tensor* reshape_1d(
        ggml_tensor* tensor,
        int64_t ne0
    ) = 0;

    virtual ggml_tensor* reshape_2d(
        ggml_tensor* tensor,
        int64_t ne0,
        int64_t ne1
    ) = 0;

    virtual ggml_tensor* reshape_3d(
        ggml_tensor* tensor,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2
    ) = 0;

    virtual ggml_tensor* reshape_4d(
        ggml_tensor* tensor,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3
    ) = 0;

    // -------------------------------------------------------------------------
    // Permute / transpose
    // -------------------------------------------------------------------------

    virtual ggml_tensor* permute(
        ggml_tensor* tensor,
        int axis0,
        int axis1,
        int axis2,
        int axis3
    ) = 0;

    // -------------------------------------------------------------------------
    // Views
    // -------------------------------------------------------------------------

    virtual ggml_tensor* view_1d(
        ggml_tensor* tensor,
        int64_t ne0,
        size_t offset
    ) = 0;

    virtual ggml_tensor* view_2d(
        ggml_tensor* tensor,
        int64_t ne0,
        int64_t ne1,
        size_t nb1,
        size_t offset
    ) = 0;

    virtual ggml_tensor* view_3d(
        ggml_tensor* tensor,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        size_t nb1,
        size_t nb2,
        size_t offset
    ) = 0;

    virtual ggml_tensor* view_4d(
        ggml_tensor* tensor,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3,
        size_t nb1,
        size_t nb2,
        size_t nb3,
        size_t offset
    ) = 0;

    // -------------------------------------------------------------------------
    // Repeat / broadcast
    // -------------------------------------------------------------------------

    virtual ggml_tensor* repeat(
        ggml_tensor* tensor,
        ggml_tensor* target
    ) = 0;

    // -------------------------------------------------------------------------
    // Concatenation
    // -------------------------------------------------------------------------

    virtual ggml_tensor* concat(
        ggml_tensor* a,
        ggml_tensor* b,
        int dim
    ) = 0;

    // -------------------------------------------------------------------------
    // Reduction
    // -------------------------------------------------------------------------

    virtual ggml_tensor* sum_rows(
        ggml_tensor* tensor
    ) = 0;

    virtual ggml_tensor * flash_attn_ext(
        ggml_tensor* q,
        ggml_tensor* k,
        ggml_tensor* v,
        ggml_tensor* mask,
        float scale,
        float max_bias,
        float logit_softcap) = 0;

    virtual ggml_tensor * conv_2d_direct(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int s1,
        int p0,
        int p1,
        int d0,
        int d1) = 0;

    // ggml_conv_3d_direct: a is the kernel [KW, KH, KD, IC*OC], b the
    // input [W, H, D, C*N]; out = [OW, OH, OD, OC*N].
    virtual ggml_tensor * conv_3d_direct(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int s1,
        int s2,
        int p0,
        int p1,
        int p2,
        int d0,
        int d1,
        int d2,
        int n_channels,
        int n_batch,
        int n_channels_out) = 0;

    // ggml_conv_1d: a is the kernel [K, IC, OC] (the checkpoint's
    // (OC, IC, K) tensor), b the input [L, IC] (a matrix);
    // out = [L', OC, 1] with L' = (L + 2*p - d*(K - 1) - 1)/s + 1.
    virtual ggml_tensor * conv_1d(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int p0,
        int d0) = 0;

    // ggml_conv_1d with the im2col kept in the weight's own dtype:
    // ggml_conv_1d downcasts the im2col to F16 for F32 weights (the
    // dot product then rounds both operands to F16, losing the 10
    // mantissa bits of the fp32 path); this keeps an F32 weight's
    // input in F32. a is the kernel [K, IC, OC] (the checkpoint's
    // (OC, IC, K) tensor), b the input [L, IC] (a matrix);
    // out = [L', OC, 1] with L' = (L + 2*p - d*(K - 1) - 1)/s + 1.
    virtual ggml_tensor * conv_1d_precise(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int p0,
        int d0) = 0;

    // ggml_conv_1d_dw: the depthwise (groups = IC) form of
    // ggml_conv_1d: a is the kernel [K, 1, IC] (the checkpoint's
    // (IC, 1, K) tensor, one tap per input channel), b the input
    // [L, IC] (a matrix); out = [L', IC, 1] with
    // L' = (L + 2*p - d*(K - 1) - 1)/s + 1.
    virtual ggml_tensor * conv_1d_dw(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int p0,
        int d0) = 0;

    // The depthwise (groups = IC) form of conv_1d_precise: a is the
    // kernel [K, 1, IC] (the checkpoint's (IC, 1, K) tensor, one tap
    // per input channel), b the input [L, IC] (a matrix);
    // out = [L', IC, 1] with L' = (L + 2*p - d*(K - 1) - 1)/s + 1.
    virtual ggml_tensor * conv_1d_dw_precise(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int p0,
        int d0) = 0;

    // ggml_conv_transpose_1d: a is the kernel [K, OC, IC] (the
    // checkpoint's (IC, OC, K) tensor), b the input [L, IC] (a matrix);
    // out = [L', OC, 1, 1] with L' = (L - 1)*s - 2*p + d*(K - 1) + 1.
    // ggml asserts p0 == 0 and d0 == 1; there is no output-padding
    // argument (see nn/modules/conv/ConvTranspose1d for the general form).
    virtual ggml_tensor * conv_transpose_1d(
        ggml_tensor* a,
        ggml_tensor* b,
        int s0,
        int p0,
        int d0) = 0;

    virtual ggml_tensor* get_rows(
        ggml_tensor* a,
        ggml_tensor* b) = 0;

    // ggml_set_rows: a is the target buffer (contiguous rows), b the
    // source rows (F32 or F16, one row per index), c the row indices
    // (I32 or I64): a[c[k]] = b[k], later k overwriting earlier. The
    // result is a view of a (an in-place graph mutation).
    virtual ggml_tensor* set_rows(
        ggml_tensor* a,
        ggml_tensor* b,
        ggml_tensor* c) = 0;

    virtual ggml_tensor* norm(
        ggml_tensor* a,
        float eps) = 0;

    virtual ggml_tensor* rms_norm(
        ggml_tensor* a,
        float eps) = 0;

    virtual ggml_tensor* rope_ext(
        ggml_tensor* a,
        ggml_tensor* b,
        ggml_tensor* c,
        int n_dims,
        int mode,
        int n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) = 0;

    // ggml_rope_multi (GGML_ROPE_TYPE_MROPE and friends): a's last dim is
    // split into the sections pair counts, b is the flattened
    // (num_sections, n_ctx) position tensor, c the per-pair frequency
    // factors (or null).
    virtual ggml_tensor* rope_multi(
        ggml_tensor* a,
        ggml_tensor* b,
        ggml_tensor* c,
        int n_dims,
        int sections[GGML_MROPE_SECTIONS],
        int mode,
        int n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) = 0;

    virtual ggml_tensor* pool_2d(
        ggml_tensor* a,
        ggml_op_pool op,
        int k0,
        int k1,
        int s0,
        int s1,
        float p0,
        float p1) = 0;

    virtual ggml_tensor* interpolate(
        ggml_tensor* a,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3,
        uint32_t mode) = 0;

    virtual ggml_tensor* upscale(
        ggml_tensor* a,
        int scale_factor,
        ggml_scale_mode mode) = 0;
};
