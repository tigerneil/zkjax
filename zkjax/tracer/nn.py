"""ZK-aware JAX neural network activations and Transformer layers for Transparent AI."""

from __future__ import annotations

import math
import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def relu(x: jax.Array) -> jax.Array:
    """Rectified Linear Unit (traced as a LogUp `relu` gate in zkjax)."""
    return jax.nn.relu(x)


@jax.jit
def gelu(x: jax.Array) -> jax.Array:
    """Gaussian Error Linear Unit (traced as a LogUp `gelu` gate in zkjax)."""
    return jax.nn.gelu(x, approximate=False)


@jax.jit
def silu(x: jax.Array) -> jax.Array:
    """Sigmoid Linear Unit / Swish (traced as a LogUp `silu` gate in zkjax)."""
    return jax.nn.silu(x)


@jax.jit
def sigmoid(x: jax.Array) -> jax.Array:
    """Logistic Sigmoid activation (traced as a LogUp `sigmoid` gate in zkjax)."""
    return jax.nn.sigmoid(x)


@jax.jit
def tanh(x: jax.Array) -> jax.Array:
    """Hyperbolic tangent activation (traced as a LogUp `tanh` gate in zkjax)."""
    return jnp.tanh(x)


@jax.jit
def exp(x: jax.Array) -> jax.Array:
    """Exponential `e^x` (traced as a LogUp `exp` gate in zkjax)."""
    return jnp.exp(x)


@jax.jit
def reciprocal(x: jax.Array) -> jax.Array:
    """Safe reciprocal `1 / x` (traced as a LogUp `reciprocal` gate in zkjax)."""
    return 1.0 / jnp.where(jnp.abs(x) < 1e-6, 1e-6, x)


@jax.jit
def rsqrt(x: jax.Array) -> jax.Array:
    """Inverse square root `1 / sqrt(max(x, eps))` (traced as a LogUp `rsqrt` gate in zkjax)."""
    return jax.lax.rsqrt(jnp.maximum(x, 1e-6))


def softmax(x: jax.Array) -> jax.Array:
    """Row-wise Softmax `exp(x) / sum(exp(x), axis=-1, keepdims=True)` for ZK attention."""
    ex = exp(x)
    denom = jnp.sum(ex, axis=-1, keepdims=True)
    return ex * reciprocal(denom)


def rmsnorm(
    x: jax.Array,
    weight: jax.Array,
    eps: float = 0.015625,
) -> jax.Array:
    """Root Mean Square Layer Normalization (`RMSNorm`) used in modern LLMs."""
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    inv_rms = rsqrt(ms + eps)
    return (x * inv_rms) * weight


def layernorm(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None = None,
    eps: float = 0.015625,
) -> jax.Array:
    """Standard Layer Normalization along the trailing feature dimension."""
    mu = jnp.mean(x, axis=-1, keepdims=True)
    centered = x - mu
    var = jnp.mean(centered * centered, axis=-1, keepdims=True)
    normed = (centered * rsqrt(var + eps)) * weight
    if bias is not None:
        normed = normed + bias
    return normed


def attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
) -> jax.Array:
    """Scaled Dot-Product Attention `softmax((Q @ K^T) / sqrt(d_k)) @ V`."""
    d_k = q.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    scores = jnp.matmul(q, jnp.transpose(k, (1, 0))) * inv_sqrt_d
    probs = softmax(scores)
    return jnp.matmul(probs, v)


def causal_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask_value: float = -8.0,
) -> jax.Array:
    """Autoregressive causal attention masking future tokens `j > i` cleanly in fixed-point."""
    d_k = q.shape[-1]
    t_q = q.shape[-2]
    t_k = k.shape[-2]
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    scores = jnp.matmul(q, jnp.transpose(k, (1, 0))) * inv_sqrt_d
    mask_np = np.triu(np.full((t_q, t_k), mask_value, dtype=np.float32), k=1)
    scores = scores + jnp.asarray(mask_np)
    probs = softmax(scores)
    return jnp.matmul(probs, v)


def multi_head_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    num_heads: int = 2,
    causal: bool = False,
) -> jax.Array:
    """Multi-Head Attention compiled with zero-Sumcheck GKR `slice_cols` and `concat_cols`."""
    d_model = q.shape[-1]
    if d_model % num_heads != 0:
        raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
    d_head = d_model // num_heads
    if d_head < 2 or (d_head & (d_head - 1)) != 0:
        raise ValueError(f"Each head dimension d_head={d_head} must be a power of 2 >= 2.")
    attn_fn = causal_attention if causal else attention
    head_outputs = []
    for h in range(num_heads):
        s, e = h * d_head, (h + 1) * d_head
        head_outputs.append(attn_fn(q[:, s:e], k[:, s:e], v[:, s:e]))
    return jnp.concatenate(head_outputs, axis=-1)


def swiglu_ffn(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
) -> jax.Array:
    """SwiGLU Feed-Forward layer `(silu(x @ W_gate) * (x @ W_up)) @ W_down`."""
    gate = silu(jnp.matmul(x, w_gate))
    up = jnp.matmul(x, w_up)
    return jnp.matmul(gate * up, w_down)


def llama_block(
    params: dict[str, jax.Array],
    x: jax.Array,
    num_heads: int = 2,
    causal: bool = True,
) -> jax.Array:
    """Decoder Transformer block with Pre-RMSNorm, Multi-Head Causal Attention, and SwiGLU FFN."""
    h_norm = rmsnorm(x, params["rms1"])
    q = jnp.matmul(h_norm, params["wq"])
    k = jnp.matmul(h_norm, params["wk"])
    v = jnp.matmul(h_norm, params["wv"])
    attn = multi_head_attention(q, k, v, num_heads=num_heads, causal=causal)
    x = x + jnp.matmul(attn, params["wo"])

    ffn_norm = rmsnorm(x, params["rms2"])
    ffn_out = swiglu_ffn(ffn_norm, params["w_gate"], params["w_up"], params["w_down"])
    return x + ffn_out


def apply_rope(
    x: jax.Array,
    base: float = 10000.0,
    pos_offset: int = 0,
) -> jax.Array:
    """Rotary Position Embeddings (RoPE) compiled via zero-Sumcheck slice/concat + public cos/sin constants."""
    if len(x.shape) != 2:
        raise ValueError(f"apply_rope expects 2D tensor (seq_len, d_head), got shape={x.shape}")
    seq_len, d_head = int(x.shape[0]), int(x.shape[1])
    if d_head < 4 or (d_head & (d_head - 1)) != 0:
        raise ValueError(
            f"apply_rope requires power-of-2 d_head >= 4 (so half >= 2 is power-of-2), got d_head={d_head}"
        )
    half = d_head // 2
    inv_freq = 1.0 / (float(base) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(d_head)))
    pos = np.arange(pos_offset, pos_offset + seq_len, dtype=np.float64)
    angles = np.outer(pos, inv_freq)
    cos_t = jnp.asarray(np.cos(angles), dtype=jnp.float32)
    sin_t = jnp.asarray(np.sin(angles), dtype=jnp.float32)

    x0 = x[:, :half]
    x1 = x[:, half:]
    out0 = x0 * cos_t - x1 * sin_t
    out1 = x0 * sin_t + x1 * cos_t
    return jnp.concatenate([out0, out1], axis=-1)


def grouped_query_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    num_q_heads: int = 2,
    num_kv_heads: int = 1,
    causal: bool = True,
    use_rope: bool = True,
    rope_base: float = 10000.0,
    pos_offset: int = 0,
) -> jax.Array:
    """Grouped-Query Attention (Llama-3 GQA) with optional RoPE and causal masking."""
    if len(q.shape) != 2 or len(k.shape) != 2 or len(v.shape) != 2:
        raise ValueError("grouped_query_attention expects 2D (seq_len, dim) inputs for q, k, v.")
    if num_q_heads < 1 or (num_q_heads & (num_q_heads - 1)) != 0:
        raise ValueError(f"num_q_heads must be a power of 2 >= 1, got {num_q_heads}")
    if num_kv_heads < 1 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads={num_q_heads} must be divisible by num_kv_heads={num_kv_heads}"
        )
    seq_len, q_dim = int(q.shape[0]), int(q.shape[1])
    if q_dim % num_q_heads != 0:
        raise ValueError(f"q width {q_dim} must be divisible by num_q_heads={num_q_heads}")
    d_head = q_dim // num_q_heads
    min_d = 4 if use_rope else 2
    if d_head < min_d or (d_head & (d_head - 1)) != 0:
        raise ValueError(f"d_head={d_head} must be a power of 2 >= {min_d}")
    if int(k.shape[1]) != num_kv_heads * d_head or int(v.shape[1]) != num_kv_heads * d_head:
        raise ValueError(
            f"k and v must have width num_kv_heads * d_head = {num_kv_heads * d_head}, "
            f"got k={k.shape}, v={v.shape}"
        )

    inv_sqrt_d = 1.0 / math.sqrt(float(d_head))
    group_size = num_q_heads // num_kv_heads

    kv_heads: list[tuple[jax.Array, jax.Array]] = []
    for kh in range(num_kv_heads):
        s, e = kh * d_head, (kh + 1) * d_head
        k_h = k[:, s:e]
        v_h = v[:, s:e]
        if use_rope:
            k_h = apply_rope(k_h, base=rope_base, pos_offset=pos_offset)
        kv_heads.append((k_h, v_h))

    mask_arr = (
        jnp.asarray(np.triu(np.full((seq_len, int(k.shape[0])), -6.0, dtype=np.float32), k=1))
        if (causal and seq_len > 1)
        else None
    )

    head_outs: list[jax.Array] = []
    for qh in range(num_q_heads):
        kh = qh // group_size
        k_h, v_h = kv_heads[kh]
        s, e = qh * d_head, (qh + 1) * d_head
        q_h = q[:, s:e]
        if use_rope:
            q_h = apply_rope(q_h, base=rope_base, pos_offset=pos_offset)
        scores = jnp.matmul(q_h, jnp.transpose(k_h, (1, 0))) * inv_sqrt_d
        if mask_arr is not None:
            scores = scores + mask_arr
        probs = softmax(scores)
        head_outs.append(jnp.matmul(probs, v_h))

    if num_q_heads == 1:
        return head_outs[0]
    return jnp.concatenate(head_outs, axis=-1)


def llama3_block(
    params: dict[str, jax.Array],
    x: jax.Array,
    num_q_heads: int = 2,
    num_kv_heads: int = 1,
    causal: bool = True,
    use_rope: bool = True,
    rope_base: float = 10000.0,
    pos_offset: int = 0,
) -> jax.Array:
    """Llama-3 Decoder Block: Pre-RMSNorm + RoPE + Grouped-Query Attention + SwiGLU FFN."""
    g1 = params["rms1_g"] if "rms1_g" in params else params["rms1"]
    g2 = params["rms2_g"] if "rms2_g" in params else params["rms2"]

    h_norm = rmsnorm(x, g1)
    q = jnp.matmul(h_norm, params["wq"])
    k = jnp.matmul(h_norm, params["wk"])
    v = jnp.matmul(h_norm, params["wv"])
    attn = grouped_query_attention(
        q,
        k,
        v,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        causal=causal,
        use_rope=use_rope,
        rope_base=rope_base,
        pos_offset=pos_offset,
    )
    x = x + jnp.matmul(attn, params["wo"])

    ffn_norm = rmsnorm(x, g2)
    ffn_out = swiglu_ffn(ffn_norm, params["w_gate"], params["w_up"], params["w_down"])
    return x + ffn_out


def linear(x: jax.Array, w: jax.Array, b: jax.Array | None = None) -> jax.Array:
    """Affine linear transformation `x @ w + b`."""
    out = jnp.matmul(x, w)
    if b is not None:
        out = out + b
    return out


def mlp_block(
    params: dict[str, jax.Array],
    x: jax.Array,
    activation: str = "relu",
) -> jax.Array:
    """2-layer MLP block `W2(act(x @ W1 + b1)) + b2`."""
    act_fn = {
        "relu": relu,
        "gelu": gelu,
        "silu": silu,
        "sigmoid": sigmoid,
        "tanh": tanh,
    }[activation]
    h = linear(x, params["w1"], params.get("b1"))
    h = act_fn(h)
    return linear(h, params["w2"], params.get("b2"))


def transformer_block(
    params: dict[str, jax.Array],
    x: jax.Array,
) -> jax.Array:
    """Pre-RMSNorm Transformer Encoder Block (Self-Attention + GELU FFN + Residuals)."""
    h_norm = rmsnorm(x, params["rms1"])
    q = jnp.matmul(h_norm, params["wq"])
    k = jnp.matmul(h_norm, params["wk"])
    v = jnp.matmul(h_norm, params["wv"])
    attn_out = jnp.matmul(attention(q, k, v), params["wo"])
    x = x + attn_out

    ffn_norm = rmsnorm(x, params["rms2"])
    ffn_h = gelu(linear(ffn_norm, params["w1"], params.get("b1")))
    ffn_out = linear(ffn_h, params["w2"], params.get("b2"))
    return x + ffn_out
