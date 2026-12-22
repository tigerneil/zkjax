"""Deterministic token-ID verifiable language models for `inferenceproofs.ai` evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.tracer import nn as znn


@dataclass(frozen=True)
class TokenLMConfig:
    """Configuration for a self-contained verifiable token-ID language model."""

    arch: str = "mlp_lm"  # "mlp_lm" or "llama3_lm"
    vocab_size: int = 8
    d_model: int = 8
    d_ffn: int = 8
    num_q_heads: int = 2
    num_kv_heads: int = 1
    context_window: int = 4
    frac_bits: int = 6
    table_bits: int = 12
    security_level: str = "fast"

    def validate(self) -> None:
        if self.arch not in ("mlp_lm", "llama3_lm"):
            raise ValueError(f"Unsupported arch {self.arch!r}; choose 'mlp_lm' or 'llama3_lm'.")
        if self.vocab_size < 2 or self.d_model < 2 or self.context_window < 2:
            raise ValueError("vocab_size, d_model, and context_window must be >= 2.")
        if self.arch == "llama3_lm":
            if self.d_model % self.num_q_heads != 0:
                raise ValueError("d_model must be divisible by num_q_heads.")
            d_head = self.d_model // self.num_q_heads
            if d_head < 4 or (d_head & (d_head - 1)) != 0:
                raise ValueError(f"llama3_lm requires power-of-2 d_head >= 4, got {d_head}.")
            if self.num_q_heads % self.num_kv_heads != 0:
                raise ValueError("num_q_heads must be divisible by num_kv_heads.")


def tokens_to_onehot(
    token_ids: Sequence[int], context_window: int, vocab_size: int
) -> jax.Array:
    """Convert trailing `context_window` token IDs (left-padded with 0) to float32 one-hot."""
    if context_window < 1 or vocab_size < 2:
        raise ValueError("Invalid context_window or vocab_size.")
    seq = [int(t) for t in token_ids]
    for tok in seq:
        if tok < 0 or tok >= vocab_size:
            raise ValueError(f"Token id {tok} out of range [0, {vocab_size - 1}].")
    if len(seq) >= context_window:
        window = seq[-context_window:]
    else:
        window = [0] * (context_window - len(seq)) + seq
    mat = np.zeros((context_window, vocab_size), dtype=np.float32)
    for row, tok in enumerate(window):
        mat[row, tok] = 1.0
    return jnp.asarray(mat)


def build_lm_fn(
    cfg: TokenLMConfig,
) -> Callable[[dict[str, jax.Array], jax.Array], jax.Array]:
    """Return a pure-JAX forward function `(params, x_onehot) -> logits`."""
    cfg.validate()
    if cfg.arch == "mlp_lm":

        def mlp_lm(params: dict[str, jax.Array], x_onehot: jax.Array) -> jax.Array:
            h = jnp.matmul(x_onehot, params["w_embed"])
            h = znn.relu(jnp.matmul(h, params["w1"]) + params["b1"])
            h = jnp.matmul(h, params["w2"]) + params["b2"]
            return jnp.matmul(h, params["w_lm_head"])

        return mlp_lm

    def llama3_lm(params: dict[str, jax.Array], x_onehot: jax.Array) -> jax.Array:
        h = jnp.matmul(x_onehot, params["w_embed"])
        h = znn.llama3_block(
            params,
            h,
            num_q_heads=cfg.num_q_heads,
            num_kv_heads=cfg.num_kv_heads,
            causal=True,
            use_rope=True,
        )
        return jnp.matmul(h, params["w_lm_head"])

    return llama3_lm


def init_lm_params(cfg: TokenLMConfig, seed: int = 42) -> dict[str, jax.Array]:
    """Initialize deterministic float32 weights well-scaled for fixed-point ZK quantization."""
    cfg.validate()
    rng = np.random.default_rng(seed)
    if cfg.arch == "mlp_lm":
        return {
            "w_embed": jnp.asarray(
                rng.normal(0.0, 0.25, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32)
            ),
            "w1": jnp.asarray(
                rng.normal(0.0, 0.25, size=(cfg.d_model, cfg.d_ffn)).astype(np.float32)
            ),
            "b1": jnp.asarray(
                rng.normal(0.0, 0.05, size=(cfg.d_ffn,)).astype(np.float32)
            ),
            "w2": jnp.asarray(
                rng.normal(0.0, 0.25, size=(cfg.d_ffn, cfg.d_model)).astype(np.float32)
            ),
            "b2": jnp.asarray(
                rng.normal(0.0, 0.05, size=(cfg.d_model,)).astype(np.float32)
            ),
            "w_lm_head": jnp.asarray(
                rng.normal(0.0, 0.3, size=(cfg.d_model, cfg.vocab_size)).astype(np.float32)
            ),
        }

    d_head = cfg.d_model // cfg.num_q_heads
    kv_dim = cfg.num_kv_heads * d_head
    return {
        "w_embed": jnp.asarray(
            rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.d_model)).astype(np.float32)
        ),
        "rms1_g": jnp.asarray(np.ones((cfg.d_model,), dtype=np.float32) * 0.5),
        "wq": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_model, cfg.d_model)).astype(np.float32)
        ),
        "wk": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_model, kv_dim)).astype(np.float32)
        ),
        "wv": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_model, kv_dim)).astype(np.float32)
        ),
        "wo": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_model, cfg.d_model)).astype(np.float32)
        ),
        "rms2_g": jnp.asarray(np.ones((cfg.d_model,), dtype=np.float32) * 0.5),
        "w_gate": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_model, cfg.d_ffn)).astype(np.float32)
        ),
        "w_up": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_model, cfg.d_ffn)).astype(np.float32)
        ),
        "w_down": jnp.asarray(
            rng.normal(0.0, 0.15, size=(cfg.d_ffn, cfg.d_model)).astype(np.float32)
        ),
        "w_lm_head": jnp.asarray(
            rng.normal(0.0, 0.25, size=(cfg.d_model, cfg.vocab_size)).astype(np.float32)
        ),
    }


def create_tiny_lm_model_dir(
    model_dir: Path | str,
    cfg: TokenLMConfig | None = None,
    seed: int = 42,
) -> tuple[TokenLMConfig, dict[str, jax.Array]]:
    """Write `config.json` and `weights.npz` for a deterministic token-ID model."""
    target = Path(model_dir)
    target.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg or TokenLMConfig()
    model_cfg.validate()
    params = init_lm_params(model_cfg, seed=seed)
    (target / "config.json").write_text(
        json.dumps(asdict(model_cfg), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.savez(
        target / "weights.npz",
        **{k: np.asarray(v, dtype=np.float32) for k, v in sorted(params.items())},
    )
    return model_cfg, params


def load_model_dir(model_dir: Path | str) -> tuple[TokenLMConfig, dict[str, jax.Array]]:
    """Load `config.json` and `weights.npz` from a model directory."""
    src = Path(model_dir)
    cfg_data = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg = TokenLMConfig(**cfg_data)
    cfg.validate()
    params: dict[str, jax.Array] = {}
    with np.load(src / "weights.npz", allow_pickle=False) as npz:
        for k in sorted(npz.files):
            params[k] = jnp.asarray(npz[k], dtype=jnp.float32)
    return cfg, params


def compute_model_dir_digest(model_dir: Path | str) -> str:
    """Canonical `sha256:...` digest over sorted relative files in `model_dir`."""
    root = Path(model_dir)
    h = hashlib.sha256()
    for p in sorted(f for f in root.rglob("*") if f.is_file()):
        rel = p.relative_to(root).as_posix()
        file_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{rel}\t{file_hash}\n".encode("utf-8"))
    return "sha256:" + h.hexdigest()


def perturb_model_dir(
    src_dir: Path | str,
    dst_dir: Path | str,
    tensor_name: str | None = None,
    flat_index: int = 0,
    delta: float = 0.25,
) -> dict[str, Any]:
    """Produce W' by perturbing one weight entry and return `adapter-out/1` `perturbation`."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for p in [dst, *dst.rglob("*")]:
        p.chmod(0o755 if p.is_dir() else 0o644)

    w_path = dst / "weights.npz"
    with np.load(w_path, allow_pickle=False) as npz:
        arrays = {k: np.asarray(npz[k], dtype=np.float32).copy() for k in sorted(npz.files)}

    target_tensor = tensor_name or ("w_lm_head" if "w_lm_head" in arrays else next(iter(arrays)))
    if target_tensor not in arrays:
        raise ValueError(f"Tensor {target_tensor!r} not found in model weights.")
    arr = arrays[target_tensor]
    flat = arr.reshape(-1)
    if not (0 <= flat_index < flat.size):
        raise ValueError(f"flat_index={flat_index} out of bounds for {target_tensor!r} (size={flat.size}).")
    old_val = float(flat[flat_index])
    new_val = float(old_val + float(delta))
    flat[flat_index] = np.float32(new_val)
    arrays[target_tensor] = flat.reshape(arr.shape)
    np.savez(w_path, **arrays)

    return {
        "tensor": target_tensor,
        "index": int(flat_index),
        "old": old_val,
        "new": new_val,
        "unit": "float32",
        "digest_w": compute_model_dir_digest(src),
        "digest_w_prime": compute_model_dir_digest(dst),
        "digest_tool": None,
    }


def generate_unproved_reference(
    cfg: TokenLMConfig,
    params: dict[str, jax.Array],
    prompt: Sequence[int],
    output_tokens: int,
) -> tuple[list[int], list[np.ndarray]]:
    """Run unproved float32 JAX autoregressive greedy decoding for fidelity & baseline timing."""
    fn = build_lm_fn(cfg)
    seq = [int(t) for t in prompt]
    out_ids: list[int] = []
    logits_steps: list[np.ndarray] = []
    for _ in range(output_tokens):
        x = tokens_to_onehot(seq, cfg.context_window, cfg.vocab_size)
        logits = np.asarray(fn(params, x), dtype=np.float32)[-1]
        tok = int(np.argmax(logits))
        out_ids.append(tok)
        logits_steps.append(logits)
        seq.append(tok)
    return out_ids, logits_steps
