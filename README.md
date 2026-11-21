# `zkjax` v0.3: JAX Pallas Zero-Knowledge Proof Framework for Transparent AI

`zkjax` is a pure-JAX Zero-Knowledge Machine Learning (zkML / Transparent AI) framework built natively on **`jax.experimental.pallas`** and **`jax.make_jaxpr`**. It compiles standard JAX models—from MLPs to Transformer and causal Llama decoder blocks—into layered cryptographic circuits and proves their exact execution with 123.6-bit $\mathbb{F}_{p^4}$ challenges and batched BaseFold commitments.

## What's New in `v0.3.0`

1. **End-to-End $\mathbb{F}_{p^4}$ Extension Challenges**: Full quartic extension arithmetic over BabyBear (`p = 2013265921`, `|F_{p^4}| ≈ 2^123.63`) across Pallas Sumcheck kernels (`pallas_mle_fold_fp4`, `pallas_batch_mle_fold_fp4`, `batch_sumcheck_deg2_round_fp4`), Thaler MatMul Sumcheck, sparse $O(\text{nnz})$ LogUp, GKR claim propagation, and BaseFold PCS — lifting active single-run algebraic soundness from `14.15 bits` to **`106.61–109.56 bits`**.
2. **1-Pass Interleaved Monomial BaseFold + Batched Multi-Opening (`batched_pcs=True`)**: Shares Sumcheck and FRI folding challenges in one pass (`open_multilinear`, `open_multilinear_batch`) over column-packed Poseidon2 Merkle trees (`commit_multilinear_packed`), compressing a 54-gate Full-ZK Transformer proof from `190 -> 3` PCS openings and `293.15 KB -> 76.85 KB` while speeding up verification **`4.92x`** (`419.09 ms -> 85.17 ms`, **`135.0x`** faster than proving).
3. **$2Q$-Query Vandermonde ZK Blinding + 124-Bit Salted Leaves**: Combines random vanishing-polynomial LDE blinding (`compute_zk_mask_vars`) with 124-bit CSPRNG Poseidon2 leaf salts under `privacy="full_zk"` and private model weight commitments.
4. **Compact Versioned Binary Wire Serialization ([serialization.py](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/serialization.py))**: `.to_bytes()` / `.from_bytes()` on `ModelCommitment` (`ZKJM v0.3`) and `ZKReceipt` (`ZKJR v0.3`) with deterministic leaf-digest elision.
5. **Modern LLM Decoder Blocks (`llama_block`)**: [`causal_attention`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L106-L123), [`multi_head_attention`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L124-L145), [`swiglu_ffn`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L146-L157), and [`llama_block`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L158-L176) backed by zero-Sumcheck GKR `slice_cols` and `concat_cols` gates (`0` Sumcheck rounds, `0` PCS openings).

## Key Architecture

- **Pallas Cryptographic Kernels (`zkjax.pallas_kernels`)**: Tiled modular `matmul`, radix-2 `ntt`/`intt`/`coset_lde`, Fast Möbius Transform (`pallas_mobius_transform`), Poseidon2 sponge & Merkle tree hashing (`pallas_hash_leaves` + scalar verification paths), and $\mathbb{F}_p$/$\mathbb{F}_{p^4}$ Sumcheck kernels (`CPU interpret`, GPU Triton, TPU Mosaic).
- **4-Phase Batched GKR + Deferred Sparse LogUp (`zkjax.proofs`)**: Range-checked Euclidean fixed-point `rescale` (`X_raw ≡ S·Y + R (mod p)` with sparse 1D LogUp bounds on $R$ and $Y$), non-zero `act(0)` validity-mask compensation (`exp`, `sigmoid`, `rsqrt`, `reciprocal`, `gelu`, `silu`, `relu`, `tanh`), and `36.4%–47.9%` wire commitment elimination via GKR claim propagation.
- **Transparent AI API (`zkjax.transparent_ai`)**: `@zkjax.verifiable` decorator (defaulting to `challenge_field="fp4", batched_pcs=True`) exposing `.commit()`, `.prove()`, `.verify()`, and `.to_bytes()`/`.from_bytes()` across `"weights_only"` and `"full_zk"` modes.

## Quickstart

```python
import jax
import jax.numpy as jnp
import zkjax

@zkjax.verifiable(frac_bits=7, table_bits=12, privacy="full_zk")
def private_llama(params, tokens):
    return zkjax.nn.llama_block(params, tokens, num_heads=2)

# 1. Commit private weights (2Q Vandermonde blinded + salted Poseidon2)
prover_state = private_llama.commit(params, tokens)
public_commitment = prover_state.public_commitment

# 2. Run quantized inference on Pallas and generate a non-interactive F_{p^4} proof
prediction, receipt = private_llama.prove(params, tokens, prover_state=prover_state)

# 3. Serialize for wire transport & verify in ~111 ms
wire_bytes = receipt.to_bytes()
comm_bytes = public_commitment.to_bytes()
report = private_llama.verify(
    zkjax.ZKReceipt.from_bytes(wire_bytes),
    model_commitment=zkjax.ModelCommitment.from_bytes(comm_bytes),
)
assert report.valid
print(f"Verified {report.num_gates_verified} gates in {report.verify_time_ms:.2f} ms ({report.active_soundness_bits:.1f}b)")
```

## Measured Benchmarks (CPU Pallas `interpret=True`, `Q7.12`, BabyBear)

| Model | Mode / Protocol | Gates (`Saved Wires`) | PCS Openings (`Claims`) | Proof (`Wire Bytes`) | Warm Verify | Float vs ZK MAE | Active Soundness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-2L (`2x4->8->4`)** | `weights_only`, v0.3 `FP4` Batched | 8 (`38.5%`) | **4** (`34`) | **16.83 KB** (`17.79 KB`) | **25.13 ms** | `0.00333` | **109.56 bits** |
| **Gated-Residual (`4x8`, SiLU)** | `full_zk`+`2Q`, v0.3 `FP4` Batched | 8 (`36.4%`) | **2** (`38`) | **21.90 KB** (`22.88 KB`) | **27.57 ms** | `0.00295` | **109.49 bits** |
| **Self-Attention + RMSNorm (`3x4`)** | `weights_only`, v0.3 `FP4` Batched | 32 (`45.0%`) | **4** (`133`) | **41.81 KB** (`44.20 KB`) | **50.12 ms** | `0.00305` | **107.76 bits** |
| **Transformer-Block (`4x4`)** *(v0.2 Baseline)* | `full_zk`, Unbatched `FP` | 54 (`42.9%`) | 190 (`190`) | 293.15 KB (`297.04 KB`) | 419.09 ms | `0.00712` | 14.15 bits |
| **Transformer-Block (`4x4`)** *(v0.3 Upgrade)* | `full_zk`+`2Q`, Batched `FP4`+ZK | 54 (`42.9%`) | **3** (`222`) | **76.85 KB** (`80.75 KB`) | **85.17 ms** | `0.00712` | **107.04 bits** |
| **Llama-Decoder-Block (`2H Causal+SwiGLU`)** | `full_zk`+`2Q`, Batched `FP4`+ZK | 78 (**`47.9%`**) | **3** (`294`) | **98.63 KB** (`104.18 KB`) | **111.23 ms** | `0.00258` | **106.61 bits** |

*(See full mathematical proofs and ablation discussion in [docs/tech_report.md](file:///Users/zhuxiaohu/Projects/zkjax/docs/tech_report.md). Benchmarks use `num_queries=4` for fast CI iteration; configure `num_queries=43..68` and `blowup_factor=8` for >=100-bit PCS query security.)*

## Running Tests & Demos

```bash
# Run all 23 kernel, GKR/BaseFold, security, and v0.3 upgrade tests
.venv/bin/pytest tests/ -v

# Run end-to-end MLP + Llama-block demo with binary roundtrip & tamper checks
.venv/bin/python examples/transparent_ai_demo.py

# Reproduce benchmark suite & v0.2 vs v0.3 Transformer ablation
.venv/bin/python examples/benchmark_suite.py
```
