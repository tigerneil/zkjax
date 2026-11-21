---
marp: true
theme: default
paginate: true
title: "zkjax v0.3: Hardware-Native Zero-Knowledge Proofs for Transparent AI"
description: "End-to-end F_{p^4} GKR, Sparse Deferred LogUp, 1-Pass Interleaved Batched BaseFold, 2Q ZK Blinding, and Verifiable Llama Blocks on JAX Pallas"
---

# `zkjax` v0.3: Hardware-Native Zero-Knowledge Proofs for Transparent AI

### Native `jax.make_jaxpr` + `jax.experimental.pallas` Cryptographic Stack

- **Fields & Tower**: BabyBear ($p = 15 \cdot 2^{27} + 1$) + end-to-end $\mathbb{F}_{p^4}$ challenges ($|\mathbb{F}_{p^4}| \approx 2^{123.6}$)
- **Proof System**: 4-Phase Batched GKR + Deferred Sparse LogUp + 1-Pass Interleaved BaseFold
- **ZK & Transport**: $2Q$-Query Vandermonde blinding + 124-bit leaf salts + compact binary codec (`ZKJR v0.3`)
- **Models Supported**: MLPs, Gated Residuals, Pre-RMSNorm Transformers, and Causal SwiGLU `llama_block`

---

## Slide 2: The Transparent AI Trust Gap

> **Did THESE committed weights compute THIS output—without exposing weights or user prompts?**

- **Unverifiable Black-Box Inference**: Cloud endpoints can swap models or alter logits unnoticed; auditors need cryptographic proof tied to a public `model_root`.
- **Two Privacy Regimes**:
  1. `privacy="weights_only"`: Private model weights (`params`), public inputs & outputs.
  2. `privacy="full_zk"` *(default $2Q$ blinding + salted leaves)*: Both weights and inputs stay secret.
- **Why Native JAX + Pallas**: No ONNX export, no $O(MKN)$ R1CS flattening, no external C++/Rust IPC boundary.

---

## Slide 3: End-to-End `zkjax` v0.3 Compilation & Proving Pipeline

```mermaid
flowchart LR
    A["@zkjax.verifiable\nfn(params, x)"] --> B["jax.make_jaxpr\nCompiler"]
    B --> C["Layered ZKCircuit\n(Virtual Wires + Zero-SC)"]
    C --> D["Pallas F_p / F_{p^4}\nKernels"]
    D --> E["4-Phase Batched GKR\n+ Sparse LogUp"]
    E --> F["1-Pass Interleaved\nBatched BaseFold + 2Q"]
    F --> G["ZKReceipt.to_bytes()\nVerify 25–112 ms"]
```

- Traces `jnp.matmul`, `slice`/`concatenate`, `RMSNorm`, `LayerNorm`, `causal_attention`, `multi_head_attention`, `swiglu_ffn`, and `llama_block`.

---

## Slide 4: BabyBear + Quartic Extension $\mathbb{F}_{p^4}$

$$\mathbb{F}_{p^2} = \mathbb{F}_p[u] / (u^2 - 11), \qquad \mathbb{F}_{p^4} = \mathbb{F}_{p^2}[v] / (v^2 - u) \cong \mathbb{F}_p[X] / (X^4 - 11)$$

- **BabyBear (`p = 2,013,265,921`)**: Products $a \cdot b < 2^{62}$ never overflow signed `jnp.int64` Pallas tiles; $2^{27}$ two-adicity supports radix-2 NTTs up to 134M elements (`Mersenne31` also supported).
- **123.6-Bit Interactive Soundness in Execution**: Every Sumcheck, MatMul, LogUp, GKR, and BaseFold challenge after transcript domain separation executes over $\mathbb{F}_{p^4}$.
- **Dual Prover/Verifier Design**: Vectorized JAX `(..., 4)` ops on Pallas + bit-identical pure-Python scalar `FP4` arithmetic on the verifier (zero XLA dispatch overhead).

---

## Slide 5: Pallas Hardware-Accelerated Kernels (`zkjax.pallas_kernels`)

| Module | Key Kernels | Architectural Optimization |
| :--- | :--- | :--- |
| **`field_kernels.py`** | `pallas_matmul_mod`, `pallas_field_fma` | 2D `BlockSpec` tiles streaming `K` with per-tile modular reduction |
| **`ntt_kernels.py`** | `pallas_ntt`, `pallas_intt`, `pallas_mobius_transform`, `pallas_coset_lde` | Stage-invariant `(N // 2,)` butterfly so all $\log_2 N$ stages reuse 1 cached XLA kernel |
| **`sumcheck_kernels.py`** | `pallas_mle_fold_fp4`, `pallas_batch_mle_fold_fp4`, `batch_sumcheck_deg2_round_fp4` | Dynamic challenge `Ref`s + arbitrary-$U$ stacked pair folding |
| **`hash_kernels.py`** | `pallas_poseidon2_permute`, `pallas_hash_leaves`, `poseidon2_compress_single` | Batched Pallas tree build on prover; scalar path compression on verifier |

---

## Slide 6: Thaler MatMul Sumcheck & Zero-Sumcheck Structural Gates

$$\widetilde{C}(r_i, r_j) = \sum_{k \in \{0,1\}^{v_k}} \widetilde{A}(r_i, k) \cdot \widetilde{B}(k, r_j) \pmod p$$

- **GKR Claim Propagation (`select_committed_wires`)**: Eliminates **36.4%–47.9%** of wire commitments (Transformer: `70 -> 40`; Llama-2H: `96 -> 50`).
- **Zero-Sumcheck Structural Gates (0 rounds, 0 PCS opens)**:
  - `transpose`: Coordinate swap $(r_j, r_i) \mapsto (r_i, r_j)$.
  - `reduce_sum`: Hypercube midpoint evaluation at $2^{-1}$.
  - `slice_cols` & `concat_cols`: Exact binary prefix bit substitution for multi-head attention (`llama_block` adds 24 gates at **0 extra PCS openings**).

---

## Slide 7: Range-Checked Euclidean Rescale & Deferred Sparse LogUp

$$\text{X\_raw} \equiv S \cdot Y + R \pmod p \quad \wedge \quad R \in \big[-\lfloor S/2 \rfloor,\, S-1-\lfloor S/2 \rfloor\big] \quad \wedge \quad Y \in [Q_{\min}, Q_{\max}]$$

- **Unique Division Against Modular Forgery**: Sparse 1D LogUp range proofs block arbitrary $Y', R' = X_{\text{raw}} - S \cdot Y'$ wrap-around attacks.
- **$O(\text{nnz})$ Deferred LogUp**: Non-linearities (`relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `exp`, `rsqrt`, `reciprocal`) check sparse `(table_idx, count)` sums and defer $H_\ell$ reciprocal openings to Phase 4 batch BaseFold.
- **`act(0)` Validity Compensation**: Reconciles zero-padded tensors with $\exp(0)=1$, $\sigma(0)=0.5$ on non-power-of-2 shapes.

---

## Slide 8: 1-Pass Interleaved Batched BaseFold & $2Q$ ZK Blinding

- **1-Pass Interleaved BaseFold (`open_multilinear`)**: Shares one $\mathbb{F}_{p^4}$ challenge $\alpha_i$ per round across both MLE Sumcheck folding and Reed–Solomon barycentric FRI folding on a single `lde_root`.
- **Column-Packed Batching (`open_multilinear_batch`)**: Groups equal-domain wires and LogUp reciprocals under packed Poseidon2 Merkle columns and combines all claims via random linear combination Sumcheck into **1 shared evaluation point $\alpha$**.
  - Transformer-Block PCS openings: **`190` $\to$ `3`** (`222` claims, `63.3x` reduction).
- **$2Q$-Query Vandermonde Blinding (`compute_zk_mask_vars`)**: Reserves $\ge 2Q+1$ masked slots in the high-variable vanishing subspace + 124-bit salted Poseidon2 Merkle leaves.

---

## Slide 9: Developer Experience & Binary Wire Format

```python
@zkjax.verifiable(frac_bits=7, table_bits=12, privacy="full_zk")
def private_llama(params, tokens):
    return zkjax.nn.llama_block(params, tokens, num_heads=2)

state = private_llama.commit(params, tokens)
pred, receipt = private_llama.prove(params, tokens, prover_state=state)
report = private_llama.verify(
    zkjax.ZKReceipt.from_bytes(receipt.to_bytes()),
    model_commitment=zkjax.ModelCommitment.from_bytes(state.public_commitment.to_bytes()),
)
assert report.valid
```

- **Versioned Binary Codecs (`serialization.py`)**: `ZKJC`/`ZKJP`/`ZKJM`/`ZKJR` (`v0.3`) omit redundant `leaf_digest` tuples in Merkle paths and verify standalone `ZKReceipt` payloads (`17.79 KB` MLP, `80.75 KB` Transformer, `104.18 KB` Llama-2H).

---

## Slide 10: Direct Ablation — Transformer-Block (`v0.2` vs `v0.3`)

| Metric (`4x4` Pre-RMSNorm, `full_zk`, `Q7.12`) | `v0.2` Unbatched $\mathbb{F}_p$ | `v0.3` Batched $\mathbb{F}_{p^4}$ + `2Q` | Improvement |
| :--- | :---: | :---: | :---: |
| **PCS Openings** | `190` (`190` claims) | **`3`** (`222` claims) | **`63.3x` fewer** |
| **Proof Size (Wire Binary)** | `293.15 KB` | **`76.85 KB`** (`80.75 KB` receipt) | **`3.81x` smaller** |
| **Warm Verification Time** | `419.09 ms` | **`85.17 ms`** (`135.0x` vs prove) | **`4.92x` faster** |
| **Active Algebraic Soundness** | `14.15 bits` | **`107.04 bits`** | **`+92.89 bits`** |

---

## Slide 11: Full Benchmark Suite (`examples/benchmark_suite.py`)

Measured on macOS CPU Pallas `interpret=True` (`Q7.12`, `num_queries=4`, BabyBear):

| Architecture | Gates (`Wires Saved`) | Opens (`Claims`) | Proof (`Wire`) | Warm Prove | Warm Verify | MAE | Soundness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-2L (`weights_only`)** | 8 (`38.5%`) | `4` (`34`) | `16.83 KB` | `1,373.91 ms` | **`25.13 ms`** | `0.00333` | `109.56b` |
| **Gated-Residual (`full_zk`+`2Q`)** | 8 (`36.4%`) | `2` (`38`) | `21.90 KB` | `2,544.33 ms` | **`27.57 ms`** | `0.00295` | `109.49b` |
| **Self-Attention + RMSNorm** | 32 (`45.0%`) | `4` (`133`) | `41.81 KB` | `5,717.75 ms` | **`50.12 ms`** | `0.00305` | `107.76b` |
| **Transformer-Block (`v0.3`)** | 54 (`42.9%`) | **`3`** (`222`) | **`76.85 KB`** | `11,498.18 ms` | **`85.17 ms`** | `0.00712` | **`107.04b`** |
| **Llama-Decoder-Block (`2H`)** | 78 (`47.9%`) | **`3`** (`294`) | **`98.63 KB`** | `15,313.83 ms` | **`111.23 ms`** | `0.00258` | **`106.61b`** |

---

## Slide 12: Verification Guarantees & Next Milestones

- **100% Test Coverage**: `23/23` pytest suites pass (`101.46 s`), including $\mathbb{F}_{p^4}$ Pallas folding, interleaved BaseFold forgery rejection, `2Q` blinding hiding, wire codec round-trips, and Llama-2H proofs.
- **Honest Deployment Scope**: Benchmarks use `num_queries=4, blowup_factor=4` for fast CPU `interpret=True` iteration; production `>= 100-bit` deployments use `blowup_factor=8, num_queries=43–68`.
- **v0.4 Roadmap**:
  1. Multi-device H100 (Triton GPU) & TPU v5p (Mosaic) proving via `jax.experimental.shard_map`.
  2. Built-in `security_level=128` preset with Fiat–Shamir grinding.
  3. Strided RoPE & Grouped-Query Attention (GQA) zero-Sumcheck slicing.
