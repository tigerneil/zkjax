---
marp: true
theme: default
paginate: true
title: "zkjax: JAX Pallas Zero-Knowledge Proof Framework for Transparent AI"
description: "Hardware-accelerated GKR, Sumcheck, LogUp, and BaseFold/FRI proofs for JAX neural networks"
---

# `zkjax`: Hardware-Accelerated Zero-Knowledge Proofs for Transparent AI

### Native JAX `jaxpr` Compiler + Pallas Cryptographic Kernels

- **Framework**: JAX (`jax.make_jaxpr`) + Pallas (`jax.experimental.pallas`)
- **Proof System**: Layered GKR + Thaler MatMul Sumcheck + LogUp Lookups + BaseFold/FRI PCS
- **Prime Fields**: `BabyBear` ($p = 15 \cdot 2^{27} + 1$) & `Mersenne31` ($p = 2^{31} - 1$)

---

## Slide 2: The Transparent AI Challenge

> **How do you prove an AI prediction came from an audited model without exposing private model weights or sensitive user inputs?**

- **Black-Box AI APIs**: Users have no guarantee whether an API provider swapped a large model for a cheaper distilled model or altered outputs.
- **Confidential Weights & Data**: Model owners cannot publish proprietary weights, and healthcare/finance users cannot disclose raw inputs.
- **The Traditional zkML Bottleneck**: Exporting JAX/PyTorch $\to$ ONNX $\to$ external C++/Rust provers breaks the ML workflow and incurs massive memory overhead.

---

## Slide 3: `zkjax` End-to-End Architecture

```mermaid
flowchart LR
    A["@zkjax.verifiable\nfn(params, x)"] --> B["jax.make_jaxpr\nCircuit Compiler"]
    B --> C["QuantConfig (S = 2^6)\n+ Auto Rescale Gates"]
    C --> D["Pallas Forward Execution\n& Witness Generation"]
    D --> E["GKR + Sumcheck + LogUp\n+ BaseFold/FRI Prover"]
    E --> F["Compact ZKReceipt\n& Public ModelCommitment"]
```

- **Zero DSL Boilerplate**: Write standard JAX (`jnp.matmul`, `jax.nn.relu`, `zkjax.nn.gelu`, `+`, `*`).
- **Two Privacy Modes**:
  1. `privacy="weights_only"`: Private weights, public inputs & outputs.
  2. `privacy="full_zk"`: Both model weights and user inputs remain cryptographically private.

---

## Slide 4: Why BabyBear ($\mathbb{F}_p$) + 64-Bit JAX?

$$p = 15 \cdot 2^{27} + 1 = 2013265921 < 2^{31}$$

- **Overflow-Free `int64` Register Arithmetic**:
  - For any $a, b \in \mathbb{F}_p$, $a \cdot b < 2^{62} < 2^{63} - 1$, so products fit directly inside signed `jnp.int64` tiles in Pallas without multi-word limb carries.
- **High Two-Adicity ($2^{27}$) for Fast Radix-2 NTT**:
  - Primitive root $g = 31$ provides $2^k$-th roots of unity $\omega_{2^k} = 31^{15 \cdot 2^{27-k}} \bmod p$ for all power-of-two domains up to $2^{27}$.
- **Quadratic Extension $\mathbb{F}_{p^2} = \mathbb{F}_p[u]/(u^2 - 11)$**:
  - Boosts challenge soundness beyond 62 bits while keeping base-field trace execution compact.

---

## Slide 5: Pallas Hardware-Accelerated Kernels (`zkjax.pallas_kernels`)

Every cryptographic bottleneck is implemented via `jax.experimental.pallas.pallas_call` with `BlockSpec` memory tiling:

| Kernel Module | Pallas Kernel Functions | Key Optimization |
| :--- | :--- | :--- |
| **`field_kernels.py`** | `pallas_matmul_mod`, `pallas_field_add/sub/mul/fma` | 2D grid `(M // bm, N // bn)` streaming over `K` tiles with per-tile modular reduction |
| **`ntt_kernels.py`** | `pallas_ntt`, `pallas_intt`, `pallas_coset_lde` | Stage-invariant `(N // 2,)` butterfly shape so all $\log_2 N$ stages reuse 1 XLA kernel |
| **`sumcheck_kernels.py`** | `pallas_mle_fold`, `pallas_sumcheck_deg2/deg3_round` | Dynamic `r_ref` input + fused $t \in \{0,1,2,3\}$ round polynomial evaluation |
| **`hash_kernels.py`** | `pallas_poseidon2_permute`, `pallas_poseidon2_compress` | Width-8 $x^7$ S-box sponge + batch 2-to-1 Davies-Meyer Merkle tree construction |

---

## Slide 6: Thaler's $O(N^2)$ GKR MatMul Sumcheck

Instead of $O(MKN)$ R1CS constraints for $C = A \cdot B \bmod p$, `zkjax` proves matrix multiplication via **Multilinear Extensions (MLE)**:

$$\widetilde{C}(r_i, r_j) = \sum_{k \in \{0,1\}^{\log_2 K}} \widetilde{A}(r_i, k) \cdot \widetilde{B}(k, r_j) \pmod p$$

1. **Fold $A$ along $r_i$**: Compute $f_A(k) = \widetilde{A}(r_i, k)$ in $O(MK)$ via `pallas_mle_fold`.
2. **Fold $B$ along $r_j$**: Compute $f_B(k) = (B \cdot \text{eq}(r_j, \cdot))[k]$ in $O(KN)$ via `pallas_matmul_mod`.
3. **Run $\log_2 K$ Sumcheck Rounds**: Fused `pallas_sumcheck_deg2_round` reduces the claim to point evaluations $\widetilde{A}(r_i, r_k)$ and $\widetilde{B}(r_k, r_j)$.

---

## Slide 7: LogUp Lookup Arguments for Non-Linear Activations

How does `zkjax` prove `ReLU`, `GELU`, `SiLU`, `Sigmoid`, and `Tanh` over $\mathbb{F}_p$?

$$\sum_{i \in \{0,1\}^k} \frac{1}{\gamma - (x_i + \beta y_i)} \equiv \sum_{j=0}^{|T|-1} \frac{m_j}{\gamma - (t_{x,j} + \beta t_{y,j})} \pmod p$$

- **Reciprocal Well-Formedness (`prove_sumcheck_triple`)**:
  $$\sum_{i \in \{0,1\}^k} \widetilde{\text{eq}}(\rho, i) \cdot h(i) \cdot (\gamma - x(i) - \beta y(i)) = 1 \pmod p$$
- **Hypercube Sum Binding**:
  Opens $\widetilde{h}$ at the midpoint $(2^{-1}, \dots, 2^{-1})$ via BaseFold/FRI to verify $\sum_i h(i) \equiv 2^k \cdot \widetilde{h}(2^{-1}, \dots, 2^{-1}) \pmod p$.

---

## Slide 8: Exact Fixed-Point Rescaling Across Deep Networks

Multiplying two scale-$S$ ($S = 2^6 = 64$) numbers yields scale $S^2$. Without rescaling, activations would overflow $p$ after 3 layers.

- **Automatic Compiler Insertion**: `compile_jax_to_zk_circuit` inserts a `rescale` gate after every `matmul` and `mul`.
- **Algebraic Rescale Identity**:
  $$\widetilde{Y_{\text{raw}}}(r) \equiv S \cdot \widetilde{Y_{\text{rescaled}}}(r) + \widetilde{R}(r) \pmod p$$
  where the remainder tensor $R \in [-S/2, S/2]$ is committed via BaseFold/FRI and opened at the GKR challenge point $r$.

---

## Slide 9: Developer Experience & Benchmark Results

```python
@zkjax.verifiable(frac_bits=6, table_bits=11, privacy="weights_only")
def mlp_scorer(params, x):
    h = jax.nn.relu(x @ params["w1"] + params["b1"])
    return zkjax.nn.gelu(h @ params["w2"] + params["b2"])

state = mlp_scorer.commit(params, x)
pred, receipt = mlp_scorer.prove(params, x, prover_state=state)
report = mlp_scorer.verify(receipt, model_commitment=state.public_commitment, public_inputs=x)
assert report.valid
```

| Metric | Value (2-Layer ReLU+GELU MLP, 8 Gates) |
| :--- | :--- |
| **Max Quantization Error vs. `float32`** | **`0.0082`** ($S = 64$) |
| **JIT-Cached Full Test Suite (11 Suites)** | **`22.60 s`** ($39\times$ speedup via `@lru_cache` Pallas kernels) |
| **Single Inference Prover / Verifier Time** | **`4.80 s` / `2.23 s`** (CPU Pallas `interpret=True`) |
| **Tamper Detection (Weights / Inputs / Outputs)** | **100% deterministic rejection** |
