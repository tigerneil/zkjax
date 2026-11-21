# Building `zkjax` v0.3: End-to-End $\mathbb{F}_{p^4}$ GKR, Batched BaseFold, and Verifiable Llama Blocks on JAX Pallas

Modern AI models increasingly sit behind opaque inference APIs in finance, healthcare, enterprise automation, and decentralized compute markets. Across every high-stakes deployment, users and auditors face the same trust gap: **how can we mathematically verify that a model's output was genuinely computed by an audited snapshot (`model_root`) on a specific input—without forcing the model owner to expose proprietary weights or the user to reveal sensitive prompts?**

Most Zero-Knowledge Machine Learning (ZKML) stacks export models out of Python into ONNX or custom DSLs, flatten $(M \times K) \times (K \times N)$ matrix multiplications into $O(MKN)$ R1CS/PlonK constraints, and pay heavy witness-generation and external-IPC serialization overhead.

**`zkjax` v0.3** takes a native compiler-first path. With a single `@zkjax.verifiable` decorator, standard JAX functions—from 2-layer MLPs to full Transformers and causal SwiGLU Llama decoder blocks—are traced via `jax.make_jaxpr`, lowered into layered GKR + sparse LogUp circuits, proven using **JAX Pallas (`jax.experimental.pallas`)** finite-field kernels over BabyBear's 123.6-bit quartic extension $\mathbb{F}_{p^4}$, committed via **1-pass Interleaved Batched BaseFold** with $2Q$-query Vandermonde ZK blinding, and serialized into compact binary `ZKReceipt` payloads verified in **25–112 ms**.

*(For full formal proofs and security derivations, see the [zkjax v0.3 Technical Report](./tech_report.md).)*

---

## 1. What Changed Between v0.1, v0.2, and v0.3

Rather than bolting cryptographic checks onto an external framework, we iterated `zkjax` through two focused soundness and systems upgrades:

| Version | Key Milestone | Security & Systems Impact |
| :--- | :--- | :--- |
| **v0.1 Prototype** | Pallas Kernels + Base GKR/LogUp/FRI | Proved `int64`-safe BabyBear Pallas kernels (`~39x` speedup via stage-invariant `@lru_cache`), but had split hypercube/FRI roots and un-range-checked `rescale`. |
| **v0.2 Security & Transformers** | Euclidean Rescale + Unified BaseFold + Scalar Verify | Closed modular `rescale` wrap-around via sparse 1D range proofs, unified Möbius–FRI under one `lde_root`, salted Poseidon2 leaves (`zk_seed`), added `RMSNorm`/`Self-Attention`, and sped up single-path scalar verification `12.6x–16.7x`. |
| **v0.3 Production Cryptographic Stack** | **End-to-End $\mathbb{F}_{p^4}$ + Batched Interleaved BaseFold + $2Q$ ZK + Wire Codec + Llama** | Lifted interactive challenges to 123.6-bit $\mathbb{F}_{p^4}$ (`14.15 -> 107.04` active bits), batched `190 -> 3` Transformer PCS openings (`76.85 KB` proof, `85.17 ms` verify), added $2Q$ Vandermonde LDE blinding, binary `.to_bytes()` wire serialization, and zero-Sumcheck `slice_cols`/`concat_cols` for `llama_block`. |

```mermaid
flowchart LR
    A["JAX Model fn(params, x)"] --> B["jax.make_jaxpr Compiler"]
    B --> C["Layered ZKCircuit\n(Virtual Wires + Zero-Sumcheck Ops)"]
    C --> D["Pallas F_p / F_{p^4} Kernels\n(MatMul, NTT, Möbius, Sumcheck, Poseidon2)"]
    D --> E["4-Phase Batched GKR\n+ Deferred Sparse LogUp"]
    E --> F["1-Pass Interleaved BaseFold\n(Column-Packed + 2Q Blinding)"]
    F --> G["Binary ZKReceipt (.to_bytes)\nVerify in 25–112 ms"]
```

---

## 2. BabyBear + $\mathbb{F}_{p^4}$ Extension Fields on JAX Pallas

### 2.1 Why BabyBear Fit Pallas `int64` Tiles

`zkjax` runs in 64-bit JAX (`jax_enable_x64=True`) over 31-bit primes—defaulting to **BabyBear** ($p = 15 \cdot 2^{27} + 1 = 2,013,265,921$, generator $g = 31$, two-adicity $2^{27}$) with **Mersenne31** ($2^{31} - 1$) also supported ([field.py](../zkjax/field.py)):

- **Zero Overflow Before Reduction**: Any product $a \cdot b < 2^{62} < 2^{63} - 1$ stays inside signed `jnp.int64` registers inside Pallas SRAM tiles without multi-limb carry logic.
- **Radix-2 NTTs up to $2^{27}$**: $2^{27} \mid (p - 1)$ supports Cooley–Tukey radix-2 NTTs and $4\times$ shifted-coset Low-Degree Extensions (`pallas_coset_lde`).

Because 31-bit base-field challenges yield only `~14–17 bits` of multi-round algebraic soundness, v0.3 lifts **every interactive Sumcheck, LogUp, GKR, and BaseFold folding challenge** into BabyBear's quartic extension tower ($\xi = 11$):

$$\mathbb{F}_{p^2} = \mathbb{F}_p[u] / (u^2 - 11), \qquad \mathbb{F}_{p^4} = \mathbb{F}_{p^2}[v] / (v^2 - u) \cong \mathbb{F}_p[X] / (X^4 - 11), \qquad |\mathbb{F}_{p^4}| = p^4 \approx 2^{123.63}$$

Crucially, `QuarticExtensionField` provides **both** vectorized JAX `(..., 4)` ops (powering Pallas `pallas_mle_fold_fp4`, `pallas_sumcheck_deg2_round_fp4`, and arbitrary-$U$ batched kernels `pallas_batch_mle_fold_fp4` / `batch_sumcheck_deg2_round_fp4` in [sumcheck_kernels.py](../zkjax/pallas_kernels/sumcheck_kernels.py)) **and** bit-identical pure-Python tuple arithmetic for the verifier—avoiding XLA dispatch latency on small verification checks.

### 2.2 Stage-Invariant Pallas Caching

Inside [ntt_kernels.py](../zkjax/pallas_kernels/ntt_kernels.py) and [sumcheck_kernels.py](../zkjax/pallas_kernels/sumcheck_kernels.py), butterfly stages reshape `(u, v)` halves into a constant `(N // 2,)` shape and pass scalar challenges as dynamic `(1,)` / `(4,)` `BlockSpec` `Ref`s instead of static closure constants. All $\log_2 N$ NTT/Möbius stages and hundreds of Sumcheck rounds reuse cached `@lru_cache` Pallas executables without XLA recompilation storms.

---

## 3. GKR + Zero-Sumcheck Structural Gates + Deferred Sparse LogUp

### 3.1 Avoiding $O(MKN)$ R1CS Blowup & Cutting 36%–48% of Wire Commitments

In [sumcheck.py](../zkjax/proofs/sumcheck.py), `prove_matmul_sumcheck_fp4` proves $C = A \cdot B \pmod p$ over padding dimensions $(M_{\text{pad}}, K_{\text{pad}}, N_{\text{pad}})$ in $\log_2 K_{\text{pad}}$ $\mathbb{F}_{p^4}$ Sumcheck rounds:

$$\widetilde{C}(r_i, r_j) = \sum_{k \in \{0,1\}^{v_k}} \widetilde{A}(r_i, k) \cdot \widetilde{B}(k, r_j) \pmod p$$

Even better, `select_committed_wires` in [gkr.py](../zkjax/proofs/gkr.py) separates committed wires (`input_wires`, `weight_wires`, `rescale` outputs, non-output lookup outputs, multi-consumer nodes) from **virtual GKR wires** (`matmul_raw`, `mul_raw`, `transpose`, `reduce_sum`, broadcasts, `slice_cols`, `concat_cols`, single-consumer linear ops, and verifier-evaluated outputs). On a 54-gate Transformer block, **`30` of `70` wires (`42.9%`)** require zero commitments; on a 78-gate 2-head Llama block, **`46` of `96` wires (`47.9%`)** vanish virtually.

For Transformer and multi-head causal Llama architectures (`causal_attention`, `multi_head_attention`, `swiglu_ffn`, `llama_block` in [nn.py](../zkjax/tracer/nn.py)), several structural ops verify in **$O(1)$ verifier work with zero Sumcheck rounds**:
- **`transpose`**: $\widetilde{B_{\text{pad}}}(r_j, r_i) \equiv \widetilde{A_{\text{pad}}}(r_i, r_j)$.
- **`reduce_sum`**: $\widetilde{y_{\text{pad}}}(r_i) \equiv 2^{v_n} \cdot \widetilde{X_{\text{pad}}}(r_i, 2^{-1}, \dots, 2^{-1})$.
- **`slice_cols` & `concat_cols`**: Map multi-head column slices and head concatenations via exact binary prefix bit substitutions—adding `24` extra gates between Transformer and 2-head Llama (`54 -> 78`) at **zero additional PCS openings (`3 -> 3`)**.

### 3.2 Range-Checked Euclidean Rescale & Sparse Deferred LogUp

Fixed-point multiplications double the scale ($S \to S^2$). Simply checking $\widetilde{X_{\text{raw}}}(r) \equiv S \cdot \widetilde{Y}(r) + \widetilde{R}(r) \pmod p$ is unsafe without bounds on $R$ and $Y$, because a malicious prover could pick any forged $Y'$ and solve for $R' = X_{\text{raw}} - S \cdot Y' \pmod p$. `zkjax` pairs the algebraic identity with two sparse $O(\text{nnz})$ 1D LogUp range proofs enforcing $\text{signed}(R) \in [-\lfloor S/2 \rfloor, S - 1 - \lfloor S/2 \rfloor]$ and $\text{signed}(Y) \in [Q_{\min}, Q_{\max}]$ ([lookup.py](../zkjax/proofs/lookup.py)).

Non-linearities (`relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `exp`, `rsqrt`, `reciprocal`) are proven via quantized lookup tables (`table_bits=12`, `4,096` entries) with sparse multiplicity accounting, `act(0)` validity-mask compensation on non-power-of-2 shapes ($\widetilde{y_{\text{lookup}}} = \widetilde{y_{\text{table}}} + (1 - \widetilde{M_{\text{valid}}})\text{act}(0)$), and **deferred LogUp claim batching** (`prove_deferred_logup_sumcheck`) so reciprocal vectors $H_\ell$ are committed and opened together with model wires.

---

## 4. 1-Pass Interleaved Batched BaseFold, $2Q$ ZK Blinding, and Binary Wire Format

Three PCS upgrades in [fri.py](../zkjax/pcs/fri.py) and [serialization.py](../zkjax/serialization.py) drive v0.3's proof size and verifier latency gains:

1. **1-Pass Interleaved Monomial-Basis BaseFold**: Pallas Fast Möbius Transform $\mathcal{M}(w)$ maps Boolean hypercube tables to monomial coefficients $P(Z) = \sum c_j Z^j$, committed onto a single shifted-coset LDE Merkle root `lde_root` (no split-tree soundness gap). `open_multilinear` runs one combined $\mathbb{F}_{p^4}$ Sumcheck + barycentric FRI folding loop reusing the same challenge $\alpha_i$ per round, halving Merkle commitments per opening.
2. **Column-Packed Batched Multi-Opening (`batched_pcs=True`)**: [`commit_multilinear_packed`](../zkjax/pcs/fri.py) groups equal-domain tensors across columns under shared Poseidon2 leaf digests. In Phase 4 of GKR proving, [`open_multilinear_batch`](../zkjax/pcs/fri.py) collapses all accumulated claims (`222` claims on Transformer, `294` on Llama) into **1 random linear combination Sumcheck** and **1 shared evaluation point $\alpha$** per bucket—cutting Transformer PCS openings from **`190` down to `3`**.
3. **$2Q$-Query Vandermonde Blinding + Salted Leaves + Wire Codec**: Under `privacy="full_zk"` and private model weights, [`_apply_zk_blinding`](../zkjax/pcs/fri.py) reserves $\ge 2Q + 1$ masked slots in a vanishing high-variable subspace (`compute_zk_mask_vars`) prior to Möbius/NTT encoding, paired with 124-bit CSPRNG Poseidon2 leaf salts (`zk_seed`). Versioned binary encoders (`ZKJC`/`ZKJP`/`ZKJM`/`ZKJR` v0.3) strip duplicate Merkle `leaf_digest` tuples (recomputing them from leaves on decode) and drop Transformer wire receipts to **`80.75 KB`**.

---

## 5. Quickstart: Verifiable Llama Block in Pure JAX

```python
import zkjax

@zkjax.verifiable(frac_bits=7, table_bits=12, privacy="full_zk")
def private_llama(params, tokens):
    return zkjax.nn.llama_block(params, tokens, num_heads=2)

# 1. Commit private weights (2Q-blinded + 124-bit salted Poseidon2)
prover_state = private_llama.commit(params, tokens)
pub_comm = prover_state.public_commitment

# 2. Prove on Pallas F_{p^4} (batched BaseFold enabled by default)
pred, receipt = private_llama.prove(params, tokens, prover_state=prover_state)

# 3. Serialize & verify in ~111 ms without seeing weights or private tokens
report = private_llama.verify(
    zkjax.ZKReceipt.from_bytes(receipt.to_bytes()),
    model_commitment=zkjax.ModelCommitment.from_bytes(pub_comm.to_bytes()),
)
assert report.valid
print(f"Verified {report.num_gates_verified} gates in {report.verify_time_ms:.2f} ms ({report.active_soundness_bits:.1f}b)")
```

---

## 6. Verified Benchmarks (CPU Pallas `interpret=True`, `Q7.12`, BabyBear)

All numbers below were measured via [`examples/benchmark_suite.py`](../examples/benchmark_suite.py) (`num_queries=4`, macOS CPU `interpret=True`), with **23/23 pytest suites passing** (`101.46 s`):

| Architecture | Mode & Protocol | Gates (`Wires Saved`) | PCS Opens (`Claims`) | Proof (`Wire Receipt`) | Warm Prove | Warm Verify (`Ratio`) | MAE vs `f32` | Active Soundness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-2L (`2x4->8->4`)** | `weights_only`, v0.3 `FP4` Batched | 8 (`38.5%`) | **4** (`34`) | **16.83 KB** (`17.79 KB`) | `1,373.91 ms` | **25.13 ms** (`54.7x`) | `0.00333` | **109.56 bits** |
| **Gated-Residual (`4x8`, SiLU)** | `full_zk`+`2Q`, v0.3 `FP4` Batched | 8 (`36.4%`) | **2** (`38`) | **21.90 KB** (`22.88 KB`) | `2,544.33 ms` | **27.57 ms** (`92.3x`) | `0.00295` | **109.49 bits** |
| **Self-Attention + RMSNorm (`3x4`)** | `weights_only`, v0.3 `FP4` Batched | 32 (`45.0%`) | **4** (`133`) | **41.81 KB** (`44.20 KB`) | `5,717.75 ms` | **50.12 ms** (`114.1x`) | `0.00305` | **107.76 bits** |
| **Transformer-Block (`4x4`)** *(v0.2)* | `full_zk`, Unbatched `FP` | 54 (`42.9%`) | 190 (`190`) | 293.15 KB (`297.04 KB`) | `3,149.68 ms` | 419.09 ms (`7.5x`) | `0.00712` | 14.15 bits |
| **Transformer-Block (`4x4`)** *(v0.3)* | `full_zk`+`2Q`, Batched `FP4`+ZK | 54 (`42.9%`) | **3** (`222`) | **76.85 KB** (`80.75 KB`) | `11,498.18 ms` | **85.17 ms** (`135.0x`) | `0.00712` | **107.04 bits** |
| **Llama-Decoder-Block (`2H`)** | `full_zk`+`2Q`, Batched `FP4`+ZK | 78 (**`47.9%`**) | **3** (`294`) | **98.63 KB** (`104.18 KB`) | `15,313.83 ms` | **111.23 ms** (`137.7x`) | `0.00258` | **106.61 bits** |

### Key Takeaways & Honest Tradeoffs
- **Transformer v0.2 -> v0.3 Ablation**: Batching and $\mathbb{F}_{p^4}$ folding cut PCS openings **`63.3x`** (`190 -> 3`), compress proof size **`3.81x`** against v0.2 binary unbatched (`293.15 -> 76.85 KB`, or **`6.65x`** vs v0.2's `511.22 KB`), speed up verification **`4.92x`** (`419.09 -> 85.17 ms`, **`135.0x` faster than proving**), and boost active algebraic soundness **`+92.89 bits`** (`14.15 -> 107.04 bits`).
- **Prover Tradeoff on CPU `interpret=True`**: Running $\mathbb{F}_{p^4}$ (`4x` coordinates) plus $2Q$ blinding on single-host Python Pallas interpretation increases Transformer warm proving (`3.15 s -> 11.50 s`), highlighting why GPU Triton and TPU Mosaic execution—which parallelize across SIMD/tensor lanes—are our top v0.4 engineering priority.
- **Production Security Profile**: The benchmark suite uses `num_queries=4, blowup_factor=4` for fast local iteration. Deploying at `>= 100-bit` end-to-end soundness pairs v0.3's `106.6–109.6 bit` $\mathbb{F}_{p^4}$ algebraic soundness and $2Q$ blinding with `blowup_factor=8` and `num_queries=43–68`.

---

## Explore & Reproduce

```bash
.venv/bin/pytest tests/ -v                     # 23/23 unit, security & Llama tests
.venv/bin/python examples/transparent_ai_demo.py  # MLP + Llama wire roundtrip & tamper checks
.venv/bin/python examples/benchmark_suite.py      # Full 6-architecture ablation benchmark
```
