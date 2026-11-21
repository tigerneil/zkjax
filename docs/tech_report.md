# zkjax v0.3 Technical Report: End-to-End $\mathbb{F}_{p^4}$ GKR, Batched Interleaved BaseFold, $2Q$-Query ZK Blinding, and Verifiable Llama Blocks on JAX Pallas

**Authors:** `zkjax` Research & Cryptography Engineering  
**Version:** `0.3.0`  
**Repository:** [zkjax](file:///Users/zhuxiaohu/Projects/zkjax)

---

## Abstract

Verifying that a machine learning prediction was genuinely produced by a committed set of neural network weights—without exposing proprietary model parameters or sensitive user prompts—is a foundational requirement for **Transparent AI**. Existing Zero-Knowledge Machine Learning (ZKML) systems either compile neural networks into flat R1CS/PlonK constraints that incur $O(MKN)$ witness blowup on matrix multiplications, or rely on external C++/Rust provers disconnected from modern ML compiler stacks.

We present **`zkjax` v0.3**, a pure-JAX, hardware-portable Zero-Knowledge Proof framework built natively on **`jax.experimental.pallas`** kernels and automatic **`jax.make_jaxpr`** graph compilation. Building on the soundness foundations introduced in v0.2 (range-checked Euclidean fixed-point rescaling, Möbius–FRI BaseFold binding, Poseidon2 leaf salting, GKR claim propagation, and scalar verification paths), `zkjax` v0.3 closes five major cryptographic and systems gaps identified in the v0.2 roadmap:

1. **End-to-End $\mathbb{F}_{p^4}$ Extension-Field Execution:** All interactive challenges after transcript domain separation—across Pallas Sumcheck kernels, Thaler MatMul Sumcheck, sparse $O(\text{nnz})$ LogUp lookups, GKR backward claim propagation, and BaseFold PCS folding—execute directly over BabyBear's quartic extension $\mathbb{F}_{p^4}$ ($|\mathbb{F}_{p^4}| \approx 2^{123.63}$), raising active single-run algebraic soundness from **`14.15 bits`** to **`106.61–109.56 bits`** (`+92.89 bits` on the 54-gate Transformer block).
2. **1-Pass Interleaved BaseFold + Column-Packed Batched Multi-Opening (`batched_pcs=True`):** Replaces the dual-phase BaseFold opening with a true 1-pass interleaved protocol that shares Sumcheck folding challenges with coset FRI folding, and aggregates all equal-domain committed tensors and delayed LogUp reciprocals ($H_\ell$) into column-packed Poseidon2 Merkle trees opened at a single shared point via batch Sumcheck. On the 54-gate Full-ZK Transformer block, PCS openings drop **`63.3x`** (`190 -> 3` across `222` evaluation claims), proof size drops **`3.8x`** against v0.2 binary unbatched (`293.15 KB -> 76.85 KB`, **`6.65x`** vs v0.2's `511.22 KB`), and verification speeds up **`4.92x`** (`419.09 ms -> 85.17 ms`, **`135.0x` faster than proving**).
3. **Information-Theoretic $2Q$-Query Vandermonde ZK Blinding:** Combines 124-bit CSPRNG Poseidon2 Merkle leaf salting with deterministic vanishing-polynomial masking $w(X) + Z_H(X)\cdot R(X)$ reserving $\ge 2Q$ blind degrees of freedom prior to BaseFold commitment (`compute_zk_mask_vars`, `_apply_zk_blinding`).
4. **Compact Versioned Binary Wire Serialization ([serialization.py](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/serialization.py)):** Introduces big-endian binary encoders (`ZKJC`/`ZKJP`/`ZKJM`/`ZKJR` `v0.3`) that elide redundant `MerkleOpening.leaf_digest` tuples (recomputing them deterministically from revealed leaves during verification), yielding compact **`17.79 KB`** (MLP-2L), **`80.75 KB`** (54-gate Transformer), and **`104.18 KB`** (78-gate Llama Decoder Block) self-contained `ZKReceipt` payloads.
5. **Modern LLM Decoder Primitives (`llama_block`):** Compiles multi-head causal self-attention (`causal_attention`, `multi_head_attention`), `swiglu_ffn`, and `RMSNorm` via zero-Sumcheck GKR `slice_cols` and `concat_cols` gates ([nn.py](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py), [gkr.py](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/gkr.py)). A 2-head, 206-param, 78-gate Full-ZK `llama_block` eliminates **`47.9%`** of wire commitments (`96 -> 50`), proves in `15.31 s` (CPU `interpret=True`), verifies in **`111.23 ms`** (**`137.7x` faster verify**), produces a **`98.63 KB`** proof (`104.18 KB` receipt), achieves **`0.00258` MAE** vs `float32`, and enforces **`106.61 bits`** of $\mathbb{F}_{p^4}$ algebraic soundness.

---

## 1. Introduction & System Architecture

Deploying frontier AI models in regulated, adversarial, or decentralized settings requires three simultaneous cryptographic guarantees:

1. **Model Weight Provenance:** Auditors and users require cryptographic assurance that every inference call uses the exact committed model snapshot (`model_root`) rather than a silently swapped, quantized, or distilled model.
2. **Execution Integrity:** Downstream consumers require mathematical proof that output logits $y = f_\theta(x)$ follow faithfully from architecture $f$, committed parameters $\theta$, and input $x$.
3. **Weight & Prompt Confidentiality:** Providers cannot disclose proprietary weights $\theta$ (`privacy="weights_only"`), and users in sensitive verticals cannot disclose inputs $x$ (`privacy="full_zk"`).

```mermaid
flowchart LR
    A["JAX Model fn(params, x)"] --> B["make_jaxpr Compiler (slice/concat/Transformer/Llama)"]
    B --> C["Layered ZKCircuit (Virtual Wires + Zero-Sumcheck Ops)"]
    C --> D["Pallas F_p / F_{p^4} Witness & Sumcheck Kernels"]
    D --> E["4-Phase Batched GKR + Deferred Sparse LogUp"]
    E --> F["1-Pass Interleaved BaseFold (Column-Packed + 2Q Blinding)"]
    F --> G["Binary Wire ZKReceipt (.to_bytes) + SoundnessReport"]
```

### Why Native JAX Pallas + Sumcheck/GKR?

Traditional zkSNARK toolchains flatten $(M \times K) \times (K \times N)$ matrix multiplications into $O(MKN)$ scalar constraints inside R1CS or PlonKish tables, incurring NTT witness blowup over degree-$O(MKN)$ polynomials. By contrast:
- **Thaler's MatMul GKR Sumcheck** ([`prove_matmul_sumcheck_fp4`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/sumcheck.py#L554-L600)) proves $C = A \cdot B \pmod p$ in **$\log_2 K$ $\mathbb{F}_{p^4}$ rounds** with zero intermediate trace commitments, reducing a claim on $\widetilde{C}(r_i, r_j)$ directly to $\widetilde{A}(r_i, r_k)$ and $\widetilde{B}(k, r_j)$.
- **JAX Pallas (`jax.experimental.pallas`)** expresses finite-field MatMul, radix-2 NTT/INTT, Fast Möbius Transform, Poseidon2 hashing, and both $\mathbb{F}_p$ and batched $\mathbb{F}_{p^4}$ Sumcheck folding in one portable kernel DSL running on CPU (`interpret=True`), NVIDIA/AMD GPUs (Triton), and Google Cloud TPUs (Mosaic).

---

## 2. Evolution from v0.1 through v0.3

While v0.2 resolved critical arithmetic/binding bugs (F1–F6), three practical cryptographic and systems limitations remained open in its roadmap. Table 1 summarizes how v0.3 closes them alongside v0.2's security baseline.

| Milestone | Scope | Key Limitations Addressed | Mechanism Implemented |
| :--- | :--- | :--- | :--- |
| **v0.2 Security Baseline** | Rescale, BaseFold Binding, Scalar Verify | Modular `rescale` wrap-around; split hypercube/FRI roots; unsalted leaves; slow Pallas verifier paths | Sparse 1D Euclidean LogUp range checks; Möbius–FRI single `lde_root`; 124-bit leaf salting; scalar Poseidon2 path verify |
| **v0.3 Soundness Upgrade** | End-to-End $\mathbb{F}_{p^4}$ Challenges | v0.2 provers/verifiers sampled challenges over 31-bit $\mathbb{F}_p$ (`14.15` active bits on Transformer-Block) | Pure-Python scalar + vectorized/Pallas $\mathbb{F}_{p^4}$ arithmetic ([`field.py`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/field.py), [`sumcheck_kernels.py`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L409-L820)) lifted across all Sumcheck, LogUp, GKR, and BaseFold steps |
| **v0.3 PCS Compression** | 1-Pass Interleaved & Batched BaseFold | v0.2 opened 190 wires independently with unlinked Sumcheck/FRI passes (`293 KB` binary / `511 KB` est., `419 ms` verify) | **1-Pass Interleaved BaseFold** + column-packed Poseidon2 trees ([`open_multilinear_batch`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L1219-L1528), [`_prove_gkr_batched`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/gkr.py#L763-L1456)), cutting Transformer openings **`190 -> 3`** |
| **v0.3 ZK & Wire Upgrade** | $2Q$ Blinding + Binary Wire + Llama | $Q$ FRI queries leaked linear combinations on small tensors; no binary codec; missing multi-head causal slicing | Vanishing-polynomial $2Q$ blinding ([`compute_zk_mask_vars`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L44-L56)); compact codec ([`serialization.py`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/serialization.py)); zero-Sumcheck `slice_cols`/`concat_cols` & [`llama_block`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L158-L176) |

---

## 3. Finite-Field Tower & Pallas $\mathbb{F}_{p^4}$ Kernel Architecture

### 3.1 Dual JAX + Exact Scalar $\mathbb{F}_{p^4}$ Arithmetic

`zkjax` operates on signed 64-bit integer lanes (`jax_enable_x64=True`) over BabyBear ($p = 15 \cdot 2^{27} + 1 = 2013265921$) and Mersenne31 ($p = 2^{31} - 1$), constructing the irreducible quartic extension using quadratic non-residue $\xi = 11$:

$$\mathbb{F}_{p^2} = \mathbb{F}_p[u] / (u^2 - 11), \qquad \mathbb{F}_{p^4} = \mathbb{F}_{p^2}[v] / (v^2 - u) \cong \mathbb{F}_p[X] / (X^4 - 11), \qquad |\mathbb{F}_{p^4}| = p^4 \approx 2^{123.63}.$$

In v0.3, [`QuarticExtensionField`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/field.py) exposes both hardware-batched JAX array operations (`add`, `sub`, `mul`, `mul_base`, `inv`, `embed_base`) and bit-identical pure-Python `FP4` tuple (`tuple[int, int, int, int]`) helpers (`scalar_add`, `scalar_sub`, `scalar_neg`, `scalar_mul`, `scalar_mul_base`, `scalar_inv`, `scalar_interpolate_and_eval`). The pure-Python verifier avoids XLA dispatch overhead on scalar Sumcheck checks, single-point public-output MLE evaluations, and Merkle verification paths—keeping verification under `26–112 ms` even when the prover executes complex $\mathbb{F}_{p^4}$ witness folding.

### 3.2 Pallas $\mathbb{F}_{p^4}$ & Arbitrary-$U$ Batched Sumcheck Kernels

[`zkjax/pallas_kernels/sumcheck_kernels.py`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py) extends v0.2's cached kernel design invariants (no captured constants, dynamic challenge `Ref`s) to extension fields and batched claims:
- **`pallas_mle_fold_fp4`** ([L409](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L409)) & **`pallas_sumcheck_deg2_round_fp4`** ([L474](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L474)): Folds `(2*half, 4)` extension-field tables along `(1 - r_i)·even + r_i·odd` and evaluates degree-2 round sums over $t \in \{0, 1, 2\}$ inside Pallas blocks.
- **Arbitrary-Batch Folding (`pallas_batch_mle_fold_fp4`, `batch_sumcheck_deg2_round_fp4`)** ([L742](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L742), [L780](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L780)): Stacks $U$ witness-or-`eq` polynomial pairs (`(U * half, 4)`) into a single Pallas kernel invocation even when $U$ is not a power of 2 (via `_run_mle_fold_pairs_fp` / `_run_mle_fold_pairs_fp4`), avoiding repeated kernel launches during batched PCS and GKR phases.

---

## 4. Cryptographic Protocol Specification (v0.3)

### 4.1 1-Pass Interleaved Monomial-Basis BaseFold PCS

Recall Theorem 1 (Möbius–FRI Isomorphism): transforming hypercube evaluations $w \in \mathbb{F}_p^{2^k}$ via the Pallas Fast Möbius Transform $c = \mathcal{M}(w)$ and taking the shifted-coset LDE $f_0 = \text{NTT}_{\text{coset}}(c)$ of size $B \cdot 2^k$ produces a single Merkle root `lde_root`. Folding $f_0$ along $(r_{k-1}, \dots, r_0)$ maps $P(Z) = \sum c_j Z^j$ to the scalar evaluation $\widetilde{w}(r_0, \dots, r_{k-1})$.

In v0.2, `open_multilinear` ran an evaluation fold using $(r_{k-1}, \dots, r_0)$ and a separate random-challenge FRI proximity test on the same `lde_root`. In v0.3, [`open_multilinear`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L696-L829) and [`verify_multilinear_opening`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L943-L1046) upgrade this to the **true 1-pass Interleaved BaseFold protocol**:

1. **Combined Sumcheck + FRI Round Loop ($i = 0, \dots, k-1$):**
   - Prover computes the degree-2 univariate Sumcheck polynomial $s_i(t) = \sum_{x} f_{\text{w}}(t, x) \cdot f_{\text{eq}}(t, x)$ at $t \in \{0, 1, 2\}$ over the remaining Boolean hypercube, absorbs $(s_i(0), s_i(1), s_i(2))$ into the Fiat–Shamir transcript, and squeezes a **single challenge** $\alpha_i \in \mathbb{F}_{p^4}$.
   - That exact $\alpha_i$ simultaneously folds the hypercube tables $(f_{\text{w}}, f_{\text{eq}})$ for the next Sumcheck round **and** folds the Reed–Solomon LDE codeword via [`_barycentric_fold_codeword_fp4`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L185-L219), committing one Merkle root `fold_roots[i]` per round.
2. **Base-Case Constant Cross-Check & Query Audit:**
   - After $k$ rounds, the folded Sumcheck hypercube shrinks to scalar $w_{\text{final}} = \widetilde{w}(\alpha)$ and the folded FRI codeword collapses to constant function $C_{\text{final}}$ on the residual size-$B$ coset.
   - Verifier checks both $w_{\text{final}} \cdot \widetilde{\text{eq}}(r, \alpha) \equiv s_{k-1}(\alpha_{k-1})$ **and** the BaseFold consistency invariant $C_{\text{final}} \equiv w_{\text{final}}$ across $Q$ antipodal Merkle query paths ([`_verify_query_traces_interleaved`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L896-L942)).

Result: **Half as many Merkle trees and folding rounds** per opening while natively using $\mathbb{F}_{p^4}$ challenges throughout.

### 4.2 Column-Packed Batched Multi-Opening (`batched_pcs=True`)

Opening 190 tensors individually in a 54-gate Transformer dominates proof size and verifier hash count. Instead, [`commit_multilinear_packed`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L1093-L1193) groups committed tensors—across `(weights, inputs, witness_wires, range_remainders, deferred_logup_h)`—into at most a handful of equal-dimension $k$-variable polynomial buckets (padding smaller buckets up to `target_num_vars` with `0`s):

- Let $\{W_1, \dots, W_M\}$ share domain size $N = 2^k$. Prover flattens their shifted-coset LDEs column-wise into a single `(B*N, M)` matrix so **every coset pair $(z, -z)$ shares one packed Poseidon2 leaf hash and one set of Merkle sibling paths (`PackedMultilinearCommitment`)**.
- During GKR proving, verifier/prover accumulate all evaluation claims $\{(j_m, r^{(m)}, v_m)\}_{m=1}^C$ across all 4 GKR phases ([`_prove_gkr_batched`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/gkr.py#L763-L1456)):
  1. **Phase 1 (GKR Backward Propagation):** Algebraic Sumchecks for MatMul/Mul and zero-Sumcheck structural propagation (`transpose`, `reduce_sum`, `add`/`sub`/`scalar_mul`, broadcasts, `slice_cols`, `concat_cols`) accumulate wire evaluation claims without opening any PCS commitments.
  2. **Phase 2 (Deferred LogUp Verification):** Each non-linear activation or Euclidean range check commits only its $(1/(\gamma + x))$ & $(m/(\gamma + t))$ reciprocal vector $H_\ell$ and runs [`prove_deferred_logup_sumcheck`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/lookup.py#L742-L807) in $\mathbb{F}_{p^4}$ (`O(nnz)` table check via [`compute_sparse_act_multiplicities`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/lookup.py#L90-L103)), deferring PCS openings of $(X, Y, H_\ell)$ into Phase 1/3 buckets.
  3. **Phase 3 (Packed Batch Commitment):** All accumulated $H_\ell$ reciprocal vectors and remaining witness tensors are packed into column-packed buckets (if not already committed).
  4. **Phase 4 (Single Shared Sumcheck + Interleaved BaseFold):** [`open_multilinear_batch`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L1219-L1528) draws $\beta \in \mathbb{F}_{p^4}$ to combine all $C$ claims into a single hypercube Sumcheck:
     $$\sum_{m=1}^{C} \beta^{m-1} \cdot \left(\sum_{x \in \{0,1\}^k} \widetilde{\text{eq}}(r^{(m)}, x)\, W_{j_m}(x)\right) \implies \text{1 shared evaluation point } \alpha \in \mathbb{F}_{p^4}^k$$
     and opens the column-packed commitment once at $\alpha$ (`num_pcs_openings = 2..4` for an entire Transformer or Llama block!).

### 4.3 $2Q$-Query Vandermonde ZK Blinding + 124-bit Leaf Salting

To close the small-tensor LDE leakage gap noted in v0.2 (when $2Q$ FRI query samples could over-determine a tiny polynomial), v0.3 enables [`zk_blinding=True`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L44-L76) by default under `privacy="full_zk"` and private model weight commitments:
- `compute_zk_mask_vars(k_data, num_queries)` selects $k_{\text{total}} = k_{\text{data}} + k_{\text{mask}}$ such that the unused padded region satisfies $2^{k_{\text{total}}} - 2^{k_{\text{data}}} \ge 2Q + 1$.
- [`_apply_zk_blinding`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L57-L76) injects independent CSPRNG random BabyBear coefficients in the high variable slice (leaving $\widetilde{W}(0, \dots, 0, x) \equiv \widetilde{W}_{\text{data}}(x)$ when high coordinates are fixed to $0$) **before** Möbius/NTT LDE encoding, **and** appends 124-bit random `zk_seed` salts to every Poseidon2 Merkle leaf. Opening any $Q$ antipodal pairs reveals strictly underdetermined random linear combinations while preserving every valid `data_num_vars` evaluation (`test_zk_blinding_2q_vandermonde_hiding`).

### 4.4 Compact Versioned Binary Wire Serialization ([serialization.py](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/serialization.py))

All proof objects support canonical big-endian wire serialization via `.to_bytes()` / `.from_bytes()`:
- Fixed magic headers: `ZKJC\x00\x03` (`ZKCircuit`), `ZKJP\x00\x03` (`GKRCircuitProof`), `ZKJM\x00\x03` (`ModelCommitment`), `ZKJR\x00\x03` (`ZKReceipt`), with bounded length checks on untrusted inputs.
- **Sibling Digest Elision:** Instead of storing duplicate 4-word Poseidon2 `leaf_digest` tuples inside every [`MerkleOpening`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/merkle.py), the encoder writes only sibling hashes and leaf values; the decoder/verifier deterministically recomputes leaf digests via `poseidon2_hash_leaf_single`.
- Exact proof size metrics reported by [`estimate_proof_size_bytes`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/soundness.py#L37-L40) measure true byte lengths directly from `len(serialize_gkr_proof(proof))`.

### 4.5 Zero-Sumcheck `slice_cols` / `concat_cols` & `llama_block`

To support Llama-style decoder architectures cleanly in [`zkjax/tracer/nn.py`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py):
- **Column Slice (`slice_cols`)**: Partitioning an $[M, N_{\text{in}}]$ tensor along even/pow2-aligned column offset $c_{\text{off}}$ with width $W = 2^b$ sets the high column bits via exact binary prefix `_build_slice_concat_prefix_bits`, mapping a GKR claim at $(r_{\text{row}}, r_{\text{col}})$ directly in $O(1)$ verifier work to $(r_{\text{row}}, [\text{bits}(c_{\text{off}}), r_{\text{col}}])$ — **0 Sumcheck rounds, 0 PCS openings**.
- **Column Concatenation (`concat_cols`)**: Concatenating multi-head attention heads $[A_0 \| A_1 \| \cdots]$ along axis `-1` decomposes a claim via exact $\prod_j (1 - \text{bit}_j + r_j (2\text{bit}_j - 1))$ indicators over input chunks in $O(H)$ scalar operations — **0 Sumcheck rounds, 0 PCS openings**.
- **Modern Decoder Blocks**: [`causal_attention`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L106-L123) (exact field-native additive causal mask `-1e4 * triu`), [`multi_head_attention`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L124-L145), [`swiglu_ffn`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L146-L157), and [`llama_block`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/nn.py#L158-L176) (`RMSNorm -> Causal MHA -> Residual -> RMSNorm -> SwiGLU FFN -> Residual`). On a 2-head Llama Decoder Block, virtual propagation plus zero-Sumcheck slicing/concatenation cuts committed wires by **`47.9%`** (`96 -> 50`).

---

## 5. Formal Soundness & Security Analysis

Implemented in [`analyze_circuit_soundness`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/soundness.py#L42-L197), `SoundnessAnalysis` tracks both the theoretical $\mathbb{F}_p$/$\mathbb{F}_{p^4}$ bounds and the **active runtime soundness** matching `challenge_field` and `batched_pcs`:

$$\epsilon_{\text{alg}}(|\mathbb{E}|) \le \frac{1}{|\mathbb{E}|} \left( \sum_{g \in \mathcal{G}_{\text{mm}}} 2 v_k^{(g)} + \sum_{g \in \mathcal{G}_{\text{mul}}} 3 v^{(g)} + \sum_{\ell \in \mathcal{L}_{\text{def}}} \big(2 + 2|T_\ell| + 3 v_{\text{sc}}^{(\ell)}\big) + \sum_{b \in \mathcal{B}} \big(C_b + D_b + 3 v_b\big) \right)$$

- **v0.2 Default (`challenge_field="fp"`, `batched_pcs=False`):** `14.15 bits` active algebraic soundness on the 54-gate Transformer-Block (over 31-bit $\mathbb{F}_p$).
- **v0.3 Default (`challenge_field="fp4"`, `batched_pcs=True`):** **`106.61–109.56 bits`** active algebraic soundness across all evaluated architectures (MLP-2L: `109.56 bits`, Gated-Residual: `109.49 bits`, Self-Attention+RMSNorm: `107.76 bits`, Transformer-Block: **`107.04 bits`**, Llama-Decoder-Block: **`106.61 bits`**).

### Honest Scope & Production Deployment Parameters
- **PCS Query Security (`num_queries` & `blowup_factor`):** Benchmarks and CI tests use `num_queries = 4, blowup_factor = 4` (`8 bits` per opening under rate bound $\rho^Q$) for rapid iteration on CPU `interpret=True`. Production deployments targeting `>= 100-bit` end-to-end soundness require `blowup_factor = 8` with `num_queries = 43`–`68` (or Fiat–Shamir grinding) alongside the already-active `106.6–109.6 bit` $\mathbb{F}_{p^4}$ algebraic soundness and `2Q`-query Vandermonde ZK blinding.
- **Zero-Knowledge Query Bound:** `compute_zk_mask_vars` guarantees bounded-query information-theoretic hiding up to $2Q$ openings for `privacy="full_zk"` and private model weights, paired with `124-bit` CSPRNG Poseidon2 leaf salting.

---

## 6. Empirical Evaluation & Benchmarks

All benchmarks were executed on macOS (CPU `jax`, Python `3.12.9`, `pallas_call(..., interpret=True)`) via [benchmark_suite.py](file:///Users/zhuxiaohu/Projects/zkjax/examples/benchmark_suite.py). All **23 tests** across [test_pallas_kernels.py](file:///Users/zhuxiaohu/Projects/zkjax/tests/test_pallas_kernels.py), [test_proofs_and_transparent_ai.py](file:///Users/zhuxiaohu/Projects/zkjax/tests/test_proofs_and_transparent_ai.py), [test_security_and_transformer.py](file:///Users/zhuxiaohu/Projects/zkjax/tests/test_security_and_transformer.py), and [test_v03_upgrades.py](file:///Users/zhuxiaohu/Projects/zkjax/tests/test_v03_upgrades.py) passed (`23 passed in 101.46s`).

### 6.1 End-to-End Model Verification & v0.2 vs v0.3 Ablation (`Q7.12`, BabyBear)

| Architecture | Mode & Protocol | Params | Gates | Wires (`Tot -> Comm`, Saved) | PCS Openings (`Claims`) | Sumcheck Rounds | Proof Size (`Wire Receipt`) | Warm Prove | Warm Verify (`Speedup`) | Float vs ZK MAE (`Max Err`) | Active Soundness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-2L (`2x4->8->4`)** | `weights_only`, v0.3 (`FP4` Batched) | 76 | 8 | `13 -> 8` (`38.5%`) | **4** (`34`) | 54 | **16.83 KB** (`17.79 KB`) | 1,373.91 ms | **25.13 ms** (`54.7x`) | `0.00333` (`0.00589`) | **109.56 bits** |
| **Gated-Residual (`4x8`, SiLU)** | `full_zk`+`2Q`, v0.3 (`FP4` Batched) | 128 | 8 | `11 -> 7` (`36.4%`) | **2** (`38`) | 72 | **21.90 KB** (`22.88 KB`) | 2,544.33 ms | **27.57 ms** (`92.3x`) | `0.00295` (`0.01091`) | **109.49 bits** |
| **Self-Attention + RMSNorm (`3x4`)** | `weights_only`, v0.3 (`FP4` Batched) | 55 | 32 | `40 -> 22` (`45.0%`) | **4** (`133`) | 149 | **41.81 KB** (`44.20 KB`) | 5,717.75 ms | **50.12 ms** (`114.1x`) | `0.00305` (`0.00663`) | **107.76 bits** |
| **Transformer-Block (`4x4`)** *(Baseline)* | `full_zk`, **v0.2 Unbatched `FP`** | 153 | 54 | `70 -> 40` (`42.9%`) | 190 (`190`) | 939 | 293.15 KB (`297.04 KB`) | 3,149.68 ms | 419.09 ms (`7.5x`) | `0.00712` (`0.01947`) | 14.15 bits |
| **Transformer-Block (`4x4`)** *(Upgraded)* | `full_zk`+`2Q`, **v0.3 Batched `FP4`+ZK** | 153 | 54 | `70 -> 40` (`42.9%`) | **3** (`222`) | **245** | **76.85 KB** (`80.75 KB`) | 11,498.18 ms | **85.17 ms** (`135.0x`) | `0.00712` (`0.01947`) | **107.04 bits** |
| **Llama-Decoder-Block (`2H Causal+SwiGLU`)** | `full_zk`+`2Q`, **v0.3 Batched `FP4`+ZK** | 206 | 78 | `96 -> 50` (**`47.9%`**) | **3** (`294`) | 317 | **98.63 KB** (`104.18 KB`) | 15,313.83 ms | **111.23 ms** (`137.7x`) | `0.00258` (`0.00738`) | **106.61 bits** |

*(Also recorded standalone via [transparent_ai_demo.py](file:///Users/zhuxiaohu/Projects/zkjax/examples/transparent_ai_demo.py): 76-param MLP cold JIT first-run proves in `10,100.63 ms`, verifies in `31.46 ms`, `16.77 KB` proof; 78-gate Llama Decoder Block cold JIT proves in `25,767.81 ms`, verifies in `110.22 ms`, `98.50 KB` proof / `104.06 KB` standalone wire receipt bytes; both tampered outputs and tampered inputs deterministically rejected.)*

### 6.2 Key Empirical Findings

1. **Direct Transformer Ablation (v0.2 Unbatched `F_p` -> v0.3 Batched `F_{p^4}` + `2Q` ZK):**
   - **PCS Openings:** Reduced **`63.3x`** (`190 -> 3` across `222` claims).
   - **Proof Size:** Compressed **`3.81x`** against v0.2 binary unbatched (`293.15 KB -> 76.85 KB`, and **`6.65x`** vs v0.2's `511.22 KB`).
   - **Verification Latency:** Sped up **`4.92x`** (`419.09 ms -> 85.17 ms`, or **`12.35x`** vs v0.2's `1,052.1 ms`) **even while upgrading from 31-bit $\mathbb{F}_p$ to 123.6-bit $\mathbb{F}_{p^4}$ and $2Q$ ZK blinding**, achieving **`135.0x`** verify-vs-prove asymmetry.
   - **Active Algebraic Soundness:** Jumped **`+92.89 bits`** (`14.15 -> 107.04 bits`).
   - **Prover Tradeoff on CPU `interpret=True`:** Proving increases from `3.15 s` to `11.50 s` (`3.65x`) because quartic extension-field arithmetic (`4x` coordinates) and `2Q` blinding degree expansion execute inside single-core Python Pallas interpretation—precisely the workload that compiles directly onto GPU tensor/SIMD lanes under Triton and Mosaic.
2. **Llama-Decoder-Block Scaling (`2H Causal + SwiGLU`):** Scaling from a 54-gate Encoder to a 78-gate causal multi-head Llama Decoder Block adds only **`21.78 KB`** (`76.85 -> 98.63 KB`) and **`26.06 ms`** verification (`85.17 -> 111.23 ms`) because `slice_cols` and `concat_cols` contribute **0 PCS openings** and **0 Sumcheck rounds**, eliminating **`47.9%`** of circuit wire commitments (`96 -> 50`) with `0.00258` MAE against `float32`.

---

## 7. Remaining Roadmap

1. **Multi-Device Distributed Proving (`shard_map` + Triton GPU / Mosaic TPU):** Benchmark `zkjax` v0.3's $\mathbb{F}_{p^4}$ Pallas Sumcheck and NTT/Möbius kernels on NVIDIA H100 (Triton) and Cloud TPU (Mosaic) with `jax.experimental.shard_map` across attention heads to turn CPU `interpret=True` prover latency (`11.5–15.3 s`) into millisecond-scale accelerator runs and scale to 1B–7B parameter models.
2. **Production Query Profile & Fiat–Shamir Grinding:** Add an opt-in `security_level=128` preset configuring `blowup_factor=8`, `num_queries=43`–`68`, and optional 16-bit proof-of-work grinding on PCS queries to lift total $\epsilon_{\text{alg}} + \epsilon_{\text{PCS}}$ security end-to-end above 100 bits.
3. **Sub-Tensor General-Offset Stride Slicing (`reshape` / `transpose` fusion):** Extend `slice_cols` beyond power-of-2 column alignment to arbitrary strided GQA (Grouped-Query Attention) and RoPE rotary embedding tables without materialized intermediate buffers.

---

## References

1. S. Goldwasser, Y. T. Kalai, and G. N. Rothblum. *Delegating Computation: Interactive Proofs for Muggles.* JACM, 2015.
2. J. Thaler. *Time-Optimal Interactive Proofs for Circuit Evaluation.* CRYPTO, 2013.
3. U. Haböck. *Multivariate Lookups Based on Logarithmic Derivatives (LogUp).* IACR ePrint 2022/1530.
4. H. Zeilberger, B. Chen, and B. Fisch. *BaseFold: Efficient Field-Agnostic Polynomial Commitment Schemes from Foldable Codes.* CRYPTO, 2024.
5. E. Ben-Sasson, I. Bentov, Y. Horesh, and M. Riabzev. *Fast Reed-Solomon Interactive Oracle Proofs of Proximity (FRI).* ICALP, 2018.
6. L. Grassi, D. Khovratovich, and M. Schofnegger. *Poseidon2: A Faster Version of the Poseidon Hash Function.* AFRICACRYPT, 2023.
