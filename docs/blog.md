# Building `zkjax`: Hardware-Accelerated Zero-Knowledge Proofs for Transparent AI with JAX and Pallas

Modern AI models are increasingly deployed in high-stakes domains—financial scoring, clinical decision support, autonomous agents, and decentralized inference marketplaces—where users and auditors face a fundamental dilemma: **How can we verify that an AI model's prediction was genuinely computed by a specific committed model on a given input, without forcing the model owner to reveal proprietary weights or the user to expose sensitive inputs?**

Today we are introducing **`zkjax`**, an open-source **Zero-Knowledge Machine Learning (zkML) and Transparent AI framework** built natively on **JAX** and **Pallas (`jax.experimental.pallas`)**. With a single `@zkjax.verifiable` decorator, standard JAX neural networks (`jnp.matmul`, `jax.nn.relu`, `zkjax.nn.gelu`, residual skip connections, and gated attention blocks) are automatically traced via `jax.make_jaxpr`, lowered into layered arithmetic-and-lookup circuits, and proven using custom hardware-accelerated Pallas kernels.

---

## 1. Why JAX + Pallas for Zero-Knowledge Machine Learning?

Zero-Knowledge proof generation for neural networks is dominated by four compute- and memory-bandwidth-intensive algebraic primitives over finite fields $\mathbb{F}_p$:

1. **Tiled Modular Matrix Multiplication** ($C = A \cdot B \bmod p$)
2. **Number Theoretic Transforms (NTT / INTT)** for Reed-Solomon Low-Degree Extensions (LDE)
3. **Multilinear Extension (MLE) Folding & Sumcheck Round Evaluations** over boolean hypercubes $\{0,1\}^v$
4. **Algebraic Sponge Hashing (Poseidon2)** for Merkle tree commitments

Traditional zkML frameworks require exporting PyTorch/JAX models to ONNX and invoking an external Rust/C++ prover, breaking the Python/JAX workflow and introducing serialization overhead. By implementing the finite-field and cryptographic primitives directly as **Pallas kernels (`jax.experimental.pallas.pallas_call`)** with explicit `BlockSpec` memory tiling and `@lru_cache` XLA JIT compilation:

- **Unified Compiler Stack**: The model definition, `jaxpr` circuit compiler, witness generation, and cryptographic prover all live inside JAX.
- **Explicit Tile-Level Memory Control**: Pallas `BlockSpec` pipelines blocks into SRAM/registers, avoiding HBM round-trips during Sumcheck rounds, NTT butterfly stages, and Poseidon2 Merkle compression.
- **Write-Once Portability**: `zkjax` automatically detects the active JAX backend—running in portable `interpret=True` mode on CPU/macOS and targeting Triton on CUDA GPUs or Mosaic on Cloud TPUs.

```mermaid
flowchart LR
    subgraph JAX["Standard JAX Model"]
        A["fn(params, x)"] --> B["jax.make_jaxpr Tracer"]
    end
    subgraph Compiler["zkjax Circuit Compiler"]
        B --> C["QuantConfig (Scale S = 2^b)"]
        C --> D["Layered ZKCircuit DAG"]
    end
    subgraph Pallas["Pallas Cryptographic Kernels"]
        D --> E["pallas_matmul_mod & Rescale"]
        D --> F["pallas_sumcheck_deg2/deg3"]
        D --> G["pallas_ntt & Coset LDE"]
        D --> H["pallas_poseidon2_permute"]
    end
    subgraph Proof["Transparent AI Receipt"]
        E & F & G & H --> I["ZKReceipt (GKR + LogUp + FRI)"]
        I --> J["Public Verifier (< 2.5s)"]
    end
```

---

## 2. Mathematical Foundations of `zkjax`

### 2.1 The BabyBear Two-Adic Prime Field ($\mathbb{F}_p$)

`zkjax` defaults to the **BabyBear** prime field ([`BABYBEAR`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/field.py#L165-L173)) alongside support for **Mersenne-31** ([`MERSENNE31`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/field.py#L176-L182)) and quadratic extension fields ([`QuadraticExtensionField`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/field.py#L188-L225)):

$$p = 15 \cdot 2^{27} + 1 = 2013265921 < 2^{31}$$

BabyBear has two properties that make it uniquely suited for Pallas kernels in 64-bit JAX (`jax_enable_x64=True`):
- **Overflow-Free 64-Bit Products**: Any product of two field elements satisfies $a \cdot b < 2^{62} < 2^{63} - 1$, fitting cleanly inside signed `jnp.int64` registers without multi-limb carry logic.
- **High Two-Adicity ($2^{27}$)**: Because $2^{27} \mid (p - 1)$ with primitive root $g = 31$, $\mathbb{F}_p^\times$ contains primitive $2^k$-th roots of unity $\omega_{2^k} = 31^{15 \cdot 2^{27-k}} \bmod p$ for every radix-2 NTT domain up to $N = 2^{27}$.

### 2.2 Fixed-Point Quantization & Exact Algebraic Rescaling

Floating-point weights and activations are mapped into $\mathbb{F}_p$ using signed fixed-point quantization with scale factor $S = 2^s$ (default $s = 6$, $S = 64$):

$$q(x) = \text{clip}\left(\lfloor x \cdot S \rceil, -2^{B-1}, 2^{B-1}-1\right) \bmod p$$

When two scale-$S$ tensors are multiplied (e.g., in matrix multiplication $Y_{\text{raw}} = X \cdot W$), the product has scale $S^2$. To prevent scale blowup across deep neural networks, [` compile_jax_to_zk_circuit`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/tracer/compiler.py#L72-L268) automatically inserts a verified **`rescale` gate** after every `matmul` and `mul` operation. The prover supplies the rescaled tensor $Y_{\text{rescaled}}$ and bounded remainder $R \in [-S/2, S/2]$, and the GKR verifier checks the exact multilinear identity at random challenge $r \in \mathbb{F}_p^v$:

$$\widetilde{Y_{\text{raw}}}(r) \equiv S \cdot \widetilde{Y_{\text{rescaled}}}(r) + \widetilde{R}(r) \pmod p$$

### 2.3 Thaler's GKR Matrix Multiplication Reduction

Naively proving an $M \times K$ by $K \times N$ matrix multiplication $C = A \cdot B$ requires $O(MKN)$ constraints. In [`prove_matmul_sumcheck`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/sumcheck.py#L238-L276), `zkjax` treats the zero-padded matrices as multilinear extensions $\widetilde{A}(i, k)$, $\widetilde{B}(k, j)$, and $\widetilde{C}(i, j)$ over boolean hypercubes of dimension $v_m = \log_2 M$, $v_k = \log_2 K$, and $v_n = \log_2 N$.

Given a random evaluation claim $\widetilde{C}(r_i, r_j)$ from the downstream layer, the prover and verifier execute a degree-2 Sumcheck protocol over the $v_k$ inner dimension variables:

$$\widetilde{C}(r_i, r_j) = \sum_{k \in \{0,1\}^{v_k}} \widetilde{A}(r_i, k) \cdot \widetilde{B}(k, r_j) \pmod p$$

1. The prover folds $\widetilde{A}$ along $r_i$ in $O(MK)$ time using [`pallas_mle_fold`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L49-L75) to obtain the 1D table $f_A(k) = \widetilde{A}(r_i, k)$.
2. The prover folds $\widetilde{B}$ along $r_j$ in $O(KN)$ time using [`build_eq_table`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L254-L269) and [`pallas_matmul_mod`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/field_kernels.py#L216-L258) to obtain $f_B(k) = \widetilde{B}(k, r_j)$.
3. Each Sumcheck round is computed in a single fused pass via [`pallas_sumcheck_deg2_round`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L118-L148), evaluating $S(t)$ at $t \in \{0, 1, 2\}$ without intermediate memory allocations.

### 2.4 Non-Linear Activations via LogUp Lookup Arguments

Non-linear activations (`relu`, `gelu`, `silu`, `sigmoid`, `tanh`) cannot be expressed as low-degree polynomials over $\mathbb{F}_p$. Instead, [`prove_activation_lookup`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/proofs/lookup.py#L47-L148) implements **LogUp (Logarithmic Derivative Lookup Arguments)**:

Given a public quantized activation table $T = \{(t_{x,j}, t_{y,j})\}_{j=0}^{M-1}$ and witness activation pairs $\{(x_i, y_i)\}_{i=0}^{N-1}$, the transcript squeezes random challenges $\beta, \gamma \in \mathbb{F}_p$ to form compressed elements $w_i = x_i + \beta y_i$ and $\tau_j = t_{x,j} + \beta t_{y,j}$. The prover commits to the reciprocal witness $h_i = (\gamma - w_i)^{-1} \bmod p$ and multiplicities $m_j$, proving:

$$\sum_{i \in \{0,1\}^k} h(i) = \sum_{j=0}^{M-1} \frac{m_j}{\gamma - (t_{x,j} + \beta t_{y,j})} \pmod p$$

To prevent a dishonest prover from forging $h(i)$ or its sum, `zkjax` enforces two cryptographic constraints:
1. **Reciprocal Well-Formedness via Degree-3 Sumcheck**: Using [`pallas_sumcheck_deg3_round`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L202-L234), the prover proves for a random point $\rho \in \mathbb{F}_p^k$:
   $$\sum_{i \in \{0,1\}^k} \widetilde{\text{eq}}(\rho, i) \cdot h(i) \cdot \left(\gamma - x(i) - \beta y(i)\right) = 1 \pmod p$$
2. **Hypercube Mean Identity**: Because folding any multilinear polynomial $\widetilde{h}$ at the midpoint $(2^{-1}, \dots, 2^{-1}) \in \mathbb{F}_p^k$ computes the exact arithmetic average over $\{0,1\}^k$, the verifier opens $\widetilde{h}(2^{-1}, \dots, 2^{-1})$ via BaseFold/FRI and verifies:
   $$2^k \cdot \widetilde{h}(2^{-1}, \dots, 2^{-1}) \equiv \sum_{i \in \{0,1\}^k} h(i) \pmod p$$

### 2.5 BaseFold + FRI Multilinear Polynomial Commitments

Every model weight tensor, input wire, and intermediate layer wire is committed as a multilinear polynomial using [`commit_multilinear`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L296-L327) in [fri.py](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py):
- The witness table is extended onto a $4\times$ shifted multiplicative coset $g \cdot H_{4N}$ via [`pallas_coset_lde`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/ntt_kernels.py#L155-L183).
- Antipodal pairs $(f(x_i), f(-x_i))$ at indices $(i, i + N/2)$ are hashed into a [`MerkleTree`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/merkle.py#L28-L82) using the Pallas Poseidon2 kernel [`pallas_poseidon2_compress`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/hash_kernels.py#L123-L135).
- During opening ([`open_multilinear`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pcs/fri.py#L330-L398)), the prover folds the multilinear table along the target evaluation point $r = (r_0, \dots, r_{k-1})$ while simultaneously producing a FRI low-degree proximity proof.

---

## 3. Inside the Pallas Kernel Design

A critical performance lesson emerged when building `zkjax` on JAX + Pallas: **avoiding XLA re-compilation across dynamic folding stages**.

In an $N$-point radix-2 Cooley-Tukey NTT, stage $s \in [0, \log_2 N - 1]$ groups elements into shape `(N // (2 * 2^s), 2, 2^s)`. If a Pallas kernel is defined over 2D tiles `(num_groups, m)`, its tensor shape changes at every stage $s$, forcing XLA to compile $\log_2 N$ distinct kernels per NTT.

In [`_run_butterfly_stage_pallas`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/ntt_kernels.py#L72-L94), we observe that the number of butterfly pairs `(N // (2 * m)) * m = N // 2` is **invariant across all $\log_2 N$ stages**. By reshaping `u`, `v`, and the broadcast twiddle factors into 1D vectors of length `N // 2` and caching `jax.jit(pl.pallas_call(...))` via `@lru_cache`, all $\log_2 N$ butterfly stages execute using a **single compiled Pallas kernel**. Similarly, passing the MLE folding challenge `r` as a 1-element `BlockSpec` reference `r_ref` in [`_mle_fold_kernel`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/pallas_kernels/sumcheck_kernels.py#L18-L27) rather than a static closure variable reduced full test-suite execution time by **nearly $40\times$** (from 879s down to 22.6s).

---

## 4. Developer Experience: Transparent AI in 10 Lines of JAX

With [`@zkjax.verifiable`](file:///Users/zhuxiaohu/Projects/zkjax/zkjax/transparent_ai.py#L305-L323), turning a JAX model into a cryptographically verifiable model requires zero circuit DSL boilerplate:

```python
import jax
import jax.numpy as jnp
import zkjax

@zkjax.verifiable(frac_bits=6, table_bits=11, privacy="weights_only")
def verifiable_ai_scorer(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    h = jnp.matmul(x, params["w1"]) + params["b1"]
    h = jax.nn.relu(h)
    h = jnp.matmul(h, params["w2"]) + params["b2"]
    return zkjax.nn.gelu(h)

# 1. Commit to private model weights (publish `pub_comm` openly; keep `params` secret)
prover_state = verifiable_ai_scorer.commit(params, x)
pub_comm = prover_state.public_commitment

# 2. Execute inference via Pallas kernels & generate a non-interactive ZKReceipt
zk_pred, receipt = verifiable_ai_scorer.prove(params, x, prover_state=prover_state)

# 3. Any third party can verify the prediction using ONLY the public commitment & input
report = verifiable_ai_scorer.verify(receipt, model_commitment=pub_comm, public_inputs=x)
assert report.valid
```

### Privacy Modes

| Mode | Model Weights (`params`) | User Input (`x`) | Model Output (`y`) | Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`"weights_only"`** | **Private** (Poseidon2/FRI committed) | Public | Public | Proprietary model API proving it ran the exact audited weights on a user's prompt/query |
| **`"full_zk"`** | **Private** (Poseidon2/FRI committed) | **Private** (Poseidon2/FRI committed) | Public | Confidential clinical/financial inference where neither weights nor patient/client data can be revealed |

### End-to-End Benchmark & Tamper Resistance

Running [`examples/transparent_ai_demo.py`](file:///Users/zhuxiaohu/Projects/zkjax/examples/transparent_ai_demo.py) on a 2-layer MLP (`ReLU` + `GELU`, 8 compiled GKR/LogUp/Rescale gates) over `BabyBear`:

- **Model Root Commitment**: `dbb53f0c36468ddeac0f8ddfb3fe2dd88c9767de75ba90184317414bc4f0b587`
- **Quantization Accuracy**: Max absolute deviation vs. IEEE-754 `float32` is **`0.0082`** ($s = 6$ fractional bits).
- **Prover Time (CPU Pallas Interpret)**: **`4.80 s`** (including all witness commitments, Sumcheck rounds, LogUp lookups, and FRI proofs).
- **Verifier Time**: **`2.23 s`** across all 8 gates and multilinear FRI openings.
- **Cryptographic Soundness**: Modifying any output value, input tensor, or weight commitment deterministically fails verification.
