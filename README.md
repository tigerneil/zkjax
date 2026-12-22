# `zkjax` v0.4: JAX Pallas Zero-Knowledge Proof Framework for Transparent AI

`zkjax` is a pure-JAX Zero-Knowledge Machine Learning (zkML / Transparent AI) framework built natively on **`jax.experimental.pallas`** and **`jax.make_jaxpr`**. It compiles standard JAX models—from MLPs to Transformer and causal Llama-3 RoPE/GQA decoder blocks—into layered cryptographic circuits and proves their exact execution with $\mathbb{F}_{p^4}$ challenges, batched BaseFold commitments, configurable PoW-hardened security profiles, and private-boundary streaming chaining.

## What's New in `v0.4.0`

1. **Production Security Profiles & Fiat–Shamir PoW Grinding ([soundness.py](zkjax/soundness.py), [fiat_shamir.py](zkjax/fiat_shamir.py))**: Named `SECURITY_PROFILES` (`"fast"`, `"standard_80"`, `"production_100"`, `"production_128"`), configurable Reed–Solomon `blowup_factor` (`2..16`), and Blake2b proof-of-work query grinding (`grind_pow` / `verify_pow`). Verifiers enforce `min_soundness_bits` and `expected_security_level` policies directly on `ZKReceipt`s.
2. **Modern Llama-3 Primitives ([nn.py](zkjax/tracer/nn.py))**: [`apply_rope`](zkjax/tracer/nn.py#L179), [`grouped_query_attention`](zkjax/tracer/nn.py#L202), and [`llama3_block`](zkjax/tracer/nn.py#L261) (Pre-RMSNorm + RoPE + causal Grouped-Query Attention + SwiGLU FFN) compiling cleanly via zero-Sumcheck `slice_cols`/`concat_cols` and quantized public `cos`/`sin` tables.
3. **Zero-Knowledge Private-Boundary Streaming Chaining ([pipeline.py](zkjax/pipeline.py))**: `VerifiablePipeline` chains multi-stage JAX models layer-by-layer with $O(1)$-stage witness retention (`private_outputs=True`), linking adjacent stages via $2Q$-blinded `MultilinearCommitment` equality (`boundary_mode="private"`) with zero plaintext hidden-activation leakage.
4. **Confidential AI Safety Audits & Agent Guardrails ([audit.py](zkjax/audit.py))**: `run_confidential_eval` / `verify_audit_bundle` (`AuditBundle`) let model providers prove compliance over red-team prompts without revealing proprietary weights or test inputs, while `GuardrailGate` attests autonomous agent tool-call safety checks.
5. **Standalone `zkjax` CLI & Wire v4 Codecs ([cli.py](zkjax/cli.py), [serialization.py](zkjax/serialization.py))**: Installable CLI (`zkjax inspect`, `zkjax verify`, `zkjax demo`, `zkjax bench`) plus canonical codecs for `ZKReceipt` (`ZKJR v4`, backward-compatible reading `v3`), `ChainedZKReceipt` (`ZKJCH`), `PipelineCommitment` (`ZKJPC`), and `AuditBundle` (`ZKJAB`).

## Key Architecture

- **Pallas Cryptographic Kernels (`zkjax.pallas_kernels`)**: Tiled modular `matmul`, radix-2 `ntt`/`intt`/`coset_lde`, Fast Möbius Transform (`pallas_mobius_transform`), Poseidon2 sponge & Merkle tree hashing (`pallas_hash_leaves` + scalar verification paths), and $\mathbb{F}_p$/$\mathbb{F}_{p^4}$ Sumcheck kernels (`CPU interpret`, GPU Triton, TPU Mosaic).
- **4-Phase Batched GKR + Deferred Sparse LogUp (`zkjax.proofs`)**: Range-checked Euclidean fixed-point `rescale` (`X_raw ≡ S·Y + R (mod p)` with sparse 1D LogUp bounds on $R$ and $Y$), non-zero `act(0)` validity-mask compensation, individual private output commitments (`private_outputs=True`), and `36.4%–47.9%` wire commitment elimination via GKR claim propagation.
- **Transparent AI API (`zkjax.transparent_ai`)**: `@zkjax.verifiable` decorator, `VerifiablePipeline`, and `run_confidential_eval` supporting `"weights_only"` and `"full_zk"` modes, `security_level` profiles, and `.to_bytes()`/`.from_bytes()` wire serialization.

## Quickstart

```python
import jax
import jax.numpy as jnp
import zkjax

@zkjax.verifiable(frac_bits=6, table_bits=12, privacy="full_zk", security_level="standard_80")
def private_llama3(params, tokens):
    return zkjax.llama3_block(params, tokens, num_q_heads=2, num_kv_heads=1)

# 1. Commit private weights under 80+-bit rate-bound BaseFold + 16-bit PoW profile
prover_state = private_llama3.commit(params, tokens)

# 2. Prove quantized inference on Pallas (weights & inputs blinded via 2Q Vandermonde masking)
prediction, receipt = private_llama3.prove(params, tokens, prover_state=prover_state)

# 3. Verify wire receipt while enforcing >= 80-bit PCS + PoW soundness
report = private_llama3.verify(
    zkjax.ZKReceipt.from_bytes(receipt.to_bytes()),
    model_commitment=zkjax.ModelCommitment.from_bytes(prover_state.public_commitment.to_bytes()),
    min_soundness_bits=80.0,
)
assert report.valid
print(report.summary())
```

## Measured Benchmarks (CPU Pallas `interpret=True`, BabyBear)

| Model | Mode / Protocol | Gates (`Saved Wires`) | PCS Openings (`Claims`) | Proof (`Wire Bytes`) | Warm Verify | Float vs ZK MAE | Active Alg Soundness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-2L (`2x4->8->4`)** | `weights_only`, v0.3 `FP4` Batched | 8 (`38.5%`) | **4** (`34`) | **16.87 KB** (`17.83 KB`) | **38.07 ms** | `0.00333` | **109.56 bits** |
| **Gated-Residual (`4x8`, SiLU)** | `full_zk`+`2Q`, v0.3 `FP4` Batched | 8 (`36.4%`) | **2** (`38`) | **21.92 KB** (`22.91 KB`) | **63.08 ms** | `0.00295` | **109.49 bits** |
| **Self-Attention + RMSNorm (`3x4`)** | `weights_only`, v0.3 `FP4` Batched | 32 (`45.0%`) | **4** (`133`) | **41.85 KB** (`44.24 KB`) | **76.46 ms** | `0.00305` | **107.76 bits** |
| **Transformer-Block (`4x4`)** *(v0.2 Baseline)* | `full_zk`, Unbatched `FP` | 54 (`42.9%`) | 190 (`190`) | 294.82 KB (`298.72 KB`) | 521.56 ms | `0.00712` | 14.15 bits |
| **Transformer-Block (`4x4`)** *(v0.3 Upgrade)* | `full_zk`+`2Q`, Batched `FP4`+ZK | 54 (`42.9%`) | **3** (`222`) | **76.88 KB** (`80.78 KB`) | **105.98 ms** | `0.00712` | **107.04 bits** |
| **Llama-Decoder-Block (`2H Causal+SwiGLU`)** | `full_zk`+`2Q`, Batched `FP4`+ZK | 78 (**`47.9%`**) | **3** (`294`) | **98.66 KB** (`104.22 KB`) | **132.57 ms** | `0.00258` | **106.61 bits** |
| **Llama3-Block (`2Q:1KV GQA+RoPE+SwiGLU`)** | `full_zk`+`2Q`, v0.4 `FP4`+ZK | 113 (`44.1%`) | **4** (`428`) | **123.16 KB** (`130.89 KB`) | **160.45 ms** | `0.00775` | **106.16 bits** |
| **Chained-2L-Pipeline** | `full_zk` (`private` boundaries) | 5 (`2 stages`) | 1 link checked | **17.79 KB** wire | **26.11 ms** | — | **8.0b rate** (`fast`) |

*(See full mathematical proofs in [docs/tech_report.md](docs/tech_report.md). Benchmarks above use `fast` (`blowup=4, num_queries=4, pow=0`) for speed; select `security_level="standard_80"` (`blowup=8, num_queries=24, pow=16` → `88.0b` rate / `52.0b` Johnson) or `"production_100"` / `"production_128"` for deployment.)*

## Running Tests & CLI Demos

```bash
# Run all 30 kernel, GKR/BaseFold, security, Llama-3, pipeline, audit, and CLI tests
.venv/bin/pytest tests/ -v

# Run CLI self-contained demos (optionally saving artifacts with --out)
.venv/bin/zkjax demo --mode llama3
.venv/bin/zkjax demo --mode pipeline
.venv/bin/zkjax demo --mode audit --out audit.zkjax

# Inspect & independently verify saved binary artifacts
.venv/bin/zkjax inspect audit.zkjax
.venv/bin/zkjax verify audit.zkjax

# Run interactive benchmark tables
.venv/bin/zkjax bench
.venv/bin/python examples/benchmark_suite.py
```

## `inferenceproofs.ai` Integration (`feat/inferenceproofs-adapter`)

This branch implements Lucid Computing / OpenLabAIVerification's **`inference-proofs`** `adapter/1` protocol (`info → setup → commit → prove → verify`, plus optional `perturb` and `mutate_reply`), local 6-Check (`CH-6`) tamper/fidelity harness with `quantity/1` metrics, and a submission-ready bundle under [inferenceproofs/systems/zkjax/](inferenceproofs/systems/zkjax/README.md):

- **Core package**: [adapter.py](zkjax/inferenceproofs/adapter.py), [model.py](zkjax/inferenceproofs/model.py), [harness.py](zkjax/inferenceproofs/harness.py)
- **Submission bundle**: `entrypoint`, `mutate_reply.py`, `system.yaml`, `claim.yaml`, `properties.yaml`, `Dockerfile`, `README.md`
- **Artifacts**: Visual show card ([docs/zkjax_inferenceproofs_showcard.png](docs/zkjax_inferenceproofs_showcard.png)) and engineering update report ([docs/zkjax_update_report.pdf](docs/zkjax_update_report.pdf))

```bash
# Run the 6-Check (CH-6) verification & fidelity benchmark (MLP or Llama-3 RoPE+GQA LM)
.venv/bin/zkjax iproofs check --arch mlp_lm
.venv/bin/zkjax iproofs check --arch llama3_lm --json

# Run an individual adapter/1 subcommand
.venv/bin/zkjax iproofs adapter info /io/job.json /io/out.json
```
