# `zkjax` Adapter for `inferenceproofs.ai`

This directory packages **`zkjax`** (`tigerneil/zkjax`) behind Lucid Computing / OpenLabAIVerification's **`inference-proofs`** `adapter/1` protocol (`info → setup → commit → prove → verify`, plus optional `perturb` and `mutate_reply`).

## Submission Checklist (`systems/README.md §9`)

- [x] **1. Upstream tools each subcommand calls**: Thin Python wrapper calling `zkjax.inferenceproofs.adapter.run_adapter_subcommand`, which invokes `zkjax.commit_model`, `zkjax.prove`, and `zkjax.verify` at pinned commit `be0d39d88df99359f8f2cc1dc247941c8638b6be` with no source patches or undocumented flags.
- [x] **2. Verdict mapping table**:
  | Outcome | `verdict` | `raw_exit_code` |
  | :--- | :---: | :---: |
  | All autoregressive steps verified without weights and greedy tokens match | `accept` | `0` |
  | Commitment mismatch, manifest mismatch, corrupted wire bytes, failed GKR/PCS proof, prompt tamper, or reply token mismatch | `reject` | `1` |
  | Missing `model.comm`, missing/malformed `manifest.json`, missing or truncated `step_*.zkjax` (`< 16` bytes) | `invalid_call` | `2` |
- [x] **3. Artifact mapping**:
  - `commitment_id` → `ModelCommitment.model_root` (BLAKE2b-256 over circuit hash, quant config, and Poseidon2 weight roots).
  - `verifier_files` → `["/io/state/model.comm"]` (public commitment only, no weights).
  - `prover_files` → `["/io/state/prover_state.json"]` (deterministic blinding seed derived from `model_digest` + security profile metadata).
  - Proof directory → `manifest.json` + `step_0.zkjax .. step_{K-1}.zkjax` (`ZKJR v4` binary receipts).
- [x] **4. `proofs` values in `system.yaml`**: `granularity: "request"`, `tokens_covered: "prompt_plus_output"`, `verify_reads: "all"` — every autoregressive step's full forward pass and greedy `argmax` is proved and replayed during `verify`.
- [x] **5. Toolchain versions**: Python 3.12, `jax>=0.4.30`, `numpy>=1.26.0`, CPU Pallas `interpret=True` reference backend.
- [x] **6. CPU binding**: Pure JAX/NumPy CPU execution; respects standard cgroup CPU quotas and never requires GPU during `verify`.
- [x] **7. Known deviations**: Demonstrates small token-ID `mlp_lm` and `llama3_lm` (RoPE + causal GQA + SwiGLU) models on CPU rather than full GPT-2 124M on H200. Security level defaults to `fast` for local CI and can be raised to `standard_80` / `production_100` / `production_128` via `IPROOFS_ZKJAX_SECURITY`.
- [x] **8. Plan**: Validate locally with `zkjax iproofs check --arch llama3_lm` or `zkjax iproofs check --arch mlp_lm --security standard_80`.

## Local Execution

```bash
# Run the 6-Check (CH-6) tamper & fidelity suite with quantity/1 output
zkjax iproofs check --arch mlp_lm
zkjax iproofs check --arch llama3_lm --json

# Invoke the adapter/1 entrypoint directly
IPROOFS_IO=/tmp/io IPROOFS_MODELS=/tmp/models \
  ./inferenceproofs/systems/zkjax/entrypoint info /io/job.json /io/out.json
```
