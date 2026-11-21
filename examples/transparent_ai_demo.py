"""End-to-end demonstration of `zkjax` v0.3: Hardware-Native ZK Proofs for Transparent AI.

Demonstrates:
1. True F_{p^4} (~124-bit) challenge execution across Pallas Sumcheck, LogUp, and Interleaved BaseFold.
2. Column-packed Batched BaseFold PCS + 2Q-query Vandermonde ZK blinding + leaf salting.
3. Verifiable MLP (`weights_only`) and Verifiable Llama Decoder Block (`full_zk`, 2-Head Causal MHA + SwiGLU).
4. Compact binary wire serialization (`to_bytes`/`from_bytes`) and cryptographic tamper rejection.
"""

from __future__ import annotations

from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np

import zkjax


def main() -> None:
    print("=" * 84)
    print(" zkjax v0.3: JAX Pallas Zero-Knowledge Proof Framework for Transparent AI")
    print("=" * 84)
    print(f"Field: {zkjax.DEFAULT_FIELD.name} (p = {zkjax.DEFAULT_FIELD.modulus}) | Tower: F_{{p^4}} (~123.6-bit)")
    print(f"JAX Backend: {jax.default_backend()} | Pallas interpret mode: {zkjax.pallas_kernels.use_pallas_interpret()}")
    print()

    # -------------------------------------------------------------------------
    # Part 1: Verifiable MLP Inference (Private Weights, Public Input)
    # -------------------------------------------------------------------------
    @zkjax.verifiable(frac_bits=7, table_bits=12, privacy="weights_only")
    def verifiable_ai_scorer(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        h = jnp.matmul(x, params["w1"]) + params["b1"]
        h = jax.nn.relu(h)
        h = jnp.matmul(h, params["w2"]) + params["b2"]
        return zkjax.nn.gelu(h)

    rng = np.random.default_rng(42)
    params = {
        "w1": jnp.asarray(rng.normal(0, 0.35, size=(4, 8)), dtype=jnp.float32),
        "b1": jnp.asarray(rng.normal(0, 0.10, size=(8,)), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0, 0.35, size=(8, 4)), dtype=jnp.float32),
        "b2": jnp.asarray(rng.normal(0, 0.10, size=(4,)), dtype=jnp.float32),
    }
    x = jnp.asarray(rng.normal(0, 0.5, size=(2, 4)), dtype=jnp.float32)

    print("[1] Committing Private MLP Weights (Pallas BaseFold + Poseidon2)...")
    prover_state = verifiable_ai_scorer.commit(params, x)
    pub_comm = prover_state.public_commitment
    print(f"    Model Root Hash : {pub_comm.model_root}")
    print(f"    Parameters      : {pub_comm.num_parameters} | Gates: {len(pub_comm.circuit.gates)}")
    print()

    print("[2] Proving & Verifying MLP in F_{p^4} Batched Interleaved BaseFold...")
    zk_pred, receipt = verifiable_ai_scorer.prove(params, x, prover_state=prover_state)
    float_pred = verifiable_ai_scorer(params, x)
    max_err = float(np.max(np.abs(np.asarray(zk_pred) - np.asarray(float_pred))))
    report = verifiable_ai_scorer.verify(receipt, model_commitment=pub_comm, public_inputs=x)
    print(f"    Verification    : {'PASSED' if report.valid else 'FAILED'} ({report.challenge_field}, batched={report.batched_pcs})")
    print(f"    Prover / Verify : {receipt.prove_time_ms:.2f} ms / {report.verify_time_ms:.2f} ms")
    print(f"    Proof Size      : {report.proof_size_bytes / 1024.0:.2f} KB ({report.num_pcs_openings} batched PCS over {report.num_eval_claims} claims)")
    print(f"    Active Soundness: {report.active_soundness_bits:.2f} bits (F_{{p^4}}) | max diff: {max_err:.4f}")
    print()

    # -------------------------------------------------------------------------
    # Part 2: Full-ZK Llama Decoder Block (2-Head Causal Attention + SwiGLU FFN)
    # -------------------------------------------------------------------------
    print("[3] Proving Full-ZK Llama Decoder Block (Salted + 2Q-Blinded + F_{p^4})...")

    @zkjax.verifiable(frac_bits=7, table_bits=12, privacy="full_zk")
    def private_llama(p: dict[str, jax.Array], tokens: jax.Array) -> jax.Array:
        return zkjax.nn.llama_block(p, tokens, num_heads=2, causal=True)

    llama_params = {
        "rms1": jnp.ones((4,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "wo": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "rms2": jnp.ones((4,), dtype=jnp.float32),
        "w_gate": jnp.asarray(rng.normal(0, 0.25, size=(4, 8)), dtype=jnp.float32),
        "w_up": jnp.asarray(rng.normal(0, 0.25, size=(4, 8)), dtype=jnp.float32),
        "w_down": jnp.asarray(rng.normal(0, 0.25, size=(8, 4)), dtype=jnp.float32),
    }
    tokens = jnp.asarray(rng.normal(0, 0.45, size=(4, 4)), dtype=jnp.float32)

    ll_zk, ll_receipt = private_llama.prove(llama_params, tokens)
    ll_float = private_llama(llama_params, tokens)
    ll_bytes = ll_receipt.to_bytes()
    ll_restored = zkjax.ZKReceipt.from_bytes(ll_bytes)
    ll_report = zkjax.verify(ll_restored)
    ll_mae = float(np.mean(np.abs(np.asarray(ll_zk) - np.asarray(ll_float))))
    print(f"    Wire Roundtrip  : {'PASSED' if ll_report.valid else 'FAILED'} ({ll_report.num_gates_verified} gates)")
    print(f"    Proof / Receipt : {ll_report.proof_size_bytes / 1024.0:.2f} KB proof | {len(ll_bytes) / 1024.0:.2f} KB standalone wire bytes")
    print(f"    Openings / Bits : {ll_report.num_pcs_openings} batched PCS ({ll_report.num_eval_claims} eval claims) | {ll_report.active_soundness_bits:.2f} bits")
    print(f"    Prover / Verify : {ll_receipt.prove_time_ms:.2f} ms / {ll_report.verify_time_ms:.2f} ms | MAE: {ll_mae:.4f}")
    print()

    # -------------------------------------------------------------------------
    # Part 3: Cryptographic Tamper Detection
    # -------------------------------------------------------------------------
    print("[4] Running Cryptographic Tamper Detection Checks...")
    tampered_receipt = replace(
        receipt,
        dequantized_outputs=[arr + 0.5 for arr in receipt.dequantized_outputs],
    )
    tampered_report = verifiable_ai_scorer.verify(
        tampered_receipt, model_commitment=pub_comm, public_inputs=x
    )
    print(f"    Tampered Output Rejected : {not tampered_report.valid} ({tampered_report.reason})")

    tampered_input_report = verifiable_ai_scorer.verify(
        receipt, model_commitment=pub_comm, public_inputs=x + 0.1
    )
    print(f"    Tampered Input Rejected  : {not tampered_input_report.valid} ({tampered_input_report.reason})")
    print("=" * 84)


if __name__ == "__main__":
    main()
