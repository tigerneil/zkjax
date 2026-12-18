"""Comprehensive benchmark & evaluation suite for `zkjax` v0.3 Technical Report."""

from __future__ import annotations

import json
import time
import jax
import jax.numpy as jnp
import numpy as np

import zkjax
from zkjax.pipeline import VerifiablePipeline
from zkjax.proofs import select_committed_wires
from zkjax.quantization import QuantConfig
from zkjax.soundness import analyze_circuit_soundness


def benchmark_model(
    name: str,
    fn,
    params: dict[str, jax.Array],
    x: jax.Array,
    frac_bits: int = 7,
    table_bits: int = 12,
    privacy: str = "weights_only",
    num_queries: int = 4,
    challenge_field: str = "fp4",
    batched_pcs: bool = True,
    zk_blinding: bool | None = None,
) -> dict:
    model = zkjax.verifiable(
        fn,
        frac_bits=frac_bits,
        table_bits=table_bits,
        privacy=privacy,
        num_queries=num_queries,
        challenge_field=challenge_field,
        batched_pcs=batched_pcs,
        zk_blinding=zk_blinding,
    )

    # Warm-up compile & first run (triggers Pallas kernel JIT caches)
    t_c0 = time.perf_counter()
    state = model.commit(params, x)
    commit_cold_ms = (time.perf_counter() - t_c0) * 1000.0
    _, warm_receipt = model.prove(params, x, prover_state=state)
    _ = model.verify(
        warm_receipt,
        model_commitment=state.public_commitment,
        public_inputs=(x if privacy == "weights_only" else None),
    )

    # Warm timed run
    t_c1 = time.perf_counter()
    state = model.commit(params, x)
    commit_warm_ms = (time.perf_counter() - t_c1) * 1000.0

    zk_out, receipt = model.prove(params, x, prover_state=state)
    report = model.verify(
        receipt,
        model_commitment=state.public_commitment,
        public_inputs=(x if privacy == "weights_only" else None),
    )
    assert report.valid, f"Verification failed for {name}: {report.reason}"

    wire_receipt_bytes = len(receipt.to_bytes())
    circuit = state.public_commitment.circuit
    float_out = fn(params, x)
    diff = np.abs(np.asarray(zk_out) - np.asarray(float_out))
    mae = float(np.mean(diff))
    max_err = float(np.max(diff))

    all_wires = (
        set(circuit.input_wires)
        | set(circuit.weight_wires)
        | {g.output for g in circuit.gates}
    )
    committed_wires = select_committed_wires(circuit)
    analysis = analyze_circuit_soundness(circuit, receipt.gkr_proof, num_queries=num_queries)

    return {
        "name": name,
        "challenge_field": challenge_field,
        "batched_pcs": batched_pcs,
        "zk_blinding": analysis.zk_blinding_enabled,
        "privacy": privacy,
        "frac_bits": frac_bits,
        "table_bits": table_bits,
        "num_params": state.public_commitment.num_parameters,
        "num_gates": len(circuit.gates),
        "total_wires": len(all_wires),
        "committed_wires": len(committed_wires),
        "virtual_wires_eliminated": len(all_wires) - len(committed_wires),
        "num_pcs_openings": analysis.num_pcs_openings,
        "num_eval_claims": analysis.num_eval_claims,
        "total_sumcheck_rounds": analysis.total_sumcheck_rounds,
        "proof_size_kb": round(analysis.proof_size_bytes / 1024.0, 2),
        "wire_receipt_kb": round(wire_receipt_bytes / 1024.0, 2),
        "commit_cold_ms": round(commit_cold_ms, 2),
        "commit_warm_ms": round(commit_warm_ms, 2),
        "prove_warm_ms": round(receipt.prove_time_ms, 2),
        "verify_warm_ms": round(report.verify_time_ms, 2),
        "mae": round(mae, 5),
        "max_err": round(max_err, 5),
        "active_alg_bits": analysis.active_algebraic_bits,
        "alg_bits_fp": analysis.algebraic_bits_fp,
        "alg_bits_fp4": analysis.algebraic_bits_fp4,
    }


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. 2-Layer MLP Classifier (2x4 -> 8 -> 4)
    def mlp_fn(p, x):
        h = jnp.matmul(x, p["w1"]) + p["b1"]
        h = jax.nn.relu(h)
        h = jnp.matmul(h, p["w2"]) + p["b2"]
        return zkjax.nn.gelu(h)

    mlp_params = {
        "w1": jnp.asarray(rng.normal(0, 0.35, size=(4, 8)), dtype=jnp.float32),
        "b1": jnp.asarray(rng.normal(0, 0.10, size=(8,)), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0, 0.35, size=(8, 4)), dtype=jnp.float32),
        "b2": jnp.asarray(rng.normal(0, 0.10, size=(4,)), dtype=jnp.float32),
    }
    x_mlp = jnp.asarray(rng.normal(0, 0.5, size=(2, 4)), dtype=jnp.float32)

    # 2. Gated Residual Block (4x8, SiLU)
    def gated_res_fn(p, x):
        proj = jnp.matmul(x, p["w_proj"])
        gate = zkjax.nn.silu(jnp.matmul(x, p["w_gate"]))
        return x + proj * gate

    gated_params = {
        "w_proj": jnp.asarray(rng.normal(0, 0.3, size=(8, 8)), dtype=jnp.float32),
        "w_gate": jnp.asarray(rng.normal(0, 0.3, size=(8, 8)), dtype=jnp.float32),
    }
    x_gated = jnp.asarray(rng.normal(0, 0.4, size=(4, 8)), dtype=jnp.float32)

    # 3. Self-Attention + RMSNorm (non-power-of-2 seq_len=3, d=4)
    def attn_fn(p, x):
        h = zkjax.nn.rmsnorm(x, p["rms"])
        q = jnp.matmul(h, p["wq"])
        k = jnp.matmul(h, p["wk"])
        v = jnp.matmul(h, p["wv"])
        return x + zkjax.nn.attention(q, k, v)

    attn_params = {
        "rms": jnp.ones((4,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
    }
    x_attn = jnp.asarray(rng.normal(0, 0.5, size=(3, 4)), dtype=jnp.float32)

    # 4. Pre-RMSNorm Transformer Encoder Block (4x4, Full-ZK)
    def transformer_fn(p, x):
        return zkjax.nn.transformer_block(p, x)

    tf_params = {
        "rms1": jnp.ones((4,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
        "wo": jnp.asarray(rng.normal(0, 0.3, size=(4, 4)), dtype=jnp.float32),
        "rms2": jnp.ones((4,), dtype=jnp.float32),
        "w1": jnp.asarray(rng.normal(0, 0.3, size=(4, 8)), dtype=jnp.float32),
        "b1": jnp.zeros((8,), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0, 0.3, size=(8, 4)), dtype=jnp.float32),
        "b2": jnp.zeros((4,), dtype=jnp.float32),
    }
    x_tf = jnp.asarray(rng.normal(0, 0.5, size=(4, 4)), dtype=jnp.float32)

    # 5. Llama Decoder Block (2-Head Causal MHA + SwiGLU FFN, 4x4, Full-ZK)
    def llama_fn(p, x):
        return zkjax.nn.llama_block(p, x, num_heads=2, causal=True)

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
    x_llama = jnp.asarray(rng.normal(0, 0.45, size=(4, 4)), dtype=jnp.float32)

    # 6. Llama-3 Block (RoPE + Causal 2Q:1KV GQA + SwiGLU FFN, 2x8, Full-ZK)
    def llama3_fn(p, x):
        return zkjax.nn.llama3_block(p, x, num_q_heads=2, num_kv_heads=1, causal=True, use_rope=True)

    l3_params = {
        "rms1_g": jnp.ones((8,), dtype=jnp.float32) * 0.5,
        "wq": jnp.asarray(rng.normal(0, 0.15, size=(8, 8)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.15, size=(8, 4)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.15, size=(8, 4)), dtype=jnp.float32),
        "wo": jnp.asarray(rng.normal(0, 0.15, size=(8, 8)), dtype=jnp.float32),
        "rms2_g": jnp.ones((8,), dtype=jnp.float32) * 0.5,
        "w_gate": jnp.asarray(rng.normal(0, 0.15, size=(8, 8)), dtype=jnp.float32),
        "w_up": jnp.asarray(rng.normal(0, 0.15, size=(8, 8)), dtype=jnp.float32),
        "w_down": jnp.asarray(rng.normal(0, 0.15, size=(8, 8)), dtype=jnp.float32),
    }
    x_l3 = jnp.asarray(rng.normal(0, 0.25, size=(2, 8)), dtype=jnp.float32)

    results = [
        benchmark_model("MLP-2L (v0.3 Batched FP4)", mlp_fn, mlp_params, x_mlp, frac_bits=7, table_bits=12, privacy="weights_only"),
        benchmark_model("Gated-Residual (v0.3 Batched FP4)", gated_res_fn, gated_params, x_gated, frac_bits=7, table_bits=12, privacy="full_zk"),
        benchmark_model("Self-Attention+RMSNorm (v0.3 Batched FP4)", attn_fn, attn_params, x_attn, frac_bits=7, table_bits=12, privacy="weights_only"),
        benchmark_model("Transformer-Block (v0.2 Unbatched FP)", transformer_fn, tf_params, x_tf, frac_bits=7, table_bits=12, privacy="full_zk", challenge_field="fp", batched_pcs=False, zk_blinding=False),
        benchmark_model("Transformer-Block (v0.3 Batched FP4+ZK)", transformer_fn, tf_params, x_tf, frac_bits=7, table_bits=12, privacy="full_zk", challenge_field="fp4", batched_pcs=True, zk_blinding=True),
        benchmark_model("Llama-Decoder-Block (2H Causal+SwiGLU, v0.3 FP4+ZK)", llama_fn, llama_params, x_llama, frac_bits=7, table_bits=12, privacy="full_zk", challenge_field="fp4", batched_pcs=True, zk_blinding=True),
        benchmark_model("Llama3-Block (RoPE+GQA, v0.4 FP4+ZK)", llama3_fn, l3_params, x_l3, frac_bits=6, table_bits=12, privacy="full_zk", challenge_field="fp4", batched_pcs=True, zk_blinding=True),
    ]

    # 7. Chained-2L-Pipeline (Private Boundaries, Full-ZK)
    qcfg_p = QuantConfig(frac_bits=6, table_bits=12)
    p_s0 = {"w": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32)}
    p_s1 = {"w": jnp.asarray(rng.normal(0, 0.25, size=(4, 2)), dtype=jnp.float32)}
    x_pipe = jnp.asarray(rng.normal(0, 0.35, size=(2, 4)), dtype=jnp.float32)
    stages = [
        ("layer_0", lambda p, x: zkjax.nn.relu(jnp.matmul(x, p["w"])), p_s0),
        ("layer_1", lambda p, x: jnp.matmul(x, p["w"]), p_s1),
    ]
    t_pc0 = time.perf_counter()
    p_state = VerifiablePipeline.commit(stages, x_pipe, quant_config=qcfg_p, security_level="fast")
    _ = VerifiablePipeline.verify(
        VerifiablePipeline.prove(p_state, x_pipe, privacy_mode="full_zk", boundary_mode="private"),
        expected_pipeline_commitment=p_state.pipeline_commitment,
    )
    t_pc1 = time.perf_counter()
    p_state = VerifiablePipeline.commit(stages, x_pipe, quant_config=qcfg_p, security_level="fast")
    pipe_commit_warm_ms = (time.perf_counter() - t_pc1) * 1000.0
    crec = VerifiablePipeline.prove(p_state, x_pipe, privacy_mode="full_zk", boundary_mode="private")
    prep = VerifiablePipeline.verify(crec, expected_pipeline_commitment=p_state.pipeline_commitment)
    assert prep.valid, f"Pipeline verification failed: {prep.failure_reason}"
    results.append({
        "name": "Chained-2L-Pipeline (Private Boundaries, v0.4 FP4+ZK)",
        "challenge_field": "fp4",
        "batched_pcs": True,
        "zk_blinding": True,
        "privacy": "full_zk (private_boundaries)",
        "frac_bits": 6,
        "table_bits": 12,
        "num_params": p_state.pipeline_commitment.total_parameters,
        "num_gates": sum(r.num_gates_verified for r in prep.stage_reports),
        "commit_warm_ms": round(pipe_commit_warm_ms, 2),
        "prove_warm_ms": round(crec.total_prove_time_ms, 2),
        "verify_warm_ms": round(prep.verify_time_ms, 2),
        "wire_receipt_kb": round(crec.proof_size_bytes() / 1024.0, 2),
        "boundary_links_verified": prep.boundary_links_verified,
        "min_rate_bits": prep.min_soundness_bits_rate,
        "min_johnson_bits": prep.min_soundness_bits_johnson,
    })

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
