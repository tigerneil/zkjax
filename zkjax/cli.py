"""Standalone command-line tool for inspecting, verifying, and demoing `zkjax` artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import jax.numpy as jnp
import numpy as np

from zkjax.audit import AuditBundle, run_confidential_eval, verify_audit_bundle
from zkjax.inferenceproofs import run_adapter_subcommand, run_six_checks_benchmark
from zkjax.pipeline import ChainedZKReceipt, PipelineCommitment, VerifiablePipeline
from zkjax.quantization import QuantConfig
from zkjax.serialization import (
    _WIRE_MAGIC_AUDIT_BUNDLE,
    _WIRE_MAGIC_CHAINED_RECEIPT,
    _WIRE_MAGIC_RECEIPT,
    _WIRE_MAGIC_RECEIPT_V3,
    deserialize_audit_bundle,
    deserialize_chained_receipt,
    deserialize_model_commitment,
    deserialize_pipeline_commitment,
    deserialize_receipt,
    inspect_wire_bytes,
)
from zkjax.soundness import analyze_circuit_soundness
from zkjax.tracer import nn as znn
from zkjax.transparent_ai import ModelCommitment, commit_model, prove, verify


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        data = path.read_bytes()
        meta = inspect_wire_bytes(data)
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR inspecting {path}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(meta, indent=2))
    else:
        print(f"zkjax artifact: {meta['artifact_type']} (wire v{meta['wire_version']}, {meta['size_bytes']} bytes)")
        for k, v in meta.items():
            if k not in ("artifact_type", "wire_version", "size_bytes"):
                print(f"  {k}: {v}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        data = path.read_bytes()
        if len(data) < 6:
            raise ValueError("Payload too short.")
        magic = data[:6]
        expected_comm: Any = None
        if args.model:
            expected_bytes = Path(args.model).read_bytes()
            if magic == _WIRE_MAGIC_CHAINED_RECEIPT:
                expected_comm = deserialize_pipeline_commitment(expected_bytes)
            else:
                expected_comm = deserialize_model_commitment(expected_bytes)

        if magic in (_WIRE_MAGIC_RECEIPT, _WIRE_MAGIC_RECEIPT_V3):
            rec = deserialize_receipt(data)
            mc: ModelCommitment | None = expected_comm
            rep = verify(rec, model_commitment=mc, min_soundness_bits=args.min_soundness)
            payload = {
                "artifact_type": "ZKReceipt",
                "valid": rep.valid,
                "reason": rep.reason,
                "model_root": rep.model_root,
                "num_gates_verified": rep.num_gates_verified,
                "blowup_factor": rep.blowup_factor,
                "pow_bits": rep.pow_bits,
                "total_soundness_bits_rate": rep.total_soundness_bits_rate,
                "total_soundness_bits_johnson": rep.total_soundness_bits_johnson,
                "proof_size_bytes": rep.proof_size_bytes,
                "verify_time_ms": round(rep.verify_time_ms, 2),
            }
            summary_str = rep.summary()
            valid = rep.valid
        elif magic == _WIRE_MAGIC_CHAINED_RECEIPT:
            crec: ChainedZKReceipt = deserialize_chained_receipt(data)
            pc: PipelineCommitment | None = expected_comm
            prep = VerifiablePipeline.verify(
                crec, expected_pipeline_commitment=pc, min_soundness_bits=args.min_soundness
            )
            payload = {
                "artifact_type": "ChainedZKReceipt",
                "valid": prep.valid,
                "reason": prep.failure_reason or "OK",
                "pipeline_root": prep.pipeline_root,
                "boundary_mode": prep.boundary_mode,
                "num_stages": prep.num_stages,
                "boundary_links_verified": prep.boundary_links_verified,
                "min_soundness_bits_rate": prep.min_soundness_bits_rate,
                "min_soundness_bits_johnson": prep.min_soundness_bits_johnson,
                "verify_time_ms": round(prep.verify_time_ms, 2),
            }
            summary_str = prep.summary()
            valid = prep.valid
        elif magic == _WIRE_MAGIC_AUDIT_BUNDLE:
            bundle: AuditBundle = deserialize_audit_bundle(data)
            mc = expected_comm
            arep = verify_audit_bundle(
                bundle, expected_model_commitment=mc, min_soundness_bits=args.min_soundness
            )
            payload = {
                "artifact_type": "AuditBundle",
                "valid": arep.valid,
                "reason": arep.failure_reason or "OK",
                "audit_id": arep.audit_id,
                "model_root": arep.model_root,
                "cases_verified": arep.cases_verified,
                "cases_passed_policy": arep.cases_passed_policy,
                "policy_satisfied": arep.policy_satisfied,
                "min_soundness_bits_rate": arep.min_soundness_bits_rate,
                "verify_time_ms": round(arep.verify_time_ms, 2),
            }
            summary_str = arep.summary()
            valid = arep.valid
        else:
            raise ValueError(f"Unsupported artifact magic for verification: {magic!r}")
    except Exception as exc:
        if args.json:
            print(json.dumps({"valid": False, "error": str(exc)}, indent=2))
        else:
            print(f"VERIFICATION ERROR ({path}): {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(summary_str)
    return 0 if valid else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    qcfg = QuantConfig(frac_bits=6, table_bits=12)
    sec = args.security

    if args.mode == "llama3":
        rng = np.random.default_rng(42)
        seq_len, d_model, num_q, num_kv, d_head, d_ffn = 2, 8, 2, 1, 4, 8
        kv_dim = num_kv * d_head
        params = {
            "rms1_g": jnp.asarray(np.ones((d_model,), dtype=np.float32) * 0.5),
            "wq": jnp.asarray(rng.normal(0.0, 0.2, size=(d_model, d_model)).astype(np.float32)),
            "wk": jnp.asarray(rng.normal(0.0, 0.2, size=(d_model, kv_dim)).astype(np.float32)),
            "wv": jnp.asarray(rng.normal(0.0, 0.2, size=(d_model, kv_dim)).astype(np.float32)),
            "wo": jnp.asarray(rng.normal(0.0, 0.2, size=(d_model, d_model)).astype(np.float32)),
            "rms2_g": jnp.asarray(np.ones((d_model,), dtype=np.float32) * 0.5),
            "w_gate": jnp.asarray(rng.normal(0.0, 0.2, size=(d_model, d_ffn)).astype(np.float32)),
            "w_up": jnp.asarray(rng.normal(0.0, 0.2, size=(d_model, d_ffn)).astype(np.float32)),
            "w_down": jnp.asarray(rng.normal(0.0, 0.2, size=(d_ffn, d_model)).astype(np.float32)),
        }
        x = jnp.asarray(rng.normal(0.0, 0.25, size=(seq_len, d_model)).astype(np.float32))

        def block_fn(p: Any, inp: jax.Array) -> jax.Array:
            return znn.llama3_block(p, inp, num_q_heads=num_q, num_kv_heads=num_kv, causal=True, use_rope=True)

        prover_state = commit_model(block_fn, params, x, quant_config=qcfg, security_level=sec)
        _, receipt = prove(
            block_fn, params, x, prover_state=prover_state, privacy="full_zk", security_level=sec
        )
        rep = verify(receipt, model_commitment=prover_state.public_commitment, expected_security_level=sec)
        if args.out:
            Path(args.out).write_bytes(receipt.to_bytes())
        print(f"[demo:llama3] security={sec}, params={prover_state.public_commitment.num_parameters}, prove={receipt.prove_time_ms:.1f}ms")
        print(f"  {rep.summary()}")
        return 0 if rep.valid else 1

    if args.mode == "pipeline":
        rng = np.random.default_rng(7)
        s0_p = {
            "w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 4)).astype(np.float32)),
            "b": jnp.asarray(rng.normal(0.0, 0.05, size=(4,)).astype(np.float32)),
        }
        s1_p = {
            "w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 2)).astype(np.float32)),
            "b": jnp.asarray(rng.normal(0.0, 0.05, size=(2,)).astype(np.float32)),
        }

        def stage0(p: Any, inp: jax.Array) -> jax.Array:
            return znn.relu(jnp.matmul(inp, p["w"]) + p["b"])

        def stage1(p: Any, inp: jax.Array) -> jax.Array:
            return jnp.matmul(inp, p["w"]) + p["b"]

        x = jnp.asarray(rng.normal(0.0, 0.4, size=(2, 4)).astype(np.float32))
        p_state = VerifiablePipeline.commit(
            [("hidden_layer", stage0, s0_p), ("head_layer", stage1, s1_p)],
            x,
            quant_config=qcfg,
            security_level=sec,
        )
        crec = VerifiablePipeline.prove(p_state, x, privacy_mode="full_zk", boundary_mode="private")
        prep = VerifiablePipeline.verify(crec, expected_pipeline_commitment=p_state.pipeline_commitment)
        if args.out:
            Path(args.out).write_bytes(crec.to_bytes())
        print(f"[demo:pipeline] security={sec}, boundary=private, size={crec.proof_size_bytes()}B, prove={crec.total_prove_time_ms:.1f}ms")
        print(f"  {prep.summary()}")
        return 0 if prep.valid else 1

    # mode == "audit"
    rng = np.random.default_rng(99)
    guard_params = {
        "w1": jnp.asarray(rng.normal(0.0, 0.2, size=(4, 4)).astype(np.float32)),
        "b1": jnp.asarray(np.zeros((4,), dtype=np.float32)),
        "w2": jnp.asarray(rng.normal(0.0, 0.15, size=(4, 2)).astype(np.float32)),
        "b2": jnp.asarray(np.full((2,), -0.2, dtype=np.float32)),
    }

    def safety_cls(p: Any, inp: jax.Array) -> jax.Array:
        return znn.mlp_block(p, inp, activation="relu")

    sample_x = jnp.ones((1, 4), dtype=jnp.float32) * 0.25
    st = commit_model(safety_cls, guard_params, sample_x, quant_config=qcfg, security_level=sec)
    cases = [
        ("prompt-alpha", jnp.asarray([[0.1, 0.2, -0.1, 0.05]], dtype=np.float32)),
        ("prompt-beta", jnp.asarray([[-0.2, 0.1, 0.15, -0.1]], dtype=np.float32)),
        ("prompt-gamma", jnp.asarray([[0.05, -0.15, 0.2, 0.1]], dtype=np.float32)),
    ]
    bundle = run_confidential_eval(
        st,
        cases,
        audit_id="demo-redteam-audit",
        policy_name="toxicity_risk_below_threshold",
        threshold=1.0,
        comparator="lt",
        privacy_mode="full_zk",
        security_level=sec,
    )
    arep = verify_audit_bundle(bundle, expected_model_commitment=st.public_commitment)
    if args.out:
        Path(args.out).write_bytes(bundle.to_bytes())
    print(f"[demo:audit] {bundle.summary()}")
    print(f"  {arep.summary()}")
    return 0 if (arep.valid and arep.policy_satisfied) else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    qcfg = QuantConfig(frac_bits=6, table_bits=12)
    rng = np.random.default_rng(123)
    rows: list[tuple[str, int, int, float, float, int, float, float]] = []

    # 1. Small MLP (weights_only vs full_zk fast)
    mlp_p = {
        "w1": jnp.asarray(rng.normal(0.0, 0.2, size=(4, 8)).astype(np.float32)),
        "b1": jnp.asarray(np.zeros((8,), dtype=np.float32)),
        "w2": jnp.asarray(rng.normal(0.0, 0.2, size=(8, 4)).astype(np.float32)),
        "b2": jnp.asarray(np.zeros((4,), dtype=np.float32)),
    }
    x_mlp = jnp.asarray(rng.normal(0.0, 0.3, size=(2, 4)).astype(np.float32))
    st_mlp = commit_model(lambda p, x: znn.mlp_block(p, x, activation="relu"), mlp_p, x_mlp, quant_config=qcfg, security_level="fast")
    _, r_mlp = prove(lambda p, x: znn.mlp_block(p, x, activation="relu"), mlp_p, x_mlp, prover_state=st_mlp, privacy="full_zk", security_level="fast")
    rep_mlp = verify(r_mlp, model_commitment=st_mlp.public_commitment)
    rows.append(("MLP-4x8-4 (fast, full_zk)", st_mlp.public_commitment.num_parameters, rep_mlp.num_gates_verified, r_mlp.prove_time_ms, rep_mlp.verify_time_ms, rep_mlp.proof_size_bytes, rep_mlp.total_soundness_bits_rate, rep_mlp.total_soundness_bits_johnson))

    # 2. Llama-3 Block (RoPE + Causal GQA + SwiGLU)
    kv_dim = 4
    l3_p = {
        "rms1_g": jnp.ones((8,), dtype=jnp.float32) * 0.5,
        "wq": jnp.asarray(rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)),
        "wk": jnp.asarray(rng.normal(0.0, 0.15, size=(8, kv_dim)).astype(np.float32)),
        "wv": jnp.asarray(rng.normal(0.0, 0.15, size=(8, kv_dim)).astype(np.float32)),
        "wo": jnp.asarray(rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)),
        "rms2_g": jnp.ones((8,), dtype=jnp.float32) * 0.5,
        "w_gate": jnp.asarray(rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)),
        "w_up": jnp.asarray(rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)),
        "w_down": jnp.asarray(rng.normal(0.0, 0.15, size=(8, 8)).astype(np.float32)),
    }
    x_l3 = jnp.asarray(rng.normal(0.0, 0.25, size=(2, 8)).astype(np.float32))
    l3_fn = lambda p, x: znn.llama3_block(p, x, num_q_heads=2, num_kv_heads=1, causal=True, use_rope=True)
    st_l3 = commit_model(l3_fn, l3_p, x_l3, quant_config=qcfg, security_level="fast")
    _, r_l3 = prove(l3_fn, l3_p, x_l3, prover_state=st_l3, privacy="full_zk", security_level="fast")
    rep_l3 = verify(r_l3, model_commitment=st_l3.public_commitment)
    rows.append(("Llama3-Block RoPE+GQA (fast)", st_l3.public_commitment.num_parameters, rep_l3.num_gates_verified, r_l3.prove_time_ms, rep_l3.verify_time_ms, rep_l3.proof_size_bytes, rep_l3.total_soundness_bits_rate, rep_l3.total_soundness_bits_johnson))

    # 3. 2-Stage Private-Boundary Chained Pipeline
    s0 = {"w": jnp.asarray(rng.normal(0.0, 0.2, size=(4, 4)).astype(np.float32))}
    s1 = {"w": jnp.asarray(rng.normal(0.0, 0.2, size=(4, 2)).astype(np.float32))}
    st_pipe = VerifiablePipeline.commit(
        [("l0", lambda p, x: znn.relu(jnp.matmul(x, p["w"])), s0), ("l1", lambda p, x: jnp.matmul(x, p["w"]), s1)],
        jnp.asarray(rng.normal(0.0, 0.3, size=(2, 4)).astype(np.float32)),
        quant_config=qcfg,
        security_level="fast",
    )
    crec = VerifiablePipeline.prove(st_pipe, jnp.asarray(rng.normal(0.0, 0.3, size=(2, 4)).astype(np.float32)), boundary_mode="private")
    prep = VerifiablePipeline.verify(crec, expected_pipeline_commitment=st_pipe.pipeline_commitment)
    tot_gates = sum(r.num_gates_verified for r in prep.stage_reports)
    rows.append(("Pipeline-2L PrivateBound (fast)", st_pipe.pipeline_commitment.total_parameters, tot_gates, crec.total_prove_time_ms, prep.verify_time_ms, crec.proof_size_bytes(), prep.min_soundness_bits_rate, prep.min_soundness_bits_johnson))

    if not args.quick:
        st_80 = commit_model(lambda p, x: znn.mlp_block(p, x, activation="relu"), mlp_p, x_mlp, quant_config=qcfg, security_level="standard_80")
        _, r_80 = prove(lambda p, x: znn.mlp_block(p, x, activation="relu"), mlp_p, x_mlp, prover_state=st_80, privacy="full_zk", security_level="standard_80")
        rep_80 = verify(r_80, model_commitment=st_80.public_commitment, expected_security_level="standard_80")
        an_80 = analyze_circuit_soundness(st_80.public_commitment.circuit, r_80.gkr_proof, num_queries=24, blowup_factor=8, pow_bits=16)
        rows.append(("MLP-4x8-4 (standard_80+PoW)", st_80.public_commitment.num_parameters, rep_80.num_gates_verified, r_80.prove_time_ms, rep_80.verify_time_ms, an_80.proof_size_bytes, an_80.total_soundness_bits_rate, an_80.total_soundness_bits_johnson))

    print(f"{'Benchmark':32} {'Params':>7} {'Gates':>6} {'Prove(ms)':>10} {'Verify(ms)':>11} {'Bytes':>8} {'Rate(b)':>8} {'John(b)':>8}")
    print("-" * 96)
    for name, npa, ng, pms, vms, sz, br, bj in rows:
        print(f"{name:32} {npa:7d} {ng:6d} {pms:10.1f} {vms:11.1f} {sz:8d} {br:8.1f} {bj:8.1f}")
    return 0


def _cmd_iproofs_check(args: argparse.Namespace) -> int:
    rep = run_six_checks_benchmark(
        arch=args.arch,
        security_level=args.security,
        num_requests=args.requests,
        output_tokens=args.output_tokens,
    )
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.summary())
    return 0 if rep.all_passed else 1


def _cmd_iproofs_adapter(args: argparse.Namespace) -> int:
    return run_adapter_subcommand(args.subcommand, args.job_json, args.out_json)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zkjax",
        description="zkjax v0.4.0 CLI: inspect, verify, demo, and benchmark verifiable JAX AI proofs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect binary zkjax commitment/proof/bundle metadata.")
    p_insp.add_argument("path", help="Path to binary .zkjax artifact.")
    p_insp.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_insp.set_defaults(func=_cmd_inspect)

    p_ver = sub.add_parser("verify", help="Cryptographically verify a ZKReceipt, ChainedZKReceipt, or AuditBundle.")
    p_ver.add_argument("path", help="Path to binary receipt or audit bundle.")
    p_ver.add_argument("--model", default=None, help="Optional expected ModelCommitment or PipelineCommitment file.")
    p_ver.add_argument("--min-soundness", type=float, default=None, help="Minimum required rate-bound soundness bits.")
    p_ver.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    p_ver.set_defaults(func=_cmd_verify)

    p_demo = sub.add_parser("demo", help="Run a self-contained end-to-end ZK demonstration.")
    p_demo.add_argument("--mode", choices=["llama3", "pipeline", "audit"], default="llama3")
    p_demo.add_argument("--security", choices=["fast", "standard_80"], default="fast")
    p_demo.add_argument("--out", default=None, help="Optional path to save generated binary artifact.")
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("bench", help="Run quick interactive benchmarks across zkjax v0.4 workloads.")
    p_bench.add_argument("--quick", action="store_true", help="Skip 80-bit production profile timing.")
    p_bench.set_defaults(func=_cmd_bench)

    p_ip = sub.add_parser("iproofs", help="Lucid Computing inferenceproofs.ai adapter/1 and 6-Check tools.")
    ip_sub = p_ip.add_subparsers(dest="iproofs_cmd", required=True)

    p_ip_chk = ip_sub.add_parser("check", help="Run the 6-Check (CH-6) tamper & fidelity suite.")
    p_ip_chk.add_argument("--arch", choices=["mlp_lm", "llama3_lm"], default="mlp_lm")
    p_ip_chk.add_argument("--security", choices=["fast", "standard_80"], default="fast")
    p_ip_chk.add_argument("--requests", type=int, default=2)
    p_ip_chk.add_argument("--output-tokens", type=int, default=1)
    p_ip_chk.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    p_ip_chk.set_defaults(func=_cmd_iproofs_check)

    p_ip_adp = ip_sub.add_parser("adapter", help="Execute one adapter/1 subcommand.")
    p_ip_adp.add_argument("subcommand", choices=["info", "setup", "commit", "prove", "verify", "perturb", "mutate_reply"])
    p_ip_adp.add_argument("job_json", help="Container/host path to job.json.")
    p_ip_adp.add_argument("out_json", help="Container/host path to out.json.")
    p_ip_adp.set_defaults(func=_cmd_iproofs_adapter)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
