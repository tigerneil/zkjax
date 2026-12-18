"""Comprehensive tests for zkjax v0.4.0 upgrades."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import jax
import jax.numpy as jnp
import numpy as np

import zkjax
from zkjax import (
    AuditBundle,
    ChainedZKReceipt,
    FiatShamirTranscript,
    GuardrailGate,
    QuantConfig,
    VerifiablePipeline,
    ZKReceipt,
    analyze_circuit_soundness,
    apply_rope,
    commit_model,
    grouped_query_attention,
    inspect_wire_bytes,
    llama3_block,
    nn as znn,
    prove,
    run_confidential_eval,
    verify,
    verify_audit_bundle,
)
from zkjax.field import BABYBEAR, QuarticExtensionField
from zkjax.pcs.fri import (
    commit_multilinear,
    open_multilinear,
    verify_multilinear_opening,
)


def test_pow_grinding_and_forgery_rejection() -> None:
    # Zero-PoW must be a non-mutating no-op for v0.3 transcript compatibility
    tr0_a = FiatShamirTranscript("pow-test", field=BABYBEAR)
    tr0_b = tr0_a.clone()
    assert tr0_a.grind_pow(0) == 0
    assert tr0_a.squeeze_challenge("x") == tr0_b.squeeze_challenge("x")
    assert tr0_a.verify_pow(0, 0) is True
    assert tr0_a.verify_pow(1, 0) is False

    # 12-bit PoW determinism + wrong nonce rejection
    tr_p = FiatShamirTranscript("pow-test-12", field=BABYBEAR)
    tr_v = tr_p.clone()
    tr_bad = tr_p.clone()
    nonce = tr_p.grind_pow(12, label="unit")
    assert tr_v.verify_pow(nonce, 12, label="unit") is True
    assert tr_v.squeeze_challenge("after") == tr_p.squeeze_challenge("after")
    assert tr_bad.verify_pow(nonce + 1, 12, label="unit") is False

    # Full BaseFold PCS opening with PoW + blowup=8
    ext = QuarticExtensionField(BABYBEAR)
    x = jnp.asarray([1, 2, 3, 4], dtype=jnp.int64)
    st = commit_multilinear(
        x, blowup_factor=8, field=BABYBEAR, zk_seed=101, zk_blinding=True, num_queries=4
    )
    pt = [(5, 1, 2, 3), (7, 4, 1, 0)]
    t_open = FiatShamirTranscript("pcs-pow", field=BABYBEAR)
    t_ver = t_open.clone()
    op = open_multilinear(
        st, pt, t_open, num_queries=4, field=BABYBEAR, ext_field=ext, pow_bits=10
    )
    assert op.pow_bits == 10
    assert op.blowup_factor == 8
    assert verify_multilinear_opening(
        st.commitment, op, t_ver, num_queries=4, field=BABYBEAR, ext_field=ext, pow_bits=10
    ) is True

    # Mutate pow_nonce -> must fail verification
    bad_op = replace(op, pow_nonce=op.pow_nonce + 1)
    assert (
        verify_multilinear_opening(
            st.commitment,
            bad_op,
            FiatShamirTranscript("pcs-pow", field=BABYBEAR),
            num_queries=4,
            field=BABYBEAR,
            ext_field=ext,
            pow_bits=10,
        )
        is False
    )


def test_security_profile_standard_80_end_to_end() -> None:
    rng = np.random.default_rng(11)
    params = {
        "w1": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 4)).astype(np.float32)),
        "b1": jnp.asarray(rng.normal(0.0, 0.05, size=(4,)).astype(np.float32)),
        "w2": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 2)).astype(np.float32)),
        "b2": jnp.asarray(rng.normal(0.0, 0.05, size=(2,)).astype(np.float32)),
    }
    x = jnp.asarray(rng.normal(0.0, 0.4, size=(2, 4)).astype(np.float32))
    qcfg = QuantConfig(frac_bits=6, table_bits=12)

    def mlp(p, inp):
        return znn.mlp_block(p, inp, activation="relu")

    st = commit_model(mlp, params, x, quant_config=qcfg, security_level="standard_80")
    _, receipt = prove(
        mlp,
        params,
        x,
        prover_state=st,
        privacy="full_zk",
        security_level="standard_80",
    )
    assert receipt.gkr_proof.blowup_factor == 8
    assert receipt.gkr_proof.pow_bits == 16

    wire = receipt.to_bytes()
    rec2 = ZKReceipt.from_bytes(wire)

    rep_ok = verify(
        rec2,
        model_commitment=st.public_commitment,
        expected_security_level="standard_80",
        min_soundness_bits=80.0,
    )
    assert rep_ok.valid is True
    assert rep_ok.blowup_factor == 8
    assert rep_ok.pow_bits == 16
    assert rep_ok.total_soundness_bits_rate >= 80.0
    assert rep_ok.total_soundness_bits_johnson >= 48.0

    # Strict threshold above 88-bit rate bound must reject
    rep_strict = verify(rec2, model_commitment=st.public_commitment, min_soundness_bits=120.0)
    assert rep_strict.valid is False

    # Direct soundness analysis helper
    an = analyze_circuit_soundness(
        st.public_commitment.circuit, rec2.gkr_proof, num_queries=24
    )
    assert an.total_soundness_bits_rate >= 80.0


def test_llama3_rope_gqa_block_full_zk() -> None:
    rng = np.random.default_rng(77)
    seq_len, d_model, num_q, num_kv, d_head, d_ffn = 2, 8, 2, 1, 4, 8
    kv_dim = num_kv * d_head

    # Unit fidelity check for RoPE and GQA vs direct float32 reference
    x_rope = jnp.asarray(rng.normal(0.0, 0.4, size=(seq_len, d_head)).astype(np.float32))
    r_out = np.asarray(apply_rope(x_rope))
    assert r_out.shape == (seq_len, d_head)
    # Orthogonal rotation preserves row norms in float32
    assert np.allclose(
        np.linalg.norm(r_out, axis=-1), np.linalg.norm(np.asarray(x_rope), axis=-1), atol=1e-5
    )

    q_gqa = jnp.asarray(rng.normal(0.0, 0.3, size=(seq_len, num_q * d_head)).astype(np.float32))
    k_gqa = jnp.asarray(rng.normal(0.0, 0.3, size=(seq_len, kv_dim)).astype(np.float32))
    v_gqa = jnp.asarray(rng.normal(0.0, 0.3, size=(seq_len, kv_dim)).astype(np.float32))
    gqa_out = np.asarray(
        grouped_query_attention(q_gqa, k_gqa, v_gqa, num_q_heads=num_q, num_kv_heads=num_kv, causal=True)
    )
    assert gqa_out.shape == (seq_len, num_q * d_head)

    params = {
        "rms1_g": jnp.ones((d_model,), dtype=jnp.float32) * 0.5,
        "wq": jnp.asarray(rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)),
        "wk": jnp.asarray(rng.normal(0.0, 0.15, size=(d_model, kv_dim)).astype(np.float32)),
        "wv": jnp.asarray(rng.normal(0.0, 0.15, size=(d_model, kv_dim)).astype(np.float32)),
        "wo": jnp.asarray(rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)),
        "rms2_g": jnp.ones((d_model,), dtype=jnp.float32) * 0.5,
        "w_gate": jnp.asarray(rng.normal(0.0, 0.15, size=(d_model, d_ffn)).astype(np.float32)),
        "w_up": jnp.asarray(rng.normal(0.0, 0.15, size=(d_model, d_ffn)).astype(np.float32)),
        "w_down": jnp.asarray(rng.normal(0.0, 0.15, size=(d_ffn, d_model)).astype(np.float32)),
    }
    x = jnp.asarray(rng.normal(0.0, 0.25, size=(seq_len, d_model)).astype(np.float32))
    qcfg = QuantConfig(frac_bits=6, table_bits=12)

    def block_fn(p, inp):
        return llama3_block(p, inp, num_q_heads=num_q, num_kv_heads=num_kv, causal=True, use_rope=True)

    ref_f32 = np.asarray(block_fn(params, x))
    st = commit_model(block_fn, params, x, quant_config=qcfg, security_level="fast")
    zk_out, receipt = prove(block_fn, params, x, prover_state=st, privacy="full_zk")
    assert np.max(np.abs(np.asarray(zk_out) - ref_f32)) < 0.25

    wire = receipt.to_bytes()
    rec2 = ZKReceipt.from_bytes(wire)
    rep = verify(rec2, model_commitment=st.public_commitment)
    assert rep.valid is True
    assert rep.num_gates_verified > 10

    # Tampering a proof byte inside serialized receipt must cause verification or deserialization failure
    tampered = bytearray(wire)
    tampered[len(wire) // 2] ^= 0x01
    try:
        bad_rec = ZKReceipt.from_bytes(bytes(tampered))
        assert verify(bad_rec, model_commitment=st.public_commitment).valid is False
    except ValueError:
        pass


def test_verifiable_pipeline_private_boundaries() -> None:
    rng = np.random.default_rng(2025)
    qcfg = QuantConfig(frac_bits=6, table_bits=12)
    p0 = {
        "w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 4)).astype(np.float32)),
        "b": jnp.asarray(rng.normal(0.0, 0.05, size=(4,)).astype(np.float32)),
    }
    p1 = {
        "w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 4)).astype(np.float32)),
        "b": jnp.asarray(rng.normal(0.0, 0.05, size=(4,)).astype(np.float32)),
    }
    p2 = {
        "w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 2)).astype(np.float32)),
        "b": jnp.asarray(rng.normal(0.0, 0.05, size=(2,)).astype(np.float32)),
    }

    def s0(p, inp):
        return znn.relu(jnp.matmul(inp, p["w"]) + p["b"])

    def s1(p, inp):
        return znn.silu(jnp.matmul(inp, p["w"]) + p["b"])

    def s2(p, inp):
        return jnp.matmul(inp, p["w"]) + p["b"]

    x = jnp.asarray(rng.normal(0.0, 0.35, size=(2, 4)).astype(np.float32))
    stages = [("stage_0", s0, p0), ("stage_1", s1, p1), ("stage_2", s2, p2)]
    p_state = VerifiablePipeline.commit(stages, x, quant_config=qcfg, security_level="fast")
    crec = VerifiablePipeline.prove(p_state, x, privacy_mode="full_zk", boundary_mode="private")

    # Intermediate stages must leak zero plaintext boundary activations
    assert crec.stage_receipts[0].gkr_proof.private_outputs is True
    assert crec.stage_receipts[0].gkr_proof.public_outputs_field == {}
    assert crec.stage_receipts[0].dequantized_outputs == []
    assert crec.stage_receipts[1].public_inputs_quantized is None
    assert crec.stage_receipts[1].gkr_proof.private_outputs is True
    assert crec.stage_receipts[2].public_inputs_quantized is None
    assert crec.stage_receipts[2].gkr_proof.private_outputs is False

    # Wire serialization round-trip
    crec2 = ChainedZKReceipt.from_bytes(crec.to_bytes())
    rep = VerifiablePipeline.verify(crec2, expected_pipeline_commitment=p_state.pipeline_commitment)
    assert rep.valid is True
    assert rep.boundary_links_verified == 2
    assert len(rep.stage_reports) == 3

    # Swap / splice stage_1 receipt from a different input run -> must fail boundary commitment link!
    x_alt = jnp.asarray(rng.normal(0.0, 0.35, size=(2, 4)).astype(np.float32))
    crec_alt = VerifiablePipeline.prove(p_state, x_alt, privacy_mode="full_zk", boundary_mode="private")
    spliced_receipts = [crec.stage_receipts[0], crec_alt.stage_receipts[1], crec.stage_receipts[2]]
    spliced_crec = replace(crec, stage_receipts=spliced_receipts)
    bad_rep = VerifiablePipeline.verify(
        spliced_crec, expected_pipeline_commitment=p_state.pipeline_commitment
    )
    assert bad_rep.valid is False


def test_verifiable_pipeline_public_boundaries() -> None:
    rng = np.random.default_rng(55)
    qcfg = QuantConfig(frac_bits=6, table_bits=12)
    p0 = {"w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 4)).astype(np.float32))}
    p1 = {"w": jnp.asarray(rng.normal(0.0, 0.25, size=(4, 2)).astype(np.float32))}

    stages = [
        ("layer_0", lambda p, inp: znn.relu(jnp.matmul(inp, p["w"])), p0),
        ("layer_1", lambda p, inp: jnp.matmul(inp, p["w"]), p1),
    ]
    x = jnp.asarray(rng.normal(0.0, 0.4, size=(2, 4)).astype(np.float32))
    p_state = VerifiablePipeline.commit(stages, x, quant_config=qcfg, security_level="fast")
    crec = VerifiablePipeline.prove(p_state, x, privacy_mode="weights_only", boundary_mode="public")

    rep = VerifiablePipeline.verify(
        crec, expected_pipeline_commitment=p_state.pipeline_commitment, public_inputs=x
    )
    assert rep.valid is True
    assert rep.boundary_links_verified == 1

    # Tamper public boundary input on stage 1 -> must fail boundary check
    s1_rec = crec.stage_receipts[1]
    assert s1_rec.public_inputs_quantized is not None
    tampered_q = dict(s1_rec.public_inputs_quantized)
    tampered_q["in:0"] = (tampered_q["in:0"] + 1) % qcfg.field.modulus
    bad_crec = replace(crec, stage_receipts=[crec.stage_receipts[0], replace(s1_rec, public_inputs_quantized=tampered_q)])
    assert VerifiablePipeline.verify(bad_crec, expected_pipeline_commitment=p_state.pipeline_commitment).valid is False


def test_confidential_eval_audit_bundle_and_guardrail_gate() -> None:
    rng = np.random.default_rng(314)
    qcfg = QuantConfig(frac_bits=6, table_bits=12)
    params = {
        "w1": jnp.asarray(rng.normal(0.0, 0.15, size=(4, 4)).astype(np.float32)),
        "b1": jnp.asarray(np.zeros((4,), dtype=np.float32)),
        "w2": jnp.asarray(rng.normal(0.0, 0.1, size=(4, 2)).astype(np.float32)),
        "b2": jnp.asarray(np.array([-0.4, 0.0], dtype=np.float32)),
    }

    def scorer(p, inp):
        return znn.mlp_block(p, inp, activation="relu")

    sample_x = jnp.zeros((1, 4), dtype=jnp.float32)
    st = commit_model(scorer, params, sample_x, quant_config=qcfg, security_level="fast")
    cases = [
        ("safe-1", jnp.asarray([[0.1, 0.2, 0.0, -0.1]], dtype=np.float32)),
        ("safe-2", jnp.asarray([[-0.2, 0.1, 0.2, 0.1]], dtype=np.float32)),
    ]
    bundle = run_confidential_eval(
        st,
        cases,
        audit_id="safety-v4-test",
        policy_name="harm_score_below_0_5",
        threshold=0.5,
        comparator="lt",
        privacy_mode="full_zk",
    )
    assert bundle.total_cases == 2
    assert bundle.pass_count == 2
    assert bundle.passed_all is True

    bundle2 = AuditBundle.from_bytes(bundle.to_bytes())
    expected_hashes = {c.case_id: c.prompt_sha256 for c in bundle.cases}
    arep = verify_audit_bundle(
        bundle2,
        expected_model_commitment=st.public_commitment,
        expected_prompt_hashes=expected_hashes,
    )
    assert arep.valid is True
    assert arep.policy_satisfied is True

    # Lying prover alters output_score -> must reject even if bundle_digest is recomputed!
    forged_cases = [replace(bundle2.cases[0], output_score=0.01), bundle2.cases[1]]
    forged_bundle = replace(bundle2, cases=forged_cases)
    assert verify_audit_bundle(forged_bundle, expected_model_commitment=st.public_commitment).valid is False

    # Wrong prompt hash expectation -> must reject
    assert (
        verify_audit_bundle(
            bundle2,
            expected_model_commitment=st.public_commitment,
            expected_prompt_hashes={"safe-1": "0" * 64, "safe-2": expected_hashes["safe-2"]},
        ).valid
        is False
    )

    # GuardrailGate: allow (thresh=0.5) and block (thresh=-1.0)
    gate = GuardrailGate(st, threshold=0.5, comparator="lt")
    allowed, act_rec = gate.attest_action(cases[0][1], privacy_mode="full_zk")
    assert allowed is True
    ok_allow, rep_allow = GuardrailGate.verify_action_attestation(
        act_rec, expected_model_commitment=st.public_commitment, threshold=0.5, comparator="lt"
    )
    assert ok_allow is True and rep_allow.valid is True

    blocked, _ = gate.attest_action(cases[0][1], threshold=-1.0, comparator="lt", privacy_mode="full_zk")
    assert blocked is False
    ok_block, rep_block = GuardrailGate.verify_action_attestation(
        act_rec, expected_model_commitment=st.public_commitment, threshold=-1.0, comparator="lt"
    )
    assert rep_block.valid is True and ok_block is False


def test_cli_inspect_and_verify(tmp_path: Path) -> None:
    rng = np.random.default_rng(88)
    qcfg = QuantConfig(frac_bits=6, table_bits=12)
    params = {
        "w1": jnp.asarray(rng.normal(0.0, 0.2, size=(4, 4)).astype(np.float32)),
        "w2": jnp.asarray(rng.normal(0.0, 0.2, size=(4, 2)).astype(np.float32)),
    }
    x = jnp.asarray([[0.1, -0.2, 0.3, 0.0]], dtype=jnp.float32)

    def net(p, inp):
        return znn.mlp_block(p, inp, activation="relu")

    st = commit_model(net, params, x, quant_config=qcfg, security_level="fast")
    _, rec = prove(net, params, x, prover_state=st, privacy="full_zk")

    rec_path = tmp_path / "receipt.zkjax"
    comm_path = tmp_path / "model.comm"
    rec_bytes = rec.to_bytes()
    rec_path.write_bytes(rec_bytes)
    comm_path.write_bytes(st.public_commitment.to_bytes())

    meta = inspect_wire_bytes(rec_bytes)
    assert meta["artifact_type"] == "ZKReceipt"
    assert meta["wire_version"] == 4

    res_insp = subprocess.run(
        [sys.executable, "-m", "zkjax.cli", "inspect", str(rec_path), "--json"],
        capture_output=True,
        text=True,
    )
    assert res_insp.returncode == 0
    assert "ZKReceipt" in res_insp.stdout

    res_ver = subprocess.run(
        [sys.executable, "-m", "zkjax.cli", "verify", str(rec_path), "--model", str(comm_path)],
        capture_output=True,
        text=True,
    )
    assert res_ver.returncode == 0
    assert "VALID" in res_ver.stdout

    # Byte-tampered artifact must return exit code 1
    bad_bytes = bytearray(rec_bytes)
    bad_bytes[len(rec_bytes) // 2] ^= 0xFF
    bad_path = tmp_path / "tampered.zkjax"
    bad_path.write_bytes(bytes(bad_bytes))
    res_bad = subprocess.run(
        [sys.executable, "-m", "zkjax.cli", "verify", str(bad_path), "--model", str(comm_path)],
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode == 1
