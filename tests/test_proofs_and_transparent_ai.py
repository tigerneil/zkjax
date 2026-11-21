"""Tests for FRI/Multilinear PCS, Sumcheck, LogUp, GKR, and Transparent AI workflows."""

from __future__ import annotations

from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np

import zkjax
from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import BABYBEAR
from zkjax.pallas_kernels import evaluate_mle, pallas_matmul_mod
from zkjax.pcs import (
    commit_multilinear,
    fri_commit,
    fri_prove,
    fri_verify,
    open_multilinear,
    verify_multilinear_opening,
)
from zkjax.proofs import (
    pad_matmul_operands,
    prove_activation_lookup,
    prove_matmul_sumcheck,
    prove_sumcheck_product,
    verify_activation_lookup,
    verify_matmul_sumcheck,
    verify_sumcheck_product,
)
from zkjax.quantization import QuantConfig


def test_fri_and_multilinear_pcs() -> None:
    rng = np.random.default_rng(123)
    poly_evals = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(32,)), dtype=jnp.int64)

    comm, tree, lde = fri_commit(poly_evals, blowup_factor=4, field=BABYBEAR)
    tp_prove = FiatShamirTranscript("test-fri", field=BABYBEAR)
    fri_proof = fri_prove(comm, tree, lde, tp_prove, num_queries=6, field=BABYBEAR)

    tp_verify = FiatShamirTranscript("test-fri", field=BABYBEAR)
    assert fri_verify(comm, fri_proof, tp_verify, num_queries=6, field=BABYBEAR)

    # Tamper with final_constant -> must fail
    bad_fri = replace(fri_proof, final_constant=(fri_proof.final_constant + 1) % BABYBEAR.modulus)
    tp_bad = FiatShamirTranscript("test-fri", field=BABYBEAR)
    assert not fri_verify(comm, bad_fri, tp_bad, num_queries=6, field=BABYBEAR)

    # Multilinear PCS commit & open
    tensor = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(6, 5)), dtype=jnp.int64)
    state = commit_multilinear(tensor, field=BABYBEAR)
    point = [111, 222, 333, 444, 555]  # 2^5 = 32 padded size -> 5 vars

    tp_m_prove = FiatShamirTranscript("test-mle-pcs", field=BABYBEAR)
    m_proof = open_multilinear(state, point, tp_m_prove, num_queries=5, field=BABYBEAR)
    expected_eval = evaluate_mle(tensor, point, field=BABYBEAR)
    assert m_proof.evaluation == expected_eval

    tp_m_verify = FiatShamirTranscript("test-mle-pcs", field=BABYBEAR)
    assert verify_multilinear_opening(
        state.commitment, m_proof, tp_m_verify, num_queries=5, field=BABYBEAR
    )

    # Tamper with claimed evaluation -> must fail
    bad_m_proof = replace(m_proof, evaluation=(m_proof.evaluation + 7) % BABYBEAR.modulus)
    tp_m_bad = FiatShamirTranscript("test-mle-pcs", field=BABYBEAR)
    assert not verify_multilinear_opening(
        state.commitment, bad_m_proof, tp_m_bad, num_queries=5, field=BABYBEAR
    )


def test_sumcheck_and_matmul_sumcheck() -> None:
    rng = np.random.default_rng(456)
    a = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16,)), dtype=jnp.int64)
    b = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16,)), dtype=jnp.int64)

    tp_p = FiatShamirTranscript("test-sc", field=BABYBEAR)
    sc_proof = prove_sumcheck_product(a, b, tp_p, field=BABYBEAR)

    tp_v = FiatShamirTranscript("test-sc", field=BABYBEAR)
    ok, chals = verify_sumcheck_product(sc_proof, num_vars=4, transcript=tp_v, field=BABYBEAR)
    assert ok
    assert sc_proof.final_a == evaluate_mle(a, chals, field=BABYBEAR)
    assert sc_proof.final_b == evaluate_mle(b, chals, field=BABYBEAR)

    # MatMul sumcheck on (5, 6) @ (6, 4) -> padded (8, 8) @ (8, 4)
    mat_a = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(5, 6)), dtype=jnp.int64)
    mat_b = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(6, 4)), dtype=jnp.int64)
    a_pad, b_pad, _ = pad_matmul_operands(mat_a, mat_b, field=BABYBEAR)
    c_pad = pallas_matmul_mod(a_pad, b_pad, field=BABYBEAR)

    r_i = [101, 202, 303]  # log2(8) = 3
    r_j = [404, 505]  # log2(4) = 2
    expected_c = evaluate_mle(c_pad.reshape(-1), r_i + r_j, field=BABYBEAR)

    tp_mp = FiatShamirTranscript("test-mm", field=BABYBEAR)
    mm_proof = prove_matmul_sumcheck(mat_a, mat_b, r_i, r_j, tp_mp, field=BABYBEAR)
    assert mm_proof.claimed_c_eval == expected_c

    tp_mv = FiatShamirTranscript("test-mm", field=BABYBEAR)
    ok_mm, pt_a, pt_b = verify_matmul_sumcheck(mm_proof, expected_c, tp_mv, field=BABYBEAR)
    assert ok_mm
    assert mm_proof.a_eval == evaluate_mle(a_pad.reshape(-1), pt_a, field=BABYBEAR)
    assert mm_proof.b_eval == evaluate_mle(b_pad.reshape(-1), pt_b, field=BABYBEAR)


def test_logup_activation_lookups() -> None:
    qcfg = QuantConfig(frac_bits=6, table_bits=10)
    x_float = jnp.array([-2.5, -0.5, 0.0, 0.25, 1.0, 2.0, -1.2, 0.8])
    x_field = qcfg.quantize(x_float)

    for kind in ("relu", "gelu", "silu", "sigmoid", "tanh"):
        y_field = qcfg.apply_activation_in_field(x_field, kind)
        tp_p = FiatShamirTranscript(f"logup-{kind}", field=qcfg.field)
        proof = prove_activation_lookup(x_field, y_field, kind, qcfg, tp_p, num_queries=4)

        tp_v = FiatShamirTranscript(f"logup-{kind}", field=qcfg.field)
        assert verify_activation_lookup(proof, qcfg, tp_v, num_queries=4)

        # Falsify witness_sum -> must reject
        bad_proof = replace(proof, witness_sum=(proof.witness_sum + 1) % qcfg.field.modulus)
        tp_bad = FiatShamirTranscript(f"logup-{kind}", field=qcfg.field)
        assert not verify_activation_lookup(bad_proof, qcfg, tp_bad, num_queries=4)


def test_end_to_end_verifiable_mlp_and_tamper_resistance() -> None:
    @zkjax.verifiable(frac_bits=6, table_bits=11, privacy="weights_only")
    def mlp_Classifier(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        h = jnp.matmul(x, params["w1"]) + params["b1"]
        h = jax.nn.relu(h)
        h = jnp.matmul(h, params["w2"]) + params["b2"]
        return zkjax.nn.gelu(h)

    rng = np.random.default_rng(2026)
    params = {
        "w1": jnp.asarray(rng.normal(0, 0.3, size=(4, 6)), dtype=jnp.float32),
        "b1": jnp.asarray(rng.normal(0, 0.1, size=(6,)), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0, 0.3, size=(6, 4)), dtype=jnp.float32),
        "b2": jnp.asarray(rng.normal(0, 0.1, size=(4,)), dtype=jnp.float32),
    }
    x = jnp.asarray(rng.normal(0, 0.5, size=(2, 4)), dtype=jnp.float32)

    # 1. Commit to private model weights
    prover_state = mlp_Classifier.commit(params, x)
    pub_commitment = prover_state.public_commitment
    assert pub_commitment.num_parameters == 4 * 6 + 6 + 6 * 4 + 4

    # 2. Prove inference execution on Pallas
    zk_out, receipt = mlp_Classifier.prove(params, x, prover_state=prover_state)
    float_out = mlp_Classifier(params, x)
    # Check quantized Pallas inference closely matches IEEE-754 float inference
    assert np.allclose(np.asarray(zk_out), np.asarray(float_out), atol=0.12)

    # 3. Verify receipt using only public ModelCommitment and public input x
    report = mlp_Classifier.verify(receipt, model_commitment=pub_commitment, public_inputs=x)
    assert report.valid
    assert report.num_gates_verified == len(pub_commitment.circuit.gates)

    # 4. Tamper test A: Wrong public input x_fake -> must fail
    x_fake = x + 0.5
    bad_report_input = mlp_Classifier.verify(
        receipt, model_commitment=pub_commitment, public_inputs=x_fake
    )
    assert not bad_report_input.valid

    # 5. Tamper test B: Falsified dequantized output -> must fail
    tampered_dq = [arr + 1.0 for arr in receipt.dequantized_outputs]
    bad_receipt_out = replace(receipt, dequantized_outputs=tampered_dq)
    bad_report_out = mlp_Classifier.verify(
        bad_receipt_out, model_commitment=pub_commitment, public_inputs=x
    )
    assert not bad_report_out.valid

    # 6. Tamper test C: Different model weights -> commitment mismatch must fail
    other_params = dict(params, w1=params["w1"] + 0.2)
    other_state = mlp_Classifier.commit(other_params, x)
    bad_report_model = mlp_Classifier.verify(
        receipt, model_commitment=other_state.public_commitment, public_inputs=x
    )
    assert not bad_report_model.valid


def test_full_zk_gated_residual_block() -> None:
    """Test `privacy='full_zk'` (both weights and inputs private) with residual + gating."""

    @zkjax.verifiable(frac_bits=6, table_bits=11, privacy="full_zk")
    def gated_residual_net(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        proj = jnp.matmul(x, params["w_proj"])
        gate = zkjax.nn.sigmoid(jnp.matmul(x, params["w_gate"]))
        gated = proj * gate
        return x + gated

    rng = np.random.default_rng(77)
    params = {
        "w_proj": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "w_gate": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
    }
    x = jnp.asarray(rng.normal(0, 0.4, size=(2, 4)), dtype=jnp.float32)

    out, receipt = gated_residual_net.prove(params, x)
    assert receipt.public_inputs_quantized is None  # Input is private in full_zk mode!

    report = gated_residual_net.verify(receipt)
    assert report.valid
    float_ref = gated_residual_net(params, x)
    assert np.allclose(np.asarray(out), np.asarray(float_ref), atol=0.12)
