"""Tests for `zkjax` v0.3: true F_{p^4} execution, Batched Interleaved BaseFold, ZK blinding, Llama blocks, and binary wire serialization."""

from __future__ import annotations

from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import zkjax
from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import BABYBEAR, QuarticExtensionField
from zkjax.pallas_kernels import (
    evaluate_mle,
    evaluate_mle_fp4,
    evaluate_mle_scalar_fp4,
    pallas_mle_fold_fp4,
    pallas_sumcheck_deg2_round_fp4,
    pallas_sumcheck_deg3_round_fp4,
)
from zkjax.pcs import (
    commit_multilinear,
    commit_multilinear_packed,
    compute_zk_mask_vars,
    open_multilinear,
    open_multilinear_batch,
    verify_multilinear_batch,
    verify_multilinear_opening,
)
from zkjax.proofs import select_committed_wires


def test_fp4_scalar_vs_jax_and_pallas_sumcheck() -> None:
    ext = QuarticExtensionField(BABYBEAR)
    rng = np.random.default_rng(1240)
    a = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16, 4)), dtype=jnp.int64)
    b = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16, 4)), dtype=jnp.int64)
    e = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16, 4)), dtype=jnp.int64)

    for i in range(4):
        ai = tuple(int(x) for x in a[i])
        bi = tuple(int(x) for x in b[i])
        assert tuple(int(x) for x in ext.mul(a[i], b[i])) == ext.scalar_mul(ai, bi)
        assert tuple(int(x) for x in ext.inv(a[i])) == ext.scalar_inv(ai)

    # Scalar vs Pallas MLE evaluation over F_{p^4}
    base_tbl = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16,)), dtype=jnp.int64)
    pt4 = [tuple(int(x) for x in rng.integers(0, BABYBEAR.modulus, size=(4,))) for _ in range(4)]
    assert evaluate_mle_fp4(base_tbl, pt4, ext) == evaluate_mle_scalar_fp4(base_tbl, pt4, ext)

    # Deg-2 & Deg-3 Pallas F_{p^4} round + fold checks
    d2 = pallas_sumcheck_deg2_round_fp4(a, b, ext)
    assert jnp.array_equal(ext.add(d2[0], d2[1]), jnp.mod(jnp.sum(ext.mul(a, b), axis=0), BABYBEAR.modulus))

    d3 = pallas_sumcheck_deg3_round_fp4(e, a, b, ext)
    assert jnp.array_equal(
        ext.add(d3[0], d3[1]),
        jnp.mod(jnp.sum(ext.mul(e, ext.mul(a, b)), axis=0), BABYBEAR.modulus),
    )

    ch = pt4[0]
    af = pallas_mle_fold_fp4(a, ch, ext)
    bf = pallas_mle_fold_fp4(b, ch, ext)
    expected_eval = ext.scalar_interpolate_and_eval(
        [0, 1, 2], [tuple(int(x) for x in d2[k]) for k in range(3)], ch
    )
    actual_fold_sum = tuple(int(x) for x in jnp.mod(jnp.sum(ext.mul(af, bf), axis=0), BABYBEAR.modulus))
    assert expected_eval == actual_fold_sum


def test_interleaved_basefold_fp_and_fp4_forgeries() -> None:
    ext = QuarticExtensionField(BABYBEAR)
    rng = np.random.default_rng(919)
    tensor = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(5, 4)), dtype=jnp.int64)
    st = commit_multilinear(tensor, field=BABYBEAR)

    # 1. Base field F_p opening & rejection
    pt_fp = [13, 27, 45, 99, 1024]
    prf_fp = open_multilinear(st, pt_fp, FiatShamirTranscript("ibf-fp", field=BABYBEAR), num_queries=4, field=BABYBEAR)
    assert prf_fp.evaluation == evaluate_mle(tensor, pt_fp, field=BABYBEAR)
    assert verify_multilinear_opening(st.commitment, prf_fp, FiatShamirTranscript("ibf-fp", field=BABYBEAR), num_queries=4, field=BABYBEAR)

    bad_sc = replace(
        prf_fp,
        sumcheck_round_evals=[
            ((prf_fp.sumcheck_round_evals[0][0] + 1) % BABYBEAR.modulus, prf_fp.sumcheck_round_evals[0][1], prf_fp.sumcheck_round_evals[0][2]),
            *prf_fp.sumcheck_round_evals[1:],
        ],
    )
    assert not verify_multilinear_opening(st.commitment, bad_sc, FiatShamirTranscript("ibf-fp", field=BABYBEAR), num_queries=4, field=BABYBEAR)

    # 2. Quartic F_{p^4} opening & rejection
    pt_fp4 = [tuple(int(x) for x in rng.integers(0, BABYBEAR.modulus, size=(4,))) for _ in range(5)]
    prf_fp4 = open_multilinear(st, pt_fp4, FiatShamirTranscript("ibf-4", field=BABYBEAR), num_queries=4, field=BABYBEAR, ext_field=ext)
    assert prf_fp4.challenge_field == "fp4"
    assert prf_fp4.evaluation == evaluate_mle_fp4(tensor, pt_fp4, ext)
    assert verify_multilinear_opening(st.commitment, prf_fp4, FiatShamirTranscript("ibf-4", field=BABYBEAR), num_queries=4, field=BABYBEAR, ext_field=ext)

    bad_fc = replace(prf_fp4, final_constant=(prf_fp4.final_constant[0] + 1, 0, 0, 0))  # type: ignore[index]
    assert not verify_multilinear_opening(st.commitment, bad_fc, FiatShamirTranscript("ibf-4", field=BABYBEAR), num_queries=4, field=BABYBEAR, ext_field=ext)


def test_zk_blinding_2q_vandermonde_hiding() -> None:
    ext = QuarticExtensionField(BABYBEAR)
    tiny_zeros = jnp.array([0, 0], dtype=jnp.int64)
    st_a = commit_multilinear(tiny_zeros, field=BABYBEAR, zk_seed=111, zk_blinding=True, num_queries=4)
    st_b = commit_multilinear(tiny_zeros, field=BABYBEAR, zk_seed=222, zk_blinding=True, num_queries=4)

    assert st_a.commitment.data_num_vars == 1
    assert st_a.commitment.num_mask_vars == compute_zk_mask_vars(1, 4) == 3
    assert (1 << st_a.commitment.num_vars) - (1 << st_a.commitment.data_num_vars) >= 2 * 4
    assert st_a.commitment.fri_commitment.lde_root != st_b.commitment.fri_commitment.lde_root

    pt = [(77, 88, 99, 101)]
    prf_a = open_multilinear(st_a, pt, FiatShamirTranscript("zkb-a", field=BABYBEAR), num_queries=4, field=BABYBEAR, ext_field=ext)
    assert prf_a.evaluation == (0, 0, 0, 0)
    assert verify_multilinear_opening(st_a.commitment, prf_a, FiatShamirTranscript("zkb-a", field=BABYBEAR), num_queries=4, field=BABYBEAR, ext_field=ext)
    assert not verify_multilinear_opening(st_b.commitment, prf_a, FiatShamirTranscript("zkb-a", field=BABYBEAR), num_queries=4, field=BABYBEAR, ext_field=ext)


def test_column_packed_and_batched_basefold_opening() -> None:
    ext = QuarticExtensionField(BABYBEAR)
    rng = np.random.default_rng(4242)
    t_small = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(4,)), dtype=jnp.int64)   # d=2
    t_med = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(4, 4)), dtype=jnp.int64)  # d=4

    # Pack both into target_num_vars=5 with 2Q blinding (32 slots >= 16 data + 16 masks)
    st_pack = commit_multilinear_packed(
        [t_small, t_med],
        field=BABYBEAR,
        zk_seed=777,
        zk_blinding=True,
        num_queries=4,
        target_num_vars=5,
    )
    assert st_pack.commitment.num_vars == 5

    p2 = [tuple(int(x) for x in rng.integers(0, BABYBEAR.modulus, size=(4,))) for _ in range(2)]
    p4 = [tuple(int(x) for x in rng.integers(0, BABYBEAR.modulus, size=(4,))) for _ in range(4)]
    ev_small = evaluate_mle_fp4(t_small, p2, ext)
    ev_med = evaluate_mle_fp4(t_med, p4, ext)

    entries = [(st_pack, 0, 3), (st_pack, 1, 1)]
    claims = [(0, p2, ev_small), (1, p4, ev_med)]

    b_prf = open_multilinear_batch(
        entries, claims, FiatShamirTranscript("pkb", field=BABYBEAR),
        num_queries=4, field=BABYBEAR, ext_field=ext, zk_seed=888,
    )
    assert verify_multilinear_batch(
        [st_pack.commitment.lde_root],
        [(0, 0, 3), (0, 1, 1)],
        claims,
        b_prf,
        FiatShamirTranscript("pkb", field=BABYBEAR),
        num_queries=4,
        field=BABYBEAR,
        ext_field=ext,
    )

    # Forging one packed leaf value inside Layer 0 must reject
    bad_l0 = list(b_prf.layer0_tree_openings)
    first_op = bad_l0[0][0]
    tampered_lv = list(first_op.leaf_value)
    tampered_lv[0] = (tampered_lv[0] + 1) % BABYBEAR.modulus
    bad_l0[0] = [replace(first_op, leaf_value=tampered_lv)]
    bad_prf = replace(b_prf, layer0_tree_openings=bad_l0)
    assert not verify_multilinear_batch(
        [st_pack.commitment.lde_root],
        [(0, 0, 3), (0, 1, 1)],
        claims,
        bad_prf,
        FiatShamirTranscript("pkb", field=BABYBEAR),
        num_queries=4,
        field=BABYBEAR,
        ext_field=ext,
    )


def test_slice_cols_concat_cols_and_llama_block_full_zk() -> None:
    """Verify zero-sumcheck MHA slice_cols/concat_cols + SwiGLU Llama Decoder Block in full_zk."""

    @zkjax.verifiable(frac_bits=7, table_bits=12, privacy="full_zk")
    def private_llama(params: dict[str, jax.Array], tokens: jax.Array) -> jax.Array:
        return zkjax.nn.llama_block(params, tokens, num_heads=2, causal=True)

    rng = np.random.default_rng(2028)
    d_model, d_ff = 4, 8
    params = {
        "rms1": jnp.ones((d_model,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.25, size=(d_model, d_model)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.25, size=(d_model, d_model)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.25, size=(d_model, d_model)), dtype=jnp.float32),
        "wo": jnp.asarray(rng.normal(0, 0.25, size=(d_model, d_model)), dtype=jnp.float32),
        "rms2": jnp.ones((d_model,), dtype=jnp.float32),
        "w_gate": jnp.asarray(rng.normal(0, 0.25, size=(d_model, d_ff)), dtype=jnp.float32),
        "w_up": jnp.asarray(rng.normal(0, 0.25, size=(d_model, d_ff)), dtype=jnp.float32),
        "w_down": jnp.asarray(rng.normal(0, 0.25, size=(d_ff, d_model)), dtype=jnp.float32),
    }
    tokens = jnp.asarray(rng.normal(0, 0.45, size=(4, d_model)), dtype=jnp.float32)

    zk_out, receipt = private_llama.prove(params, tokens)
    float_out = private_llama(params, tokens)
    assert np.allclose(np.asarray(zk_out), np.asarray(float_out), atol=0.15)

    circuit = receipt.model_commitment.circuit
    ops = {g.op for g in circuit.gates}
    assert "slice_cols" in ops and "concat_cols" in ops

    # slice_cols and concat_cols are virtual zero-sumcheck GKR gates (zero commitments)
    committed = select_committed_wires(circuit)
    for g in circuit.gates:
        if g.op in ("slice_cols", "concat_cols") and g.output not in circuit.output_wires:
            assert g.output not in committed

    report = private_llama.verify(receipt)
    assert report.valid
    assert report.challenge_field == "fp4"
    assert report.batched_pcs is True
    assert report.zk_blinding_enabled is True
    assert report.active_soundness_bits > 100.0
    assert report.num_gates_verified == len(circuit.gates)

    # Binary serialization round-trip + independent verification + corruption rejection
    mc_bytes = receipt.model_commitment.to_bytes()
    rcpt_bytes = receipt.to_bytes()
    assert abs(len(zkjax.serialize_gkr_proof(receipt.gkr_proof)) - report.proof_size_bytes) == 0

    mc_restored = zkjax.ModelCommitment.from_bytes(mc_bytes)
    rcpt_restored = zkjax.ZKReceipt.from_bytes(rcpt_bytes)
    report_restored = zkjax.verify(rcpt_restored, model_commitment=mc_restored)
    assert report_restored.valid
    assert np.allclose(rcpt_restored.dequantized_outputs[0], receipt.dequantized_outputs[0])

    # Corrupted or truncated binary receipt must fail deserialization or verification
    corrupt_bytes = bytearray(rcpt_bytes)
    corrupt_bytes[len(corrupt_bytes) // 2] ^= 0xFF
    try:
        bad_r = zkjax.ZKReceipt.from_bytes(bytes(corrupt_bytes))
        assert not zkjax.verify(bad_r, model_commitment=mc_restored).valid
    except ValueError:
        pass
    with pytest.raises(ValueError):
        zkjax.ZKReceipt.from_bytes(rcpt_bytes[:32])

    # Tampered logit rejected cleanly
    tampered = replace(receipt, dequantized_outputs=[receipt.dequantized_outputs[0] + 0.5])
    assert not private_llama.verify(tampered).valid


def test_batched_fp4_ablation_vs_unbatched() -> None:
    """Confirm v0.3 batched F_{p^4} dramatically compresses proof size vs v0.2 unbatched F_p."""
    rng = np.random.default_rng(77)

    def net(p: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        return zkjax.nn.transformer_block(p, x)

    tf_params = {
        "rms1": jnp.ones((4,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "wo": jnp.asarray(rng.normal(0, 0.25, size=(4, 4)), dtype=jnp.float32),
        "rms2": jnp.ones((4,), dtype=jnp.float32),
        "w1": jnp.asarray(rng.normal(0, 0.25, size=(4, 8)), dtype=jnp.float32),
        "b1": jnp.zeros((8,), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0, 0.25, size=(8, 4)), dtype=jnp.float32),
        "b2": jnp.zeros((4,), dtype=jnp.float32),
    }
    x = jnp.asarray(rng.normal(0, 0.45, size=(4, 4)), dtype=jnp.float32)

    m_unbatched = zkjax.verifiable(
        net, frac_bits=7, table_bits=12, privacy="full_zk",
        challenge_field="fp", batched_pcs=False, zk_blinding=False,
    )
    m_batched = zkjax.verifiable(
        net, frac_bits=7, table_bits=12, privacy="full_zk",
        challenge_field="fp4", batched_pcs=True, zk_blinding=True,
    )

    _, r_unb = m_unbatched.prove(tf_params, x)
    rep_unb = m_unbatched.verify(r_unb)
    _, r_bat = m_batched.prove(tf_params, x)
    rep_bat = m_batched.verify(r_bat)

    assert rep_unb.valid and rep_bat.valid
    assert rep_bat.proof_size_bytes < rep_unb.proof_size_bytes * 0.5
    assert rep_bat.num_pcs_openings < rep_unb.num_pcs_openings
    assert rep_bat.active_soundness_bits > 100.0
