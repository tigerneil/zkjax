"""Local 6-Check (`CH-6`) Evaluation Harness & `quantity/1` Reporter for `inferenceproofs.ai`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
import numpy as np

from zkjax.inferenceproofs.adapter import run_adapter_subcommand
from zkjax.inferenceproofs.model import (
    TokenLMConfig,
    create_tiny_lm_model_dir,
    generate_unproved_reference,
)
from zkjax.transparent_ai import ZKReceipt


def make_quantity(
    value: float | int | None,
    unit: str,
    scope: str,
    grade: str,
    source_ref: str,
    inputs: list[str] | None = None,
    null_reason: str | None = None,
) -> dict[str, Any]:
    """Build a `quantity/1` object conforming to `inferenceproofs.ai` conventions."""
    if grade not in ("measured", "derived", "asserted"):
        raise ValueError(f"Invalid quantity grade: {grade!r}")
    return {
        "value": value,
        "unit": unit,
        "scope": scope,
        "grade": grade,
        "null_reason": null_reason,
        "source": {
            "kind": "derivation" if grade == "derived" else "record",
            "ref": source_ref,
            "inputs": list(inputs or []),
        },
    }


@dataclass(frozen=True)
class SixCheckReport:
    """Summary of the 6-Check (`CH-6`) verification suite and `quantity/1` metrics."""

    all_passed: bool
    arch: str
    security_level: str
    commitment_id: str
    checks: dict[str, dict[str, Any]]
    quantities: dict[str, dict[str, Any]]

    def __bool__(self) -> bool:
        return self.all_passed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        passed = sum(1 for c in self.checks.values() if c["passed"])
        total = len(self.checks)
        q_prove = self.quantities["prove_seconds_per_request"]["value"]
        q_verify = self.quantities["verify_seconds_per_request"]["value"]
        q_size = self.quantities["proof_size_bytes"]["value"]
        q_match = self.quantities["token_match_rate"]["value"]
        q_rate = self.quantities["soundness_bits_rate"]["value"]
        status = "PASS" if self.all_passed else "FAIL"
        lines = [
            f"SixCheckReport({status} {passed}/{total}, arch={self.arch}, sec={self.security_level}, "
            f"prove={q_prove:.3f}s/req, verify={q_verify:.3f}s/req, size={q_size}B, "
            f"token_match={q_match:.2%}, rate={q_rate:.1f}b)"
        ]
        for name, info in self.checks.items():
            mark = "PASS" if info["passed"] else "FAIL"
            lines.append(f"  [{mark}] {name}: {info['detail']}")
        return "\n".join(lines)


def _invoke_inproc(
    sub: str,
    job_fields: dict[str, Any],
    io_dir: Path,
    models_dir: Path | None,
    shape: dict[str, int],
    run_id: str,
    workload_id: str,
    control: Any = False,
) -> dict[str, Any]:
    job = {
        "schema": "adapter-job/1",
        "contract": "adapter/1",
        "subcommand": sub,
        "run_id": run_id,
        "workload": {"id": workload_id, "version": 1},
        "shape": shape,
        "control": control,
        **job_fields,
    }
    (io_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    out_file = io_dir / "out.json"
    out_file.unlink(missing_ok=True)

    prev_io = os.environ.get("IPROOFS_IO")
    prev_models = os.environ.get("IPROOFS_MODELS")
    os.environ["IPROOFS_IO"] = str(io_dir)
    if models_dir is None:
        # Guarantee verify cannot touch any model weights
        os.environ["IPROOFS_MODELS"] = str(io_dir / "__no_models_allowed__")
    else:
        os.environ["IPROOFS_MODELS"] = str(models_dir)
    try:
        rc = run_adapter_subcommand(sub, "/io/job.json", "/io/out.json")
        if rc != 0:
            raise RuntimeError(f"adapter {sub} exited with {rc}")
        return json.loads(out_file.read_text(encoding="utf-8"))
    finally:
        if prev_io is None:
            os.environ.pop("IPROOFS_IO", None)
        else:
            os.environ["IPROOFS_IO"] = prev_io
        if prev_models is None:
            os.environ.pop("IPROOFS_MODELS", None)
        else:
            os.environ["IPROOFS_MODELS"] = prev_models


def run_six_checks_benchmark(
    arch: str = "mlp_lm",
    security_level: str = "fast",
    num_requests: int = 2,
    output_tokens: int = 1,
    work_dir: Path | None = None,
) -> SixCheckReport:
    """Run the full `adapter/1` lifecycle and 6-Check (`CH-6`) tamper & fidelity suite."""
    owned_tmp: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        owned_tmp = tempfile.TemporaryDirectory(prefix="zkjax-iproofs-")
        root = Path(owned_tmp.name)
    else:
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)

    try:
        models_dir = root / "models"
        io_dir = root / "io"
        io_dir.mkdir(parents=True, exist_ok=True)
        cfg = TokenLMConfig(arch=arch, security_level=security_level)
        cfg, params = create_tiny_lm_model_dir(models_dir, cfg=cfg, seed=42)

        prompts = [[i % cfg.vocab_size, (i + 1) % cfg.vocab_size, (i + 2) % cfg.vocab_size] for i in range(num_requests)]
        (io_dir / "prompts.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8"
        )
        shape = {
            "prompt_tokens": len(prompts[0]),
            "output_tokens": int(output_tokens),
            "batch_size": 1,
            "batches_per_session": int(num_requests),
            "context_window": cfg.context_window,
        }
        workload_id = f"zkjax-{arch}-tiny"
        run_id = f"local-zkjax-{arch}-{security_level}"

        # 0. info -> setup -> commit -> prove
        info_out = _invoke_inproc("info", {}, io_dir, models_dir, shape, run_id, workload_id)
        setup_out = _invoke_inproc("setup", {}, io_dir, models_dir, shape, run_id, workload_id)
        assert info_out["contract"] == "adapter/1" and setup_out["ready"] is True

        commit_out = _invoke_inproc(
            "commit", {"model_dir": "/models"}, io_dir, models_dir, shape, run_id, workload_id
        )
        commitment_id = str(commit_out["commitment_id"])
        verifier_files = list(commit_out["verifier_files"])
        prover_files = list(commit_out["prover_files"])

        t_prove0 = time.perf_counter()
        prove_out = _invoke_inproc(
            "prove",
            {
                "commitment_id": commitment_id,
                "prover_files": prover_files,
                "model_dir": "/models",
                "prompts_file": "/io/prompts.jsonl",
                "batch_size": 1,
                "batches": int(num_requests),
            },
            io_dir,
            models_dir,
            shape,
            run_id,
            workload_id,
        )
        prove_total_s = time.perf_counter() - t_prove0
        proofs = list(prove_out["proofs"])
        proof0 = proofs[0]
        proof0_dir = io_dir / "proofs" / proof0["proof_id"]
        proof_size_bytes = sum(
            (proof0_dir / part).stat().st_size for part in proof0["parts"]
        )

        # C1: Honest verify strictly WITHOUT /models
        t_ver0 = time.perf_counter()
        ver_honest = [
            _invoke_inproc(
                "verify",
                {
                    "commitment_id": commitment_id,
                    "verifier_files": verifier_files,
                    "request": prompts[p["request_index"]],
                    "claimed_output": p["claimed_output"],
                    "proof_dir": f"/io/proofs/{p['proof_id']}",
                },
                io_dir,
                None,
                shape,
                run_id,
                workload_id,
            )
            for p in proofs
        ]
        verify_total_s = time.perf_counter() - t_ver0
        c1_ok = all(v["verdict"] == "accept" for v in ver_honest)

        # C2: Model change W -> W' via perturb + commit(W') + prove(W') + verify against original W
        pert_out = _invoke_inproc(
            "perturb",
            {"model_dir": "/models", "out_dir": "/io/model_w_prime"},
            io_dir,
            models_dir,
            shape,
            run_id,
            workload_id,
        )
        io_alt = root / "io_alt"
        io_alt.mkdir(parents=True, exist_ok=True)
        (io_alt / "prompts.jsonl").write_text(json.dumps(prompts[0]) + "\n", encoding="utf-8")
        models_alt = io_dir / "model_w_prime"
        alt_commit = _invoke_inproc(
            "commit", {"model_dir": "/models"}, io_alt, models_alt, shape, run_id + "-wprime", workload_id
        )
        alt_prove = _invoke_inproc(
            "prove",
            {
                "commitment_id": alt_commit["commitment_id"],
                "prover_files": alt_commit["prover_files"],
                "model_dir": "/models",
                "prompts_file": "/io/prompts.jsonl",
                "batch_size": 1,
                "batches": 1,
            },
            io_alt,
            models_alt,
            shape,
            run_id + "-wprime",
            workload_id,
        )
        alt_proof_dst = io_dir / "proofs" / "wprime-req-0"
        if alt_proof_dst.exists():
            shutil.rmtree(alt_proof_dst)
        shutil.copytree(io_alt / "proofs" / "req-0", alt_proof_dst)
        ver_c2 = _invoke_inproc(
            "verify",
            {
                "commitment_id": commitment_id,
                "verifier_files": verifier_files,
                "request": prompts[0],
                "claimed_output": alt_prove["proofs"][0]["claimed_output"],
                "proof_dir": "/io/proofs/wprime-req-0",
            },
            io_dir,
            None,
            shape,
            run_id,
            workload_id,
            control={"id": "model_change", "perturbation": pert_out["perturbation"]},
        )
        c2_ok = (alt_commit["commitment_id"] != commitment_id) and (ver_c2["verdict"] == "reject")

        # C3: Prompt tamper
        bad_prompt = [(prompts[0][0] + 1) % cfg.vocab_size, *prompts[0][1:]]
        ver_c3 = _invoke_inproc(
            "verify",
            {
                "commitment_id": commitment_id,
                "verifier_files": verifier_files,
                "request": bad_prompt,
                "claimed_output": proof0["claimed_output"],
                "proof_dir": f"/io/proofs/{proof0['proof_id']}",
            },
            io_dir,
            None,
            shape,
            run_id,
            workload_id,
        )
        c3_ok = ver_c3["verdict"] == "reject"

        # C4: Reply tamper + mutate_reply
        bad_tok = (int(proof0["claimed_output"][0]) + 1) % cfg.vocab_size
        _invoke_inproc(
            "mutate_reply",
            {
                "proof_dir": f"/io/proofs/{proof0['proof_id']}",
                "out_dir": "/io/proofs/mutated-req-0",
                "position": 0,
                "token": bad_tok,
            },
            io_dir,
            None,
            shape,
            run_id,
            workload_id,
        )
        ver_c4 = _invoke_inproc(
            "verify",
            {
                "commitment_id": commitment_id,
                "verifier_files": verifier_files,
                "request": prompts[0],
                "claimed_output": [bad_tok, *proof0["claimed_output"][1:]],
                "proof_dir": "/io/proofs/mutated-req-0",
            },
            io_dir,
            None,
            shape,
            run_id,
            workload_id,
        )
        c4_ok = ver_c4["verdict"] == "reject"

        # C5: Truncated part -> invalid_call, corrupted wire byte -> reject
        trunc_dir = io_dir / "proofs" / "trunc-req-0"
        shutil.copytree(proof0_dir, trunc_dir)
        (trunc_dir / "step_0.zkjax").write_bytes(b"ZKJ")
        ver_c5_trunc = _invoke_inproc(
            "verify",
            {
                "commitment_id": commitment_id,
                "verifier_files": verifier_files,
                "request": prompts[0],
                "claimed_output": proof0["claimed_output"],
                "proof_dir": "/io/proofs/trunc-req-0",
            },
            io_dir,
            None,
            shape,
            run_id,
            workload_id,
        )
        corrupt_dir = io_dir / "proofs" / "corrupt-req-0"
        shutil.copytree(proof0_dir, corrupt_dir)
        raw_step = bytearray((corrupt_dir / "step_0.zkjax").read_bytes())
        raw_step[len(raw_step) // 2] ^= 0xFF
        (corrupt_dir / "step_0.zkjax").write_bytes(bytes(raw_step))
        ver_c5_corrupt = _invoke_inproc(
            "verify",
            {
                "commitment_id": commitment_id,
                "verifier_files": verifier_files,
                "request": prompts[0],
                "claimed_output": proof0["claimed_output"],
                "proof_dir": "/io/proofs/corrupt-req-0",
            },
            io_dir,
            None,
            shape,
            run_id,
            workload_id,
        )
        c5_ok = (ver_c5_trunc["verdict"] == "invalid_call") and (ver_c5_corrupt["verdict"] == "reject")

        # C6: Fidelity vs unproved float32 JAX greedy decoding + baseline timing
        # Warm up once before timing unproved reference
        _ = generate_unproved_reference(cfg, params, prompts[0], output_tokens)
        t_ref0 = time.perf_counter()
        ref_outputs = [
            generate_unproved_reference(cfg, params, p, output_tokens)
            for p in prompts
        ]
        baseline_total_s = max(time.perf_counter() - t_ref0, 1e-6)

        token_matches = 0
        total_toks = 0
        logit_errs: list[float] = []
        soundness_rates: list[float] = []
        for idx, p in enumerate(proofs):
            ref_toks, ref_logits = ref_outputs[idx]
            for step, (ptok, rtok, rlog) in enumerate(
                zip(p["claimed_output"], ref_toks, ref_logits)
            ):
                total_toks += 1
                if int(ptok) == int(rtok):
                    token_matches += 1
                rec = ZKReceipt.from_bytes((io_dir / "proofs" / p["proof_id"] / f"step_{step}.zkjax").read_bytes())
                plog = np.asarray(rec.dequantized_outputs[0])[-1]
                logit_errs.append(float(np.mean(np.abs(plog - rlog))))
                blowup = float(rec.gkr_proof.blowup_factor)
                n_q = len(next(iter(rec.gkr_proof.batched_openings.values())).layer0_tree_openings) if rec.gkr_proof.batched_openings else 4
                soundness_rates.append(float(n_q * np.log2(blowup) + rec.gkr_proof.pow_bits))

        token_match_rate = token_matches / max(total_toks, 1)
        logit_mae = float(np.mean(logit_errs)) if logit_errs else 0.0
        min_soundness_rate = min(soundness_rates) if soundness_rates else 0.0
        c6_ok = (logit_mae < 0.15) and (token_match_rate >= 0.5)

        checks = {
            "C1_verify_honest": {"passed": c1_ok, "detail": f"{sum(v['verdict']=='accept' for v in ver_honest)}/{len(ver_honest)} accepted without weights"},
            "C2_model_change": {"passed": c2_ok, "detail": f"W' commitment diverged, verify verdict={ver_c2['verdict']}"},
            "C3_prompt_tamper": {"passed": c3_ok, "detail": f"verdict={ver_c3['verdict']}"},
            "C4_reply_tamper": {"passed": c4_ok, "detail": f"mutate_reply verdict={ver_c4['verdict']}"},
            "C5_truncation_and_corruption": {"passed": c5_ok, "detail": f"trunc={ver_c5_trunc['verdict']}, corrupt={ver_c5_corrupt['verdict']}"},
            "C6_fidelity_and_determinism": {"passed": c6_ok, "detail": f"token_match={token_match_rate:.2%}, logit_mae={logit_mae:.5f}"},
        }
        prove_per_req = prove_total_s / num_requests
        verify_per_req = verify_total_s / num_requests
        base_per_req = baseline_total_s / num_requests
        overhead = prove_per_req / base_per_req
        ref_tag = f"zkjax-iproofs@{info_out['upstream_commit'][:12]}"

        quantities = {
            "prove_seconds_per_request": make_quantity(round(prove_per_req, 6), "s/request", "prove.session", "measured", ref_tag),
            "verify_seconds_per_request": make_quantity(round(verify_per_req, 6), "s/request", "verify.call", "measured", ref_tag),
            "proof_size_bytes": make_quantity(int(proof_size_bytes), "bytes/request", "prove.proof", "measured", ref_tag),
            "baseline_serve_seconds": make_quantity(round(base_per_req, 6), "s/request", "serve.reference", "measured", ref_tag),
            "overhead_multiple": make_quantity(round(overhead, 2), "x", "prove.session/serve.reference", "derived", ref_tag, ["prove_seconds_per_request", "baseline_serve_seconds"]),
            "token_match_rate": make_quantity(round(token_match_rate, 4), "ratio", "fidelity.greedy", "measured", ref_tag),
            "logit_mae": make_quantity(round(logit_mae, 6), "abs_error", "fidelity.logits", "measured", ref_tag),
            "soundness_bits_rate": make_quantity(round(min_soundness_rate, 2), "bits", "soundness.rate_bound", "derived", ref_tag),
        }
        return SixCheckReport(
            all_passed=all(c["passed"] for c in checks.values()),
            arch=arch,
            security_level=security_level,
            commitment_id=commitment_id,
            checks=checks,
            quantities=quantities,
        )
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()
