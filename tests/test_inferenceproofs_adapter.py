"""End-to-end tests for Lucid Computing `inferenceproofs.ai` (`adapter/1`) integration."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from zkjax.inferenceproofs import (
    TokenLMConfig,
    create_tiny_lm_model_dir,
    run_six_checks_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "inferenceproofs" / "systems" / "zkjax"
ENTRYPOINT = BUNDLE_DIR / "entrypoint"
SHAPE = {
    "prompt_tokens": 3,
    "output_tokens": 2,
    "batch_size": 1,
    "batches_per_session": 2,
    "context_window": 4,
}


def _run_entrypoint(
    io_dir: Path,
    models_dir: Path | None,
    sub: str,
    job_fields: dict,
    control: object = False,
) -> tuple[int, dict]:
    job = {
        "schema": "adapter-job/1",
        "contract": "adapter/1",
        "subcommand": sub,
        "run_id": "2026-12-22-zkjax-test-1",
        "workload": {"id": "zkjax-mlp-lm-tiny", "version": 1},
        "shape": SHAPE,
        "control": control,
        **job_fields,
    }
    (io_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    out_path = io_dir / "out.json"
    out_path.unlink(missing_ok=True)
    env = {
        **os.environ,
        "IPROOFS_IO": str(io_dir),
        "IPROOFS_MODELS": str(models_dir if models_dir is not None else (io_dir / "__missing_models__")),
    }
    done = subprocess.run(
        [sys.executable, str(ENTRYPOINT), sub, "/io/job.json", "/io/out.json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    return done.returncode, out


def test_adapter_entrypoint_full_lifecycle_and_tamper_controls(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    io_dir = tmp_path / "io"
    io_dir.mkdir()
    create_tiny_lm_model_dir(models_dir, TokenLMConfig(arch="mlp_lm"), seed=7)
    prompts = [[0, 1, 2], [2, 3, 4]]
    (io_dir / "prompts.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8"
    )

    # info -> setup -> commit -> commit(setup_state reuse)
    rc, info = _run_entrypoint(io_dir, models_dir, "info", {})
    assert rc == 0
    assert info["schema"] == "adapter-out/1"
    assert info["contract"] == "adapter/1"
    assert info["system"] == "zkjax"
    assert "perturb" in info["optional_subcommands"]
    assert "mutate_reply" in info["optional_subcommands"]
    assert str(info["mutate_reply_digest"]).startswith("sha256:")

    rc, setup = _run_entrypoint(io_dir, models_dir, "setup", {})
    assert rc == 0 and setup["ready"] is True

    rc, committed = _run_entrypoint(io_dir, models_dir, "commit", {"model_dir": "/models"})
    assert rc == 0
    cid = str(committed["commitment_id"])
    vfiles = list(committed["verifier_files"])
    pfiles = list(committed["prover_files"])
    assert vfiles == ["/io/state/model.comm"]

    rc, reused = _run_entrypoint(
        io_dir,
        models_dir,
        "commit",
        {"model_dir": "/models", "setup_state": {"commitment_id": cid}},
    )
    assert rc == 0 and reused["commitment_id"] == cid

    # prove
    rc, proved = _run_entrypoint(
        io_dir,
        models_dir,
        "prove",
        {
            "commitment_id": cid,
            "prover_files": pfiles,
            "model_dir": "/models",
            "prompts_file": "/io/prompts.jsonl",
            "batch_size": 1,
            "batches": 2,
        },
    )
    assert rc == 0
    proof0 = proved["proofs"][0]
    assert len(proof0["claimed_output"]) == 2
    assert (io_dir / "marks" / "generation.start").is_file()
    assert (io_dir / "marks" / "generation.end").is_file()
    assert (io_dir / "binding.json").is_file()

    # verify strictly WITHOUT /models
    rc, ver_ok = _run_entrypoint(
        io_dir,
        None,
        "verify",
        {
            "commitment_id": cid,
            "verifier_files": vfiles,
            "request": prompts[0],
            "claimed_output": proof0["claimed_output"],
            "proof_dir": f"/io/proofs/{proof0['proof_id']}",
        },
    )
    assert rc == 0
    assert (ver_ok["verdict"], ver_ok["raw_exit_code"]) == ("accept", 0)

    # perturb W -> W' -> commit(W') differs & verify rejects W' proof against W
    rc, pert = _run_entrypoint(
        io_dir, models_dir, "perturb", {"model_dir": "/models", "out_dir": "/io/w_prime"}
    )
    assert rc == 0
    assert pert["perturbation"]["digest_w"] != pert["perturbation"]["digest_w_prime"]

    io_alt = tmp_path / "io_alt"
    io_alt.mkdir()
    (io_alt / "prompts.jsonl").write_text(json.dumps(prompts[0]) + "\n", encoding="utf-8")
    rc, alt_c = _run_entrypoint(io_alt, io_dir / "w_prime", "commit", {"model_dir": "/models"})
    assert rc == 0 and alt_c["commitment_id"] != cid
    rc, alt_p = _run_entrypoint(
        io_alt,
        io_dir / "w_prime",
        "prove",
        {
            "commitment_id": alt_c["commitment_id"],
            "prover_files": alt_c["prover_files"],
            "model_dir": "/models",
            "prompts_file": "/io/prompts.jsonl",
            "batch_size": 1,
            "batches": 1,
        },
    )
    assert rc == 0
    shutil.copytree(io_alt / "proofs" / "req-0", io_dir / "proofs" / "wprime-req-0")
    rc, ver_wp = _run_entrypoint(
        io_dir,
        None,
        "verify",
        {
            "commitment_id": cid,
            "verifier_files": vfiles,
            "request": prompts[0],
            "claimed_output": alt_p["proofs"][0]["claimed_output"],
            "proof_dir": "/io/proofs/wprime-req-0",
        },
        control={"id": "model_change", "perturbation": pert["perturbation"]},
    )
    assert rc == 0 and ver_wp["verdict"] == "reject"

    # Prompt tamper -> reject
    rc, ver_pt = _run_entrypoint(
        io_dir,
        None,
        "verify",
        {
            "commitment_id": cid,
            "verifier_files": vfiles,
            "request": [7, 1, 2],
            "claimed_output": proof0["claimed_output"],
            "proof_dir": f"/io/proofs/{proof0['proof_id']}",
        },
    )
    assert rc == 0 and ver_pt["verdict"] == "reject"

    # mutate_reply -> reject
    bad_tok = (int(proof0["claimed_output"][0]) + 1) % 8
    rc, mut = _run_entrypoint(
        io_dir,
        None,
        "mutate_reply",
        {
            "proof_dir": f"/io/proofs/{proof0['proof_id']}",
            "out_dir": "/io/proofs/mutated-0",
            "position": 0,
            "token": bad_tok,
        },
    )
    assert rc == 0 and mut["mutated"]["parts"] == ["manifest.json"]
    rc, ver_mr = _run_entrypoint(
        io_dir,
        None,
        "verify",
        {
            "commitment_id": cid,
            "verifier_files": vfiles,
            "request": prompts[0],
            "claimed_output": [bad_tok, proof0["claimed_output"][1]],
            "proof_dir": "/io/proofs/mutated-0",
        },
    )
    assert rc == 0 and ver_mr["verdict"] == "reject"

    # Truncated proof -> invalid_call, corrupted wire byte -> reject
    trunc_dir = io_dir / "proofs" / "trunc-0"
    shutil.copytree(io_dir / "proofs" / proof0["proof_id"], trunc_dir)
    (trunc_dir / "step_0.zkjax").write_bytes(b"SHORT")
    rc, ver_tr = _run_entrypoint(
        io_dir,
        None,
        "verify",
        {
            "commitment_id": cid,
            "verifier_files": vfiles,
            "request": prompts[0],
            "claimed_output": proof0["claimed_output"],
            "proof_dir": "/io/proofs/trunc-0",
        },
    )
    assert rc == 0 and (ver_tr["verdict"], ver_tr["raw_exit_code"]) == ("invalid_call", 2)

    corrupt_dir = io_dir / "proofs" / "corrupt-0"
    shutil.copytree(io_dir / "proofs" / proof0["proof_id"], corrupt_dir)
    buf = bytearray((corrupt_dir / "step_0.zkjax").read_bytes())
    buf[len(buf) // 2] ^= 0x55
    (corrupt_dir / "step_0.zkjax").write_bytes(bytes(buf))
    rc, ver_cr = _run_entrypoint(
        io_dir,
        None,
        "verify",
        {
            "commitment_id": cid,
            "verifier_files": vfiles,
            "request": prompts[0],
            "claimed_output": proof0["claimed_output"],
            "proof_dir": "/io/proofs/corrupt-0",
        },
    )
    assert rc == 0 and (ver_cr["verdict"], ver_cr["raw_exit_code"]) == ("reject", 1)


def test_six_checks_harness_mlp_and_llama3() -> None:
    rep_mlp = run_six_checks_benchmark(arch="mlp_lm", output_tokens=2, num_requests=2)
    assert rep_mlp.all_passed is True, rep_mlp.summary()
    for q in rep_mlp.quantities.values():
        assert isinstance(q["value"], (int, float)) and math.isfinite(float(q["value"]))
        assert q["grade"] in ("measured", "derived", "asserted")
        assert "source" in q and "unit" in q and "scope" in q

    rep_l3 = run_six_checks_benchmark(arch="llama3_lm", output_tokens=1, num_requests=1)
    assert rep_l3.all_passed is True, rep_l3.summary()
    assert rep_l3.quantities["proof_size_bytes"]["value"] > 0


def test_cli_iproofs_check_and_bundle_manifests() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "zkjax.cli", "iproofs", "check", "--arch", "mlp_lm", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["all_passed"] is True
    assert len(payload["checks"]) == 6

    for fname in ("entrypoint", "mutate_reply.py", "system.yaml", "claim.yaml", "properties.yaml", "Dockerfile", "README.md"):
        assert (BUNDLE_DIR / fname).is_file(), f"Missing bundle file {fname}"

    sys_txt = (BUNDLE_DIR / "system.yaml").read_text(encoding="utf-8")
    for token in ('schema: "system/1"', 'contract: "adapter/1"', 'name: "zkjax"', "be0d39d88df99359f8f2cc1dc247941c8638b6be"):
        assert token in sys_txt

    claim_txt = (BUNDLE_DIR / "claim.yaml").read_text(encoding="utf-8")
    for token in ('schema: "claim/1"', 'trusted_setup: "none"', "weights", "prompt", "reply_logits", "greedy_argmax"):
        assert token in claim_txt

    props_txt = (BUNDLE_DIR / "properties.yaml").read_text(encoding="utf-8")
    for token in ('schema: "properties/2"', "verify_without_weights", "hides_weights", "no_trusted_party"):
        assert token in props_txt
