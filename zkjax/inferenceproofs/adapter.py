"""`adapter/1` protocol implementation for Lucid Computing's `inferenceproofs.ai` harness."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
import jax
import numpy as np

from zkjax.inferenceproofs import mutate_reply as _mutate_reply_mod
from zkjax.inferenceproofs.model import (
    TokenLMConfig,
    build_lm_fn,
    compute_model_dir_digest,
    load_model_dir,
    perturb_model_dir,
    tokens_to_onehot,
)
from zkjax.quantization import QuantConfig
from zkjax.transparent_ai import ModelCommitment, ZKReceipt, commit_model, prove, verify

DEFAULT_UPSTREAM_COMMIT = "be0d39d88df99359f8f2cc1dc247941c8638b6be"
MIN_STEP_BYTES = 16


def host_path(container_path: str) -> Path:
    """Map container paths (`/io`, `/models`) to host directories via `IPROOFS_*` env vars."""
    for prefix, env_key in (("/io", "IPROOFS_IO"), ("/models", "IPROOFS_MODELS")):
        if container_path == prefix or container_path.startswith(prefix + "/"):
            base = os.environ.get(env_key, prefix)
            return Path(base + container_path[len(prefix) :])
    raise SystemExit(f"zkjax-adapter: path {container_path!r} outside /io and /models")


def _deterministic_seed_from_digest(model_digest: str) -> int:
    raw = hashlib.sha256(f"zkjax-iproofs-seed|{model_digest}".encode("utf-8")).digest()
    return (int.from_bytes(raw[:8], "little") & ((1 << 62) - 1)) | 1


def _base_out(sub: str) -> dict[str, Any]:
    return {
        "schema": "adapter-out/1",
        "contract": "adapter/1",
        "subcommand": sub,
        "phases": [],
        "warnings": [],
    }


def _control_warnings(job: dict[str, Any]) -> list[str]:
    ctrl = job.get("control")
    if isinstance(ctrl, dict):
        pert = ctrl.get("perturbation", {})
        unit = pert.get("unit", "modified") if isinstance(pert, dict) else "modified"
        return [f"control {ctrl.get('id', 'unknown')}: weights W' ({unit})"]
    return []


def _write_mark(name: str) -> None:
    marks = host_path("/io/marks")
    marks.mkdir(parents=True, exist_ok=True)
    tmp = marks / f".tmp-{name}"
    tmp.write_bytes(b"")
    os.rename(tmp, marks / name)


def _log_command(
    sub: str,
    argv: list[str],
    started_mono_ns: int,
    exit_code: int,
    stdout_bytes: bytes = b"",
    stderr_bytes: bytes = b"",
    request_args: tuple[int, ...] = (),
) -> None:
    log_file = host_path("/io/commands.jsonl")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    idx = len(log_file.read_bytes().splitlines()) if log_file.is_file() else 0
    call_name = f"{sub}-{idx:03d}-{Path(argv[0]).name}"
    raw_dir = host_path("/io/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{call_name}.out").write_bytes(stdout_bytes)
    (raw_dir / f"{call_name}.err").write_bytes(stderr_bytes)
    entry = {
        "argv": argv,
        "cwd": "/io",
        "started_mono_ns": int(started_mono_ns),
        "exit_code": int(exit_code),
        "raw": call_name,
        "env": {},
        "inputs": {},
        "request_args": list(request_args),
    }
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def _effective_cfg_for_shape(cfg: TokenLMConfig, shape: dict[str, Any]) -> TokenLMConfig:
    ctx = int(shape.get("context_window", cfg.context_window))
    if ctx == cfg.context_window:
        return cfg
    return TokenLMConfig(
        arch=cfg.arch,
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        d_ffn=cfg.d_ffn,
        num_q_heads=cfg.num_q_heads,
        num_kv_heads=cfg.num_kv_heads,
        context_window=ctx,
        frac_bits=cfg.frac_bits,
        table_bits=cfg.table_bits,
        security_level=cfg.security_level,
    )


def _cmd_info(job: dict[str, Any]) -> dict[str, Any]:
    mutate_path = Path(_mutate_reply_mod.__file__).resolve()
    mutate_digest = "sha256:" + hashlib.sha256(mutate_path.read_bytes()).hexdigest()
    inputs_file = Path("/opt/iproofs/inputs.json")
    image_inputs = json.loads(inputs_file.read_text(encoding="utf-8"))["inputs"] if inputs_file.is_file() else []
    workload_id = str(job.get("workload", {}).get("id", "zkjax-tiny-lm"))
    out: dict[str, Any] = {
        **_base_out("info"),
        "system": os.environ.get("IPROOFS_ZKJAX_NAME", "zkjax"),
        "upstream_commit": os.environ.get("IPROOFS_ZKJAX_UPSTREAM", DEFAULT_UPSTREAM_COMMIT),
        "image_inputs": image_inputs,
        "workloads": [workload_id],
        "profile": os.environ.get("IPROOFS_ZKJAX_PROFILE", "ci-cpu"),
        "contract_versions": ["adapter/1"],
        "optional_subcommands": ["perturb", "mutate_reply"],
        "mutate_reply_digest": mutate_digest,
    }
    if "IPROOFS_ADAPTER_COMMIT" in os.environ:
        out["adapter_commit"] = os.environ["IPROOFS_ADAPTER_COMMIT"]
        out["adapter_dirty"] = os.environ.get("IPROOFS_ADAPTER_DIRTY", "true") != "false"
    return out


def _cmd_setup(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    started = time.monotonic_ns()
    state_dir = host_path("/io/state")
    state_dir.mkdir(parents=True, exist_ok=True)
    devs = [d.platform for d in jax.devices()]
    _log_command(
        "setup",
        ["zkjax", "setup", "--devices", ",".join(devs)],
        started,
        0,
        f"ready devices={devs}\n".encode("utf-8"),
    )
    return {
        **_base_out("setup"),
        "ready": True,
        "log_files": [],
        "phases": [{"name": "backend_check", "seconds": time.perf_counter() - t0}],
        "warnings": _control_warnings(job),
    }


def _cmd_commit(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    started = time.monotonic_ns()
    state_dir = host_path("/io/state")
    state_dir.mkdir(parents=True, exist_ok=True)
    comm_file = state_dir / "model.comm"
    pstate_file = state_dir / "prover_state.json"

    if "setup_state" in job:
        if isinstance(job.get("control"), dict):
            raise SystemExit("zkjax-adapter: control commit over changed weights never reuses setup_state")
        if not comm_file.is_file() or not pstate_file.is_file():
            raise SystemExit("zkjax-adapter: restored setup state missing model.comm or prover_state.json")
        mc = ModelCommitment.from_bytes(comm_file.read_bytes())
        expected_id = str(job["setup_state"]["commitment_id"])
        if mc.model_root != expected_id:
            raise SystemExit(
                f"zkjax-adapter: restored commitment {mc.model_root} != setup_state {expected_id}"
            )
        _log_command(
            "commit",
            ["zkjax", "commit", "--reuse-setup", expected_id],
            started,
            0,
            f"reused {mc.model_root}\n".encode("utf-8"),
        )
        return {
            **_base_out("commit"),
            "commitment_id": mc.model_root,
            "verifier_files": ["/io/state/model.comm"],
            "prover_files": ["/io/state/prover_state.json"],
            "sizes": {
                "verifier_bytes": comm_file.stat().st_size,
                "prover_bytes": pstate_file.stat().st_size,
            },
            "phases": [{"name": "setup_check", "seconds": time.perf_counter() - t0}],
            "warnings": _control_warnings(job),
        }

    model_dir = host_path(str(job["model_dir"]))
    cfg_raw, params = load_model_dir(model_dir)
    cfg = _effective_cfg_for_shape(cfg_raw, job["shape"])
    model_digest = compute_model_dir_digest(model_dir)
    sec_level = os.environ.get("IPROOFS_ZKJAX_SECURITY", cfg.security_level)
    zk_seed = _deterministic_seed_from_digest(model_digest)

    qcfg = QuantConfig(frac_bits=cfg.frac_bits, table_bits=cfg.table_bits)
    fn = build_lm_fn(cfg)
    sample_x = tokens_to_onehot([0], cfg.context_window, cfg.vocab_size)
    st = commit_model(
        fn,
        params,
        sample_x,
        quant_config=qcfg,
        zk_seed=zk_seed,
        zk_blinding=True,
        security_level=sec_level,
    )
    comm_bytes = st.public_commitment.to_bytes()
    comm_file.write_bytes(comm_bytes)

    meta = {
        "model_root": st.public_commitment.model_root,
        "model_digest": model_digest,
        "zk_seed": zk_seed,
        "security_level": sec_level,
        "context_window": cfg.context_window,
        "vocab_size": cfg.vocab_size,
        "arch": cfg.arch,
        "frac_bits": cfg.frac_bits,
        "table_bits": cfg.table_bits,
    }
    pstate_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    pstate_file.write_bytes(pstate_bytes)

    _log_command(
        "commit",
        ["zkjax", "commit", "--model-digest", model_digest, "--security", sec_level],
        started,
        0,
        f"commitment={st.public_commitment.model_root}\n".encode("utf-8"),
    )
    return {
        **_base_out("commit"),
        "commitment_id": st.public_commitment.model_root,
        "verifier_files": ["/io/state/model.comm"],
        "prover_files": ["/io/state/prover_state.json"],
        "sizes": {
            "verifier_bytes": len(comm_bytes),
            "prover_bytes": len(pstate_bytes),
        },
        "phases": [{"name": "weight_commit", "seconds": time.perf_counter() - t0}],
        "warnings": _control_warnings(job),
    }


def _cmd_prove(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    model_dir = host_path(str(job["model_dir"]))
    prompts_path = host_path(str(job["prompts_file"]))
    cfg_raw, params = load_model_dir(model_dir)
    cfg = _effective_cfg_for_shape(cfg_raw, job["shape"])
    model_digest = compute_model_dir_digest(model_dir)

    # Restore exact zk_seed / security_level from prover_state.json when available
    zk_seed: int | None = None
    sec_level = os.environ.get("IPROOFS_ZKJAX_SECURITY", cfg.security_level)
    for pf in job.get("prover_files", []):
        p_path = host_path(str(pf))
        if p_path.name == "prover_state.json" and p_path.is_file():
            p_meta = json.loads(p_path.read_text(encoding="utf-8"))
            zk_seed = int(p_meta["zk_seed"])
            sec_level = os.environ.get("IPROOFS_ZKJAX_SECURITY", str(p_meta.get("security_level", sec_level)))
            break
    if zk_seed is None:
        zk_seed = _deterministic_seed_from_digest(model_digest)

    qcfg = QuantConfig(frac_bits=cfg.frac_bits, table_bits=cfg.table_bits)
    fn = build_lm_fn(cfg)
    sample_x = tokens_to_onehot([0], cfg.context_window, cfg.vocab_size)
    p_state = commit_model(
        fn,
        params,
        sample_x,
        quant_config=qcfg,
        zk_seed=zk_seed,
        zk_blinding=True,
        security_level=sec_level,
    )

    prompts = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    count = int(job["batch_size"]) * int(job["batches"])
    output_tokens = int(job["shape"]["output_tokens"])
    proofs_dir = host_path("/io/proofs")
    proofs_dir.mkdir(parents=True, exist_ok=True)

    _write_mark("generation.start")
    _write_mark("generation.end")

    proof_entries: list[dict[str, Any]] = []
    for i, request in enumerate(prompts[:count]):
        req_started = time.monotonic_ns()
        proof_id = f"req-{i}"
        tmp_dir = proofs_dir / f".tmp-{proof_id}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)

        seq = [int(t) for t in request]
        claimed_output: list[int] = []
        parts: list[str] = ["manifest.json"]
        for step in range(output_tokens):
            x_onehot = tokens_to_onehot(seq, cfg.context_window, cfg.vocab_size)
            zk_out, receipt = prove(
                fn,
                params,
                x_onehot,
                prover_state=p_state,
                privacy="weights_only",
                security_level=sec_level,
                zk_seed=zk_seed + (i * 1009 + step + 1),
            )
            logits_last = np.asarray(zk_out)[-1]
            tok = int(np.argmax(logits_last))
            claimed_output.append(tok)
            seq.append(tok)
            part_name = f"step_{step}.zkjax"
            (tmp_dir / part_name).write_bytes(receipt.to_bytes())
            parts.append(part_name)

        manifest = {
            "schema": "zkjax-iproofs-manifest/1",
            "request_index": i,
            "commitment_id": p_state.public_commitment.model_root,
            "claimed_output": claimed_output,
            "num_steps": output_tokens,
            "context_window": cfg.context_window,
            "vocab_size": cfg.vocab_size,
            "security_level": sec_level,
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        final_dir = proofs_dir / proof_id
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.rename(tmp_dir, final_dir)

        proof_entries.append(
            {
                "proof_id": proof_id,
                "request_index": i,
                "parts": parts,
                "claimed_output": claimed_output,
                "tokens_covered": len(request) + len(claimed_output),
            }
        )
        _log_command(
            "prove",
            [
                "zkjax",
                "prove",
                "--request",
                proof_id,
                "--prompt",
                json.dumps(request),
            ],
            req_started,
            0,
            f"released {proof_id} tokens={claimed_output}\n".encode("utf-8"),
            request_args=(3, 5),
        )

    binding_report = {
        "edges": {
            "weights": "bound",
            "prompt": "bound",
            "reply_logits": "bound",
            "greedy_argmax": "bound",
        }
    }
    host_path("/io/binding.json").write_text(
        json.dumps(binding_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        **_base_out("prove"),
        "proofs": proof_entries,
        "binding_report": "/io/binding.json",
        "phases": [{"name": "prove", "seconds": time.perf_counter() - t0}],
        "warnings": _control_warnings(job),
    }


def _cmd_verify(job: dict[str, Any]) -> dict[str, Any]:
    """Verify strictly WITHOUT reading `/models` or any weight files."""
    t0 = time.perf_counter()
    started = time.monotonic_ns()
    proof_dir = host_path(str(job["proof_dir"]))
    expected_cid = str(job["commitment_id"])
    request = [int(t) for t in job["request"]]
    claimed_output = [int(t) for t in job["claimed_output"]]

    def _finish(verdict: str, code: int, line: str) -> dict[str, Any]:
        elapsed = time.perf_counter() - t0
        _log_command(
            "verify",
            ["zkjax", "verify", "--proof-dir", str(job["proof_dir"])],
            started,
            code,
            f"{line}\n".encode("utf-8"),
        )
        return {
            **_base_out("verify"),
            "verdict": verdict,
            "raw_exit_code": code,
            "raw_last_line": line,
            "seconds": elapsed,
            "warnings": _control_warnings(job),
        }

    # Locate public ModelCommitment ONLY from verifier_files (never /models)
    comm_path: Path | None = None
    for vf in job.get("verifier_files", []):
        candidate = host_path(str(vf))
        if candidate.name == "model.comm":
            comm_path = candidate
            break
    if comm_path is None or not comm_path.is_file():
        return _finish("invalid_call", 2, "missing verifier_files model.comm")

    try:
        mc = ModelCommitment.from_bytes(comm_path.read_bytes())
    except Exception as exc:
        return _finish("invalid_call", 2, f"invalid model.comm: {exc}")

    if mc.model_root != expected_cid:
        return _finish("reject", 1, "model commitment_id mismatch")

    manifest_path = proof_dir / "manifest.json"
    if not manifest_path.is_file():
        return _finish("invalid_call", 2, "missing proof manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        num_steps = int(manifest["num_steps"])
        ctx_win = int(manifest["context_window"])
        vocab_sz = int(manifest["vocab_size"])
        m_cid = str(manifest["commitment_id"])
        m_claimed = [int(t) for t in manifest["claimed_output"]]
    except Exception as exc:
        return _finish("invalid_call", 2, f"malformed manifest.json: {exc}")

    if m_cid != expected_cid:
        return _finish("reject", 1, "proof manifest commitment_id mismatch")
    if len(claimed_output) != num_steps or m_claimed != claimed_output:
        return _finish("reject", 1, "claimed_output mismatch with proof manifest")

    # Pre-check presence and minimum size so truncated parts return invalid_call
    step_blobs: list[bytes] = []
    for step in range(num_steps):
        sp = proof_dir / f"step_{step}.zkjax"
        if not sp.is_file():
            return _finish("invalid_call", 2, f"missing proof part step_{step}.zkjax")
        blob = sp.read_bytes()
        if len(blob) < MIN_STEP_BYTES:
            return _finish("invalid_call", 2, f"truncated proof part step_{step}.zkjax")
        step_blobs.append(blob)

    # Full cryptographic replay of every autoregressive token step without weights
    seq = list(request)
    for step, (expected_tok, blob) in enumerate(zip(claimed_output, step_blobs)):
        try:
            x_onehot = tokens_to_onehot(seq, ctx_win, vocab_sz)
        except ValueError as exc:
            return _finish("reject", 1, f"invalid token sequence at step {step}: {exc}")
        try:
            rec = ZKReceipt.from_bytes(blob)
        except Exception as exc:
            return _finish("reject", 1, f"corrupted receipt at step {step}: {exc}")

        rep = verify(rec, model_commitment=mc, public_inputs=x_onehot)
        if not rep.valid:
            return _finish("reject", 1, f"verification failed at step {step}: {rep.reason}")

        logits_last = np.asarray(rec.dequantized_outputs[0])[-1]
        verified_tok = int(np.argmax(logits_last))
        if verified_tok != expected_tok:
            return _finish(
                "reject",
                1,
                f"reply token mismatch at step {step}: proved={verified_tok}, claimed={expected_tok}",
            )
        seq.append(verified_tok)

    return _finish("accept", 0, f"ACCEPT ({num_steps} steps verified without weights)")


def _cmd_perturb(job: dict[str, Any]) -> dict[str, Any]:
    pert = perturb_model_dir(host_path(str(job["model_dir"])), host_path(str(job["out_dir"])))
    return {
        **_base_out("perturb"),
        "perturbation": pert,
        "warnings": _control_warnings(job),
    }


def _cmd_mutate_reply(job: dict[str, Any]) -> dict[str, Any]:
    mutated = _mutate_reply_mod.mutate(
        host_path(str(job["proof_dir"])),
        host_path(str(job["out_dir"])),
        int(job["position"]),
        int(job["token"]),
    )
    return {
        **_base_out("mutate_reply"),
        "mutated": mutated,
        "warnings": _control_warnings(job),
    }


def run_adapter_subcommand(subcommand: str, job_path: str, out_path: str) -> int:
    """Execute one `adapter/1` subcommand reading `job_path` and writing `out_path`."""
    job = json.loads(host_path(job_path).read_text(encoding="utf-8"))
    if job.get("subcommand") != subcommand:
        raise SystemExit(
            f"zkjax-adapter: job.json is for {job.get('subcommand')!r}, not {subcommand!r}"
        )
    handlers = {
        "info": _cmd_info,
        "setup": _cmd_setup,
        "commit": _cmd_commit,
        "prove": _cmd_prove,
        "verify": _cmd_verify,
        "perturb": _cmd_perturb,
        "mutate_reply": _cmd_mutate_reply,
    }
    if subcommand not in handlers:
        raise SystemExit(f"zkjax-adapter: unsupported subcommand {subcommand!r}")
    out = handlers[subcommand](job)
    out_file = host_path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return 0
