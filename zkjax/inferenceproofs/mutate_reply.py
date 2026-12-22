"""Reply mutation helper for `inferenceproofs.ai` `mutate_reply` control checks."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any


def mutate(
    proof_dir: Path | str, out_dir: Path | str, position: int, token: int
) -> dict[str, Any]:
    """Copy `proof_dir` to `out_dir` and mutate `manifest.json['claimed_output'][position]`."""
    src = Path(proof_dir)
    dst = Path(out_dir)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for p in [dst, *dst.rglob("*")]:
        p.chmod(0o755 if p.is_dir() else 0o644)

    manifest_path = dst / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    claimed = list(manifest["claimed_output"])
    if not (0 <= int(position) < len(claimed)):
        raise ValueError(f"position={position} out of range for claimed_output len={len(claimed)}")
    claimed[int(position)] = int(token)
    manifest["claimed_output"] = claimed
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "parts": ["manifest.json"],
        "fields": [f"claimed_output[{int(position)}]"],
    }
