"""Standalone `mutate_reply` hook hashed by `info.mutate_reply_digest`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from zkjax.inferenceproofs.mutate_reply import mutate as _mutate


def mutate(
    proof_dir: Path | str, out_dir: Path | str, position: int, token: int
) -> dict[str, Any]:
    return _mutate(proof_dir, out_dir, position, token)
