"""Stereo stream → Grounded-SAM-2 → CREStereo → Contact-GraspNet grasp pipeline."""

from typing import Any

__all__ = ["GraspPipeline", "GraspResult"]


def __getattr__(name: str) -> Any:
    if name in ("GraspPipeline", "GraspResult"):
        from .grasp_pipeline import GraspPipeline, GraspResult

        return GraspPipeline if name == "GraspPipeline" else GraspResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
