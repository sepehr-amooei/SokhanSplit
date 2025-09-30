import os
from pathlib import Path
from typing import List
from pydub import AudioSegment
#
from config import PipelineConfig, CutPlan, CutResult

def cut_audio(
    input_path: Path,
    cut_plan: CutPlan,
    cfg: PipelineConfig,
    workdir: Path,
) -> CutResult:
    """
    Cut audio into chunks based on cut points and return CutResult.

    Args:
        input_path: Source audio file (e.g. preprocessed wav).
        cut_plan: CutPlan with cut_points_sec.
        cfg: PipelineConfig (controls output format).
        workdir: Directory to save chunks.
    """
    os.makedirs(workdir, exist_ok=True)

    audio = AudioSegment.from_file(str(input_path))

    cuts_ms = [int(c * 1000) for c in cut_plan.cut_points_sec]
    boundaries = [0] + cuts_ms + [len(audio)]

    chunk_paths: List[Path] = []
    for idx in range(len(boundaries) - 1):
        start_ms, end_ms = boundaries[idx], boundaries[idx + 1]
        chunk = audio[start_ms:end_ms]

        fname = workdir / f"chunk_{idx+1:03d}.{cfg.output_fmt}"
        chunk.export(fname, format=cfg.output_fmt)
        chunk_paths.append(fname)

    return CutResult(chunk_paths=chunk_paths)
