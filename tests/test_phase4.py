import torch
import torchaudio
from pathlib import Path
#
from config import PipelineConfig, CutPlan
from phase4_cut import cut_audio

def test_cut_audio(tmp_path: Path):
    # Generate 6s sine wave
    sr = 16000
    t = torch.arange(0, sr*6, dtype=torch.float32) / sr
    wav = torch.sin(2 * torch.pi * 440.0 * t).unsqueeze(0)

    input_file = tmp_path / "input.wav"
    torchaudio.save(str(input_file), wav, sr)

    # Cut at 2s, 4s
    cut_plan = CutPlan(cut_points_sec=[2.0, 4.0])
    cfg = PipelineConfig(output_fmt="wav")

    result = cut_audio(input_file, cut_plan, cfg, tmp_path)

    assert len(result.chunk_paths) == 3
    for f in result.chunk_paths:
        assert f.exists()
