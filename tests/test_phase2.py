import pytest
import torch
import torchaudio
from pathlib import Path

from config import PipelineConfig, SpeechSegment
from phase2_vad import run_silero_vad
#
@pytest.fixture
def sample_speech(tmp_path: Path) -> Path:
    """Generate 1s silence + 1s sine wave + 1s silence (16kHz)."""
    sr = 16000
    t = torch.arange(0, sr, dtype=torch.float32) / sr
    sine = torch.sin(2 * torch.pi * 440.0 * t).unsqueeze(0)  # (1, N)
    silence = torch.zeros_like(sine)

    wav = torch.cat([silence, sine, silence], dim=1)
    test_file = tmp_path / "speech_test.wav"
    torchaudio.save(str(test_file), wav, sr)
    return test_file

def test_run_silero_vad(sample_speech: Path):
    cfg = PipelineConfig()
    segments: list[SpeechSegment] = run_silero_vad(sample_speech, cfg.target_sr, cfg)

    # At least one speech segment should be detected
    assert len(segments) > 0, "No speech segments detected"
    for seg in segments:
        assert seg.end_sec > seg.start_sec
