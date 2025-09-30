import pytest
from pathlib import Path
import torchaudio
#
from config import PipelineConfig
from phase1_preprocess import preprocess

@pytest.fixture
def sample_audio(tmp_path: Path) -> Path:
    """Generate a short synthetic sine wave as test input (1 sec @ 440Hz)."""
    sr = 16000
    freq = 440.0
    t = torch.arange(0, sr, dtype=torch.float32) / sr
    wav = torch.sin(2 * torch.pi * freq * t).unsqueeze(0)  # (1, N)

    test_file = tmp_path / "test_sine.wav"
    torchaudio.save(str(test_file), wav, sr)
    return test_file

def test_preprocess_runs(sample_audio: Path):
    cfg = PipelineConfig()
    result = preprocess(sample_audio, cfg)

    # Assertions
    assert result.wav_path.exists(), "Processed file was not saved"
    assert result.sample_rate == cfg.target_sr
    assert result.meta.duration_sec > 0
    assert result.meta.channels == 1
