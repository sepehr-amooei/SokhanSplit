from pathlib import Path
import torchaudio
from config import PipelineConfig, PreprocessResult, AudioMeta
from audio_utils import preprocess_audio
#
def preprocess(input_path: Path, cfg: PipelineConfig) -> PreprocessResult:
    """
    Phase 1: preprocess audio (decode, resample, normalize, etc.)
    Returns PreprocessResult with file path + metadata.
    """
    wav, sr, meta = preprocess_audio(
        str(input_path),
        target_sr=cfg.target_sr,
        mono_mode="mean",
        hp_hz=70.0,
        lp_hz=None,
        target_lufs=-18.0,
        peak_ceiling_dbfs=-1.0,
        enable_denoise=False,
    )

    out_path = input_path.with_suffix(".proc.wav")
    torchaudio.save(out_path, wav, sr)

    audio_meta = AudioMeta(
        filename=str(input_path),
        duration_sec=meta["output"]["duration_sec"],
        sample_rate=sr,
        channels=1,
    )

    return PreprocessResult(
        wav_path=out_path,
        sample_rate=sr,
        meta=audio_meta,
    )
