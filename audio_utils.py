from typing import Optional, Tuple, Dict
import torch
import torchaudio
#
try:
    import pyloudnorm as pyln
    _HAS_PYLOUDNORM = True
except Exception:
    _HAS_PYLOUDNORM = False


def _to_mono(wav: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    if wav.dim() != 2:
        raise ValueError("Waveform must be 2D (C, N).")
    C, _ = wav.shape
    if C == 1:
        return wav
    if mode == "left":
        return wav[0:1]
    if mode == "right":
        return wav[1:2]
    return wav.mean(dim=0, keepdim=True)


def _remove_dc_and_highpass(wav: torch.Tensor, sr: int, hp_hz: float = 70.0) -> torch.Tensor:
    wav = wav - wav.mean(dim=-1, keepdim=True)
    if hp_hz and hp_hz > 0:
        wav = torchaudio.functional.highpass_biquad(wav, sr, cutoff_freq=hp_hz)
    return wav


def _optional_lowpass(wav: torch.Tensor, sr: int, lp_hz: Optional[float]) -> torch.Tensor:
    if lp_hz and lp_hz > 0:
        wav = torchaudio.functional.lowpass_biquad(wav, sr, cutoff_freq=lp_hz)
    return wav


def _resample_if_needed(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return wav
    return torchaudio.functional.resample(wav, sr, target_sr)


def _measure_lufs_np(wav_1n: torch.Tensor, sr: int) -> Optional[float]:
    if not _HAS_PYLOUDNORM:
        return None
    meter = pyln.Meter(sr, block_size=0.400)
    x = wav_1n.squeeze(0).detach().cpu().numpy().astype("float64")
    return float(meter.integrated_loudness(x))


def _apply_gain_db(wav: torch.Tensor, gain_db: float) -> torch.Tensor:
    return wav * (10.0 ** (gain_db / 20.0))


def _approx_true_peak_scale(wav: torch.Tensor, sr: int, ceiling_dbfs: float = -1.0) -> Tuple[torch.Tensor, float]:
    target_peak_lin = 10.0 ** (ceiling_dbfs / 20.0)
    up_sr = sr * 4
    up = torchaudio.functional.resample(wav, sr, up_sr)
    peak = float(up.abs().max().item() + 1e-12)
    if peak <= target_peak_lin:
        return wav, 0.0
    scale = target_peak_lin / peak
    gain_db = 20.0 * torch.log10(torch.tensor(scale)).item()
    return wav * scale, gain_db


def preprocess_audio(
    audio_path: str,
    target_sr: int = 16000,
    mono_mode: str = "mean",
    hp_hz: float = 70.0,
    lp_hz: Optional[float] = None,
    target_lufs: float = -18.0,
    peak_ceiling_dbfs: float = -1.0,
    enable_denoise: bool = False,
) -> Tuple[torch.Tensor, int, Dict]:
    """
    Preprocess MP3/WAV/etc into mono 16k float32 with loudness normalization and safety limiting.
    """
    wav, sr = torchaudio.load(audio_path)
    if wav.numel() == 0:
        raise ValueError("Empty or corrupt audio.")

    if wav.dtype != torch.float32:
        wav = wav.to(torch.float32)

    meta = {
        "input": {
            "path": audio_path,
            "sr": sr,
            "channels": int(wav.shape[0]),
            "num_samples": int(wav.shape[1]),
            "duration_sec": float(wav.shape[1] / sr),
        },
        "processing": {},
        "output": {},
        "notes": [],
    }

    wav = _to_mono(wav, mode=mono_mode)
    meta["processing"]["mono_mode"] = mono_mode

    wav = _remove_dc_and_highpass(wav, sr, hp_hz=hp_hz)
    meta["processing"]["highpass_hz"] = hp_hz

    wav = _optional_lowpass(wav, sr, lp_hz=lp_hz)
    meta["processing"]["lowpass_hz"] = lp_hz

    if sr != target_sr:
        wav = _resample_if_needed(wav, sr, target_sr)
        meta["processing"]["resampled_from_sr"] = sr
        sr = target_sr
    else:
        meta["processing"]["resampled_from_sr"] = None

    if enable_denoise:
        meta["processing"]["denoise"] = {"enabled": True, "method": "placeholder"}
    else:
        meta["processing"]["denoise"] = {"enabled": False}

    used_lufs = None
    applied_gain_db = 0.0
    if _HAS_PYLOUDNORM:
        used_lufs = _measure_lufs_np(wav, sr)
        if used_lufs is not None:
            gain_db = float(target_lufs - used_lufs)
            if abs(gain_db) > 30.0:
                meta["notes"].append(f"Unusual gain {gain_db:.1f} dB; clamped to ±24 dB.")
                gain_db = max(min(gain_db, 24.0), -24.0)
            wav = _apply_gain_db(wav, gain_db)
            applied_gain_db = gain_db
            meta["processing"]["loudness"] = {
                "method": "EBU R128 (pyloudnorm)",
                "target_lufs": target_lufs,
                "measured_lufs": used_lufs,
                "applied_gain_db": applied_gain_db,
            }
        else:
            meta["notes"].append("pyloudnorm present but LUFS measurement returned None; using peak fallback.")

    if not _HAS_PYLOUDNORM or used_lufs is None:
        peak = float(wav.abs().max().item() + 1e-12)
        target_peak_lin = 10.0 ** (peak_ceiling_dbfs / 20.0)
        if peak > target_peak_lin:
            scale = target_peak_lin / peak
            wav = wav * scale
            applied_gain_db = 20.0 * torch.log10(torch.tensor(scale)).item()
        meta["processing"]["loudness"] = {
            "method": "peak fallback",
            "target_peak_dbfs": peak_ceiling_dbfs,
            "applied_gain_db": applied_gain_db,
        }

    wav, tp_gain_db = _approx_true_peak_scale(wav, sr, ceiling_dbfs=peak_ceiling_dbfs)
    if abs(tp_gain_db) > 1e-6:
        meta["processing"]["true_peak_protection_db"] = tp_gain_db
    else:
        meta["processing"]["true_peak_protection_db"] = 0.0

    wav = wav.clamp(min=-1.0, max=1.0).to(torch.float32).contiguous()
    meta["output"] = {
        "sr": sr,
        "channels": 1,
        "num_samples": int(wav.shape[1]),
        "duration_sec": float(wav.shape[1] / sr),
        "ceiling_dbfs": peak_ceiling_dbfs,
    }

    return wav, sr, meta
