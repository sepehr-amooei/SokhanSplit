import torch
import torchaudio
import os, sys, json
from pathlib import Path
from typing import Optional, Tuple, List, Dict

from config import PipelineConfig, SpeechSegment
#

# Force local Silero repo only
DEFAULT_LOCAL_REPO = "/home/sepehr/audio_segmentation_project/silero_offline"

# ----------------- Cache -----------------
_SILERO = {"model": None, "utils": None, "device": None}

# ----------------- Loader -----------------
def load_silero_with_fallbacks(
    *,
    jit_path: Optional[str] = None,        # ignored in local-only mode
    local_repo: Optional[str] = None,      # if None, use DEFAULT_LOCAL_REPO
    allow_remote: bool = False,            # ignored in local-only mode
    device: Optional[str] = None,
) -> Tuple[torch.nn.Module, tuple, torch.device]:
    """
    LOCAL-ONLY loader:
      - Loads Silero VAD from a local clone that contains hubconf.py
      - No JIT, no remote. Fails if repo not found.
    """
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Return cached if already loaded (and move to the requested device if needed)
    if _SILERO["model"] is not None:
        if _SILERO["device"].type != torch_device.type:
            _SILERO["model"].to(torch_device)
            _SILERO["device"] = torch_device
        return _SILERO["model"], _SILERO["utils"], _SILERO["device"]

    # Resolve effective local repo
    repo = local_repo or DEFAULT_LOCAL_REPO
    hubconf = os.path.join(repo, "hubconf.py")
    if not os.path.isfile(hubconf):
        raise RuntimeError(
            f"Silero local repo not found or invalid: {repo}\n"
            f"Expected file: {hubconf}"
        )

    # Load from local repo only
    model, utils = torch.hub.load(repo, 'silero_vad', source='local', trust_repo=True)
    model.to(torch_device)

    _SILERO.update({"model": model, "utils": utils, "device": torch_device})
    return model, utils, torch_device


# ----------------- Raw VAD runner -----------------
def run_vad(
    wav_1n: torch.Tensor,
    sr: int,
    *,
    threshold: float = 0.6,
    min_silence_duration_ms: int = 400,
    min_speech_duration_ms: int = 250,
    max_speech_duration_s: Optional[float] = None,
    speech_pad_ms: int = 150,
    pause_threshold_ms: int = 550,
    output_json: Optional[str] = None,
    device: Optional[str] = None,
    local_repo: Optional[str] = None,
    jit_path: Optional[str] = None,
    allow_remote: bool = False,
) -> Dict:
    """Return full dict with speech segments + pauses."""
    model, utils, torch_device = load_silero_with_fallbacks(
        device=device, jit_path=jit_path, local_repo=local_repo, allow_remote=allow_remote
    )
    (silero_get_speech_timestamps, _, _, _, _) = utils

    wav = wav_1n.to(torch_device).to(torch.float32)

    vad_kwargs = dict(
        sampling_rate=sr,
        threshold=threshold,
        min_silence_duration_ms=min_silence_duration_ms,
        min_speech_duration_ms=min_speech_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=True,
    )
    if max_speech_duration_s is not None:
        vad_kwargs["max_speech_duration_s"] = float(max_speech_duration_s)

    speech_ts = silero_get_speech_timestamps(wav, model, **vad_kwargs)

    speech_segments = []
    for i, seg in enumerate(speech_ts):
        start, end = float(seg["start"]), float(seg["end"])
        speech_segments.append({
            "id": i + 1,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
        })

    duration = wav.shape[1] / float(sr)

    pauses = []
    cursor = 0.0
    for seg in speech_segments:
        if seg["start"] > cursor:
            pauses.append({"start": round(cursor, 3), "end": round(seg["start"], 3)})
        cursor = max(cursor, seg["end"])
    if cursor < duration:
        pauses.append({"start": round(cursor, 3), "end": round(duration, 3)})

    min_pause_s = pause_threshold_ms / 1000.0
    pauses = [p | {"duration": round(p["end"] - p["start"], 3)} for p in pauses if (p["end"] - p["start"]) >= min_pause_s]

    result = {
        "sr": sr,
        "duration": round(duration, 3),
        "speech_segments": speech_segments,
        "pauses": pauses,
        "params": {
            "threshold": threshold,
            "min_silence_duration_ms": min_silence_duration_ms,
            "min_speech_duration_ms": min_speech_duration_ms,
            "max_speech_duration_s": max_speech_duration_s,
            "speech_pad_ms": speech_pad_ms,
            "pause_threshold_ms": pause_threshold_ms,
        },
    }

    if output_json:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    return result

# ----------------- Pipeline adapter -----------------
def run_silero_vad(wav_path: Path, sample_rate: int, cfg: PipelineConfig) -> List[SpeechSegment]:
    """
    Pipeline-facing wrapper: returns List[SpeechSegment].
    """
    wav, sr = torchaudio.load(str(wav_path))
    if sr != sample_rate:
        raise ValueError(f"Expected {sample_rate}, got {sr}")

    res = run_vad(wav, sr, threshold=cfg.vad_threshold)

    return [
        SpeechSegment(start_sec=s["start"], end_sec=s["end"])
        for s in res["speech_segments"]
    ]
