from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional

# ---------- Phase outputs / config ----------
#
@dataclass
class PipelineConfig:
    # Preprocessing
    target_sr: int = 16000
    mono: bool = True
    normalize: bool = True

    # VAD controls (Silero)
    vad_threshold: float = 0.6
    vad_min_speech_ms: int = 250
    vad_min_silence_ms: int = 400
    vad_speech_pad_ms: int = 150
    vad_max_speech_duration_s: Optional[float] = None

    # Pause filtering used for cut picking (ms)
    pause_threshold_ms: int = 550

    # Cut window controls
    min_chunk_sec: float = 30.0
    max_chunk_sec: float = 50.0
    # NEW: target length; if None we use midpoint of [min, max]
    target_chunk_sec: Optional[float] = None

    # Output
    output_fmt: str = "mp3"
    output_dir: Optional[Path] = None

    # ASR
    asr_enabled: bool = True
    asr_batch_size: int = 4
    asr_extra: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AudioMeta:
    filename: str
    duration_sec: float
    sample_rate: int
    channels: int

@dataclass
class PreprocessResult:
    wav_path: Path
    sample_rate: int
    meta: AudioMeta

@dataclass
class SpeechSegment:
    start_sec: float
    end_sec: float

@dataclass
class CutPlan:
    cut_points_sec: List[float]

@dataclass
class CutResult:
    chunk_paths: List[Path]

@dataclass
class ASRResult:
    items: List[Dict[str, Any]]

@dataclass
class PipelineArtifacts:
    preprocess: PreprocessResult
    vad_segments: List[SpeechSegment]
    cut_plan: CutPlan
    cut_result: CutResult
    asr: Optional[ASRResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preprocess": {
                "wav_path": str(self.preprocess.wav_path),
                "sample_rate": self.preprocess.sample_rate,
                "meta": {
                    "filename": self.preprocess.meta.filename,
                    "duration_sec": self.preprocess.meta.duration_sec,
                    "sample_rate": self.preprocess.meta.sample_rate,
                    "channels": self.preprocess.meta.channels,
                },
            },
            "vad_segments": [
                {"start_sec": s.start_sec, "end_sec": s.end_sec}
                for s in self.vad_segments
            ],
            "cut_plan": {"cut_points_sec": self.cut_plan.cut_points_sec},
            "cut_result": {"chunk_paths": [str(p) for p in self.cut_result.chunk_paths]},
            "asr": self.asr.items if self.asr else None,
        }
