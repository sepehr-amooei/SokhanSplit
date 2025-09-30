import uuid
import tempfile
import logging
import time
import json
from pathlib import Path
from argparse import ArgumentParser

from config import PipelineConfig, PipelineArtifacts
from phase1_preprocess import preprocess
from phase2_vad import run_silero_vad
from phase3_cutpoints import pick_cut_points_adapter
from phase4_cut import cut_audio
from asr_client import call_asr_api

logger = logging.getLogger("vad_pipeline")
logging.basicConfig(level=logging.INFO)

def run_pipeline(input_audio: Path, cfg: PipelineConfig | None = None) -> PipelineArtifacts:
    cfg = cfg or PipelineConfig()
    session_id = uuid.uuid4().hex[:8]

    # work/output dir (now defaults to vad_out/<input_stem>/ if not set)
    workdir = cfg.output_dir or Path(tempfile.mkdtemp(prefix=f"vadpipe_{session_id}_"))
    workdir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {workdir}")

    t0 = time.time()

    # Phase 1 – Preprocessing
    logger.info("Phase 1: Preprocessing…")
    p1 = preprocess(input_audio, cfg)
    logger.info(f"Saved preprocessed audio → {p1.wav_path}")

    # Phase 2 – VAD
    logger.info("Phase 2: Running Silero VAD…")
    vad_segments = run_silero_vad(p1.wav_path, p1.sample_rate, cfg)
    logger.info(f"Detected {len(vad_segments)} speech segments")

    # Phase 3 – Cut point picking
    logger.info("Phase 3: Picking cut points…")
    plan = pick_cut_points_adapter(vad_segments, cfg, total_duration=p1.meta.duration_sec)
    logger.info(f"Generated {len(plan.cut_points_sec)} cut points")

    # Phase 4 – Cutting
    logger.info("Phase 4: Cutting audio into chunks…")
    cut_res = cut_audio(p1.wav_path, plan, cfg, workdir)
    logger.info(f"Exported {len(cut_res.chunk_paths)} chunks to {workdir}")

    # ASR
    asr_res = None
    if cfg.asr_enabled:
        logger.info("Phase 5: Sending chunks to ASR API…")
        asr_res = call_asr_api(cut_res.chunk_paths, cfg)
        logger.info(f"Received {len(asr_res.items)} ASR results")

    logger.info(f"Pipeline finished in {time.time() - t0:.2f}s")

    return PipelineArtifacts(
        preprocess=p1,
        vad_segments=vad_segments,
        cut_plan=plan,
        cut_result=cut_res,
        asr=asr_res,
    )

def export_run_summary(artifacts: PipelineArtifacts, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifacts.to_dict(), f, ensure_ascii=False, indent=2)
    logger.info(f"Exported run summary → {out_path}")

if __name__ == "__main__":
    parser = ArgumentParser(description="End-to-end VAD → cut → ASR pipeline")
    parser.add_argument("input_audio", type=str, help="Path to input audio file (mp3/wav/...)")

    # Output controls
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for chunks/work files (default: vad_out/<input_stem>)")
    parser.add_argument("--summary-out", type=str, default=None, help="JSON summary path (default: <output-dir>/<input_stem>.pipeline.json)")
    parser.add_argument("--fmt", type=str, default=None, choices=["mp3", "wav"], help="Chunk output format")

    # ASR toggle
    parser.add_argument("--no-asr", action="store_true", help="Disable ASR step")

    # Cut window controls
    parser.add_argument("--min-chunk-sec", type=float, default=None, help="Minimum chunk length (seconds)")
    parser.add_argument("--max-chunk-sec", type=float, default=None, help="Maximum chunk length (seconds)")
    parser.add_argument("--target-chunk-sec", type=float, default=None, help="Target chunk length (seconds)")

    # VAD controls
    parser.add_argument("--vad-threshold", type=float, default=None, help="Silero VAD threshold (default 0.6)")
    parser.add_argument("--vad-min-speech-ms", type=int, default=None, help="Minimum speech duration (ms)")
    parser.add_argument("--vad-min-silence-ms", type=int, default=None, help="Minimum silence duration (ms)")
    parser.add_argument("--vad-speech-pad-ms", type=int, default=None, help="Pad speech segments (ms)")
    parser.add_argument("--vad-max-speech-duration-s", type=float, default=None, help="Max speech segment length (s)")
    parser.add_argument("--pause-threshold-ms", type=int, default=None, help="Minimum pause length to consider a cut (ms)")

    args = parser.parse_args()

    input_audio = Path(args.input_audio)
    cfg = PipelineConfig()

    # Default output dir → vad_out/<input_stem> unless overridden
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    else:
        cfg.output_dir = Path("vad_out") / input_audio.stem

    if args.fmt:
        cfg.output_fmt = args.fmt
    if args.no_asr:
        cfg.asr_enabled = False

    if args.min_chunk_sec is not None:
        cfg.min_chunk_sec = float(args.min_chunk_sec)
    if args.max_chunk_sec is not None:
        cfg.max_chunk_sec = float(args.max_chunk_sec)
    if args.target_chunk_sec is not None:
        cfg.target_chunk_sec = float(args.target_chunk_sec)

    if args.vad_threshold is not None:
        cfg.vad_threshold = float(args.vad_threshold)
    if args.vad_min_speech_ms is not None:
        cfg.vad_min_speech_ms = int(args.vad_min_speech_ms)
    if args.vad_min_silence_ms is not None:
        cfg.vad_min_silence_ms = int(args.vad_min_silence_ms)
    if args.vad_speech_pad_ms is not None:
        cfg.vad_speech_pad_ms = int(args.vad_speech_pad_ms)
    if args.vad_max_speech_duration_s is not None:
        cfg.vad_max_speech_duration_s = float(args.vad_max_speech_duration_s)
    if args.pause_threshold_ms is not None:
        cfg.pause_threshold_ms = int(args.pause_threshold_ms)

    artifacts = run_pipeline(input_audio, cfg)

    # Default summary path → <output-dir>/<input_stem>.pipeline.json
    default_summary = cfg.output_dir / f"{input_audio.stem}.pipeline.json"
    summary_path = Path(args.summary_out) if args.summary_out else default_summary
    export_run_summary(artifacts, summary_path)

    print("✅ Pipeline finished.")
    print("   Chunks dir:", cfg.output_dir)
    print("   Summary   :", summary_path)
