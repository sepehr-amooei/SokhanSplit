import os
import json
from typing import List, Dict, Tuple, Optional

from config import PipelineConfig, SpeechSegment, CutPlan
#
def pick_cut_points(
    pauses: List[Dict],
    duration: float,
    *,
    min_len: float = 30.0,
    target_len: float = 40.0,
    max_len: float = 50.0,
    speech_segments: Optional[List[Dict]] = None,
    allow_boundary_overshoot: bool = True,
    boundary_grace_s: float = 7.5,
) -> List[float]:
    cuts: List[float] = []
    t = 0.0
    i = 0

    pauses_tuples: List[Tuple[float, float]] = [(p["start"], p["end"]) for p in pauses]

    boundaries_end: List[Tuple[float, float]] = []
    boundaries_start: List[Tuple[float, float]] = []
    if speech_segments:
        ss_norm = []
        for s in speech_segments:
            start = float(s["start"]); end = float(s["end"])
            dur = float(s.get("duration", end - start))
            ss_norm.append({"start": start, "end": end, "duration": dur})
        for s in ss_norm:
            boundaries_end.append((s["end"], s["duration"]))
            boundaries_start.append((s["start"], s["duration"]))
        boundaries_end.sort()
        boundaries_start.sort()

    while t + min_len < duration:
        window_start  = t + min_len
        window_target = t + target_len
        window_end    = min(t + max_len, duration)

        while i < len(pauses_tuples) and pauses_tuples[i][1] < window_start:
            i += 1

        candidates: List[Tuple[Tuple[float, float], float]] = []
        j = i
        while j < len(pauses_tuples) and pauses_tuples[j][0] <= window_end:
            ps, pe = pauses_tuples[j]
            center = 0.5 * (ps + pe)
            if window_start <= center <= window_end:
                score = (-abs(center - window_target), (pe - ps))
                candidates.append((score, center))
            j += 1

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            cut = candidates[0][1]
        else:
            def choose_best_boundary(within_fn):
                best_t = None
                best_score = None
                for bt, bd in boundaries_end:
                    if within_fn(bt):
                        score = (-abs(bt - window_target), bd)
                        if best_score is None or score > best_score:
                            best_score, best_t = score, bt
                for bt, bd in boundaries_start:
                    if within_fn(bt):
                        score = (-abs(bt - window_target), bd)
                        if best_score is None or score > best_score:
                            best_score, best_t = score, bt
                return best_t

            boundary_choice = choose_best_boundary(lambda bt: window_start <= bt <= window_end)

            if boundary_choice is None and allow_boundary_overshoot and boundary_grace_s > 0.0:
                near_choice = choose_best_boundary(
                    lambda bt: (window_end < bt <= window_end + boundary_grace_s) or
                               (window_start - boundary_grace_s <= bt < window_start)
                )
                if near_choice is not None:
                    cut = near_choice
                else:
                    seg_cut = None
                    if speech_segments:
                        for s in speech_segments:
                            if s["start"] <= t < s["end"]:
                                seg_dur = float(s.get("duration", s["end"] - s["start"]))
                                if seg_dur > max_len:
                                    seg_cut = s["end"]
                                    break
                    if seg_cut is not None:
                        cut = seg_cut
                    else:
                        cut = max(window_start, min(window_target, window_end))
            elif boundary_choice is not None:
                cut = boundary_choice
            else:
                seg_cut = None
                if speech_segments:
                    for s in speech_segments:
                        if s["start"] <= t < s["end"]:
                            seg_dur = float(s.get("duration", s["end"] - s["start"]))
                            if seg_dur > max_len:
                                seg_cut = s["end"]
                                break
                if seg_cut is not None:
                    cut = seg_cut
                else:
                    cut = max(window_start, min(window_target, window_end))

        if cut <= t or cut >= duration:
            break

        cuts.append(round(float(cut), 3))
        t = float(cut)

    return cuts

# ---------- JSON finalize helper ----------
def finalize_vad_result(
    vad_result: Dict,
    *,
    min_len: float = 30.0,
    target_len: float = 40.0,
    max_len: float = 50.0,
    output_json: Optional[str] = None,
) -> Dict:
    if "pauses" not in vad_result or "duration" not in vad_result:
        raise ValueError("vad_result must contain 'pauses' and 'duration' keys.")

    pauses = vad_result["pauses"]
    duration = float(vad_result["duration"])
    speech_segments = vad_result.get("speech_segments", None)

    cuts = pick_cut_points(
        pauses=pauses,
        duration=duration,
        min_len=min_len,
        target_len=target_len,
        max_len=max_len,
        speech_segments=speech_segments,
    )

    out = dict(vad_result)
    out["cut_points"] = cuts

    if output_json:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"✅ Saved FINAL VAD plan to {output_json}")

    return out

# ---------- Helper: build pauses from segments if not provided ----------
def _compute_pauses_from_segments(
    segments: List[Dict],
    total_duration: float,
    min_pause_sec: float = 0.55
) -> List[Dict]:
    if not segments:
        return [{"start": 0.0, "end": float(total_duration), "duration": float(total_duration)}] if total_duration > 0 else []

    segs = sorted(
        [{"start": float(s["start"]), "end": float(s["end"])} for s in segments],
        key=lambda x: (x["start"], x["end"])
    )

    merged: List[Dict] = []
    for s in segs:
        if not merged or s["start"] > merged[-1]["end"]:
            merged.append(s.copy())
        else:
            merged[-1]["end"] = max(merged[-1]["end"], s["end"])

    pauses: List[Dict] = []
    cursor = 0.0
    for s in merged:
        if s["start"] > cursor:
            pauses.append({"start": cursor, "end": s["start"]})
        cursor = max(cursor, s["end"])
    if cursor < total_duration:
        pauses.append({"start": cursor, "end": float(total_duration)})

    out: List[Dict] = []
    for p in pauses:
        d = float(p["end"] - p["start"])
        if d >= min_pause_sec:
            out.append({"start": round(p["start"], 3), "end": round(p["end"], 3), "duration": round(d, 3)})
    return out

# ---------- Pipeline adapter (uses target_chunk_sec if provided) ----------
def pick_cut_points_adapter(
    vad_segments: List[SpeechSegment],
    cfg: PipelineConfig,
    total_duration: float,
    pauses: Optional[List[Dict]] = None,
) -> CutPlan:
    ss_dicts: List[Dict] = [
        {"start": float(s.start_sec), "end": float(s.end_sec), "duration": float(s.end_sec - s.start_sec)}
        for s in vad_segments
    ]

    if pauses is None:
        # Use cfg.pause_threshold_ms when available (fallback 0.55s)
        min_pause_sec = (cfg.pause_threshold_ms / 1000.0) if hasattr(cfg, "pause_threshold_ms") else 0.55
        pauses = _compute_pauses_from_segments(ss_dicts, float(total_duration), min_pause_sec=min_pause_sec)

    # Target length: explicit if set, otherwise midpoint of [min, max]
    target_len = cfg.target_chunk_sec if cfg.target_chunk_sec is not None else (cfg.min_chunk_sec + cfg.max_chunk_sec) / 2.0

    cuts = pick_cut_points(
        pauses=pauses,
        duration=float(total_duration),
        min_len=float(cfg.min_chunk_sec),
        target_len=float(target_len),
        max_len=float(cfg.max_chunk_sec),
        speech_segments=ss_dicts,
    )
    return CutPlan(cut_points_sec=cuts)
