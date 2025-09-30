from config import PipelineConfig, SpeechSegment
from phase3_cutpoints import pick_cut_points_adapter
#
def test_pick_cut_points_simple():
    # Simulate 100s audio, with pauses every 20s
    pauses = [{"start": i, "end": i+2} for i in range(20, 100, 20)]
    segments = [
        SpeechSegment(start_sec=0, end_sec=19),
        SpeechSegment(start_sec=22, end_sec=39),
        SpeechSegment(start_sec=42, end_sec=59),
        SpeechSegment(start_sec=62, end_sec=99),
    ]
    cfg = PipelineConfig(min_chunk_sec=30.0, max_chunk_sec=50.0)
    plan = pick_cut_points_adapter(segments, cfg, total_duration=100, pauses=pauses)

    assert all(0 < cp < 100 for cp in plan.cut_points_sec)
    assert plan.cut_points_sec == sorted(plan.cut_points_sec)
