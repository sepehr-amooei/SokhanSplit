import requests
from pathlib import Path
from requests.auth import HTTPBasicAuth

from config import PipelineConfig, ASRResult
#
UPLOAD_URL = "http://.../upload/"
AUTH = HTTPBasicAuth("...", "...")

def call_asr_api(audio_paths: list[Path], cfg: PipelineConfig) -> ASRResult:
    """
    Send audio chunks to the ASR API and return ASRResult.

    Args:
        audio_paths: List of audio chunk paths.
        cfg: PipelineConfig (can hold extra params later).
    """
    results = []
    for path in audio_paths:
        with open(path, "rb") as f:
            files = {"file": (path.name, f, "audio/mpeg")}
            try:
                resp = requests.post(UPLOAD_URL, files=files, auth=AUTH, timeout=60)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                data = {"error": str(e)}

        results.append({
            "path": str(path),
            "asr": data
        })

    return ASRResult(items=results)
