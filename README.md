# SokhanSplit (🎙 Voice Segmentation → 🔊 VAD → ✂️ Cut → (Optional) 🗣 ASR)

Small, production-ready pipeline that takes a long MP3/WAV (e.g., a noisy Farsi talk) and turns it into clean, sentence-safe chunks of ~30–50s using:

1. 🎧 audio pre-processing, 2) 🧠 Silero VAD, 3) ⏸️ pause-aware cut-planning, 4) ✂️ chunk export (mp3/wav), and 5) 🔁 optional ASR.

---

## ✨ Features

* 🎧 Pre-processing: decode → mono → filters → resample to 16 kHz → loudness/peak normalization
* 🧠 Local Silero VAD (offline): configurable thresholds/pads; emits speech segments + pauses
* ⏸️ Pause-aware cut-planning: aims for mid-pause near target length; smart fallbacks
* ✂️ Chunk export to mp3 (default) or wav (via pydub/ffmpeg)
* 🗣 Optional ASR: per-chunk ASR → JSON summary

---

## 🧩 Pipeline at a glance

Input audio
   ↓
Phase 1: Preprocess (16k mono + normalization + metadata)

   ↓
   
Phase 2: VAD (speech segments & pauses)
   ↓
Phase 3: Cut-point picking (min/target/max windowing)
   ↓
Phase 4: Cutting (export mp3/wav)
   ↓
Phase 5 (optional): ASR (per-chunk results)

---

## 📦 Requirements

* 🐍 Python 3.10+
* 🎬 ffmpeg (required by pydub)
* 📚 torch, torchaudio, pydub, pyloudnorm (optional), requests, pytest
* 🧠 Local Silero repo (with hubconf.py) if loading VAD offline

---

## ⚙️ Install

python3 -m venv .venv && source .venv/bin/activate
pip install torch torchaudio pydub pyloudnorm requests pytest
ffmpeg -version

> 💡 On Ubuntu with “externally managed” Python, prefer the venv above.

---

## 🗂 Project structure

.
├── main.py                 # CLI runner & JSON export
├── config.py               # PipelineConfig + artifact paths
├── audio_utils.py          # Pre-processing helpers
├── phase1_preprocess.py    # Phase 1
├── phase2_vad.py           # Phase 2 (Silero VAD)
├── phase3_cutpoints.py     # Phase 3 (cut planning)
├── phase4_cut.py           # Phase 4 (export mp3/wav)
├── asr_client.py           # Optional Phase 5 (ASR)
├── /silero_offline
├── tests/
│   ├── test_phase1.py
│   ├── test_phase2.py
│   ├── test_phase3.py
│   └── test_phase4.py
└── README.md

---

## 🚀 Quick start

# Run with defaults (mp3 chunks; ASR only if configured)
python main.py path/to/input.mp3

# Output dir + format
python main.py input.mp3 --output-dir out/my_run --fmt wav

# Cut lengths (min/target/max)
python main.py input.mp3 --min-chunk-sec 30 --max-chunk-sec 50 --target-chunk-sec 40

# VAD tuning
python main.py input.mp3 --vad-threshold 0.6 --vad-min-speech-ms 250 \
  --vad-min-silence-ms 400 --vad-speech-pad-ms 150 \
  --vad-max-speech-duration-s 15 --pause-threshold-ms 550

# Disable ASR
python main.py input.mp3 --no-asr

### 📤 Outputs

* 📁 Chunks: vad_out/<input_stem>/ (or your --output-dir)
* 🧾 Run summary JSON: <output-dir>/<input_stem>.pipeline.json

---

## 🧺 Samples (demo)

### 🎧 Sample audio (listen only — we don’t rehost)

* Source video: [https://youtu.be/QounkbW12EE?si=iR-a2z2DUs0XHuDG](https://youtu.be/QounkbW12EE?si=iR-a2z2DUs0XHuDG)
* Credit: Audio reference courtesy of Ali Bandari (علی بندری) and Bplus Podcast (بی‌پلاس).

> We link to the original episode on YouTube. Short textual excerpts shown here are for demonstration/education, with full credit to Ali Bandari and Bplus Podcast. If you are the rights holder and prefer removal, contact us.

python main.py samples/input/demo_publicdomain.mp3 \
  --output-dir samples/output/demo_publicdomain --fmt mp3

---

## 🗣 ASR preview (segments 4–6 from JSON)

From samples/output/poddcast_short.pipeline.json → asr (short excerpts):

> Segment 4 — `vad_out/sample_1_output/chunk_004.mp3`
> «لک بود اصالتا و البته بزرگ شده شمال خراسان چون طایفی اینا رو نادر تبعید کرده …»

> Segment 5 — `vad_out/sample_1_output/chunk_005.mp3`
> «تا امروزم یه بخشی از احترامی که در تاریخ ما براش هست احتمالا به همین خاطره …»

> Segment 6 — `vad_out/sample_1_output/chunk_006.mp3`
> «که شد همونطوری که تعریف کردیم توی این ویدیو ها ما الان ویدیو های تاریخ امریکا …»

*(Arrays are 0-indexed → segments 4–6 are indices 3,4,5.)*

---

## 🔧 Configuration notes

* 🎚 Pre-processing parameters live in audio_utils.py
* 🧠 VAD returns speech segments + pauses; tune thresholds/padding
* ⏸️ Cut-planning respects min_chunk_sec, max_chunk_sec, optional target_chunk_sec, and pause_threshold_ms
* ✂️ Export via pydub/ffmpeg → cfg.output_fmt
* 🔐 ASR: move credentials to env vars (ASR_URL, ASR_USER, ASR_PASS)

---

## 🧪 Tests

pytest -q

---

## 🛡 Legal & credits

* 🔗 We link to third-party audio; we do not rehost copyrighted material.
* 📝 Short text excerpts are for demonstration/education with clear attribution.
* 🙏 Credit: Ali Bandari and Bplus Podcast (بی‌پلاس).
* License: MIT © 2025 Sepehr Amooeinejad 
  SPDX-License-Identifier: MIT

## 🙌 Acknowledgements

* 🧠 Silero VAD authors
* 🎧 torchaudio & pydub maintainers


Happy slicing! ✂️🎧
