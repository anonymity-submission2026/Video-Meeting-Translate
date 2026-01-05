### Denoising — Transcribe, Translate, and TTS for Dialogues

This project processes a two-speaker recording: transcribes speech, optionally translates to Chinese, and synthesizes dialogue audio. Choose from three pipelines by setting the `METHOD` variable in your `.env`.

### Pipelines
- **Method A**: Google STT → optional CN translation → Google TTS (neutral voices)
- **Method B**: Google STT → optional CN translation → gender detection → Google TTS (gendered voices)
- **Method C**: Google STT → optional CN translation → XTTS‑v2 cloning (speaker‑conditioned TTS)

Outputs are written under `_data/output/MethodA|MethodB|MethodC/`.

### Quickstart
1. Install Python 3.10+ and [FFmpeg](https://ffmpeg.org/) (recommended for media handling).
2. Create and activate a virtual environment, then install deps:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows PowerShell
   pip install -r requirements.txt
   ```
3. Create `.env` (copy from `.env.example`). Most users only change `METHOD`:
   - `METHOD`: `a`, `b`, or `c`
   - `BUCKET_NAME`: your GCS bucket
   - `VIDEO_INPUT_FILEPATH`: filename in `_data/input/` (e.g., `meeting-segment.mp4`) or an absolute path
   - Optional: `MAX_SEGMENT_LENGTH`, `SPLIT_ON_SENTENCES`
   - Auth: `GOOGLE_APPLICATION_CREDENTIALS` → path to your service account JSON
4. Place your media file in `_data/input/` (or use an absolute path) and run:
   ```bash
   python main.py
   ```

### Notes
- Need tp add `.env` and `config/service-account-key-file.json`.
- If you see “Input file not found”, ensure `VIDEO_INPUT_FILEPATH` is correct or located in `_data/input/`.
- If Google auth errors occur, confirm `GOOGLE_APPLICATION_CREDENTIALS` points to a valid JSON and the service account has access to `BUCKET_NAME`.

### Directory Layout
- `_data/input/`: local media files (not committed)
- `_data/output/`: generated reports, JSON, and TTS (not committed)
- `services/`, `tasks/`: pipeline implementation


