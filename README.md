# Massive - Auto Speech Editor


Massive is an open-source Local browser-based video editor for removing long speech pauses and repeated words or phrases across ordered video clips. Uses Faster-Whisper, FFmpeg and optional NVIDIA acceleration. Original recordings are not modified.


## Setup (Linux)

Coming soon ... 

## Setup (Windows)

Install Python 3.12 (64-bit) from https://www.python.org/downloads/ and enable the Python launcher during installation. Open Command Prompt in this folder and run:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

Alternatively, double-click `Start.cmd` after installing Python. It creates the virtual environment and installs dependencies. No compiled executable is included.

The browser opens at http://127.0.0.1:8766. Keep the terminal open; Ctrl+C stops the server. First use requires internet access to download the Whisper small model. FFmpeg is supplied by imageio-ffmpeg.

## Usage

Import clips, arrange them in order, select the language and pause threshold (default 2 seconds), and run AI Auto Edit. Review the merged preview before downloading. The final MP4 is held in server RAM; source copies and intermediate segments use temporary disk space.

## GPU support

For NVIDIA CUDA transcription, install compatible CUDA 12 and cuDNN 9 runtime libraries and make them available on PATH. Update NVIDIA drivers. The app attempts CUDA with INT8/FP16, then CPU with INT8. FFmpeg attempts NVENC independently, falling back to libx264. WebGPU is not used.

## Limitations

Prototype: exact repeated words/phrases are heuristics, not reliable mispronunciation detection. Intentional repetitions may be removed. Review every edit. No individual cut undo. Output uses first clip dimensions and frame rate, H.264/AAC SDR 8-bit; HDR, variable frame rates, rotation and multichannel audio are not reliably preserved. Large projects can exhaust RAM; crashes may leave temporary files. Windows/GPU end-to-end behavior has not been verified. Dependency ranges are not a tested lockfile.

## For Contributors

`app.py` is the Flask web server: it serves the UI, checks the per-session API key, receives uploads and runs edits on a background thread. `worker.py` is the processing pipeline and never imports Flask: Faster-Whisper transcription, cut planning (pauses and repeats) and FFmpeg rendering. `web/` is the browser UI in plain HTML, CSS and JavaScript (`index.html`, `style.css`, `app.js`). `requirements.txt` lists Python dependencies. `Start.cmd` is an optional plain-text Windows launcher. `.gitignore` excludes environments, generated media, binaries, caches and local secrets. No license has been selected; choose one before distributing if desired.
