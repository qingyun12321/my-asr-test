# my-asr

Offline speaker identification + VAD + ASR pipeline based on sherpa-onnx.
It can listen to microphone input or system audio output (loopback/monitor).

## Setup (uv)

```bash
uv venv .venv
uv pip install -r requirements.txt
```

## WSL2 Audio Dependencies

If you see `OSError: PortAudio library not found`, install system packages:

```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev libportaudio2 libasound2-dev
```

## Models

All models live in `../models` by default. You must provide:

- Speaker embedding model (default: `wespeaker_zh_cnceleb_resnet34.onnx`)
- Silero VAD model (`silero_vad.onnx`)

ASR defaults to the Paraformer model in:

- `sherpa-onnx-paraformer-zh-2024-03-09/model.onnx`
- `sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt`

You can override embedding model with `--embedding-model`.
You can override ASR with `--paraformer` / `--tokens` (or other ASR model args).
Relative model paths are resolved under `--model-dir` (default: `../models`).

## Enrollment (speaker.txt)

Enrollment audio files live in `./data/enroll`. If `speaker.txt` does not
exist, `run.py` auto-generates it by parsing the speaker name from the file
stem (e.g., `fangjun-sr-1.wav` -> `fangjun`).

To force regeneration:

```bash
python run.py --regenerate-speaker-file ...
```

## Run

Microphone input:

```bash
python run.py \
  --silero-vad-model silero_vad.onnx
```

System audio (loopback/monitor):

```bash
python run.py --list-devices
python run.py \
  --input-source system \
  --input-device "<device name substring or index>" \
  --silero-vad-model silero_vad.onnx
```

If system audio is not found automatically, use `--list-devices` and pick the
monitor/loopback device (often contains "Monitor" or "Loopback" in the name).

## Output

Results are printed to the console and appended to a text file in `./output`.
Each line contains:

```
<utc_timestamp>    <index>    <speaker>    <text>
```
