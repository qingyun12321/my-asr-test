#!/usr/bin/env python3
"""
Listen to microphone or system audio, detect speech with VAD, run speaker
identification + offline ASR, and save results to ./output.
"""

import argparse
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

try:
    import sounddevice as sd
except ImportError as exc:
    print("Please install sounddevice first: pip install sounddevice")
    raise SystemExit(1) from exc

try:
    import sherpa_onnx
except ImportError:
    # Optional fallback to a local sherpa-onnx checkout.
    repo_root = Path(__file__).resolve().parents[1] / "sherpa-onnx" / "sherpa-onnx" / "python"
    if (repo_root / "sherpa_onnx").is_dir():
        sys.path.insert(0, str(repo_root))
        import sherpa_onnx  # type: ignore
    else:
        raise


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = (SCRIPT_DIR / "models").resolve()
DEFAULT_SPEAKER_FILE = SCRIPT_DIR / "speaker.txt"
DEFAULT_ENROLL_DIR = SCRIPT_DIR / "data" / "enroll"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output"


def register_non_streaming_asr_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tokens",
        type=str,
        default="sherpa-onnx-paraformer-zh-2024-03-09/tokens.txt",
        help="Path to tokens.txt",
    )

    parser.add_argument("--encoder", default="", type=str, help="Transducer encoder")
    parser.add_argument("--decoder", default="", type=str, help="Transducer decoder")
    parser.add_argument("--joiner", default="", type=str, help="Transducer joiner")

    parser.add_argument(
        "--paraformer",
        default="sherpa-onnx-paraformer-zh-2024-03-09/model.onnx",
        type=str,
        help="Paraformer model.onnx",
    )
    parser.add_argument("--wenet-ctc", default="", type=str, help="WeNet CTC model.onnx")

    parser.add_argument("--whisper-encoder", default="", type=str, help="Whisper encoder")
    parser.add_argument("--whisper-decoder", default="", type=str, help="Whisper decoder")
    parser.add_argument(
        "--whisper-language",
        default="",
        type=str,
        help="Whisper language (e.g., en, zh). Empty means auto",
    )
    parser.add_argument(
        "--whisper-task",
        default="transcribe",
        choices=["transcribe", "translate"],
        type=str,
        help="Whisper task",
    )
    parser.add_argument(
        "--whisper-tail-paddings",
        default=-1,
        type=int,
        help="Whisper tail paddings; -1 uses default",
    )

    parser.add_argument(
        "--decoding-method",
        type=str,
        default="greedy_search",
        help="greedy_search or modified_beam_search (transducer only)",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=80,
        help="Feature dimension expected by the model",
    )
    parser.add_argument("--sense-voice", default="", type=str, help="SenseVoice model")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    register_non_streaming_asr_model_args(parser)

    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
        help="Base directory for model files",
    )
    parser.add_argument(
        "--speaker-file",
        type=str,
        default=str(DEFAULT_SPEAKER_FILE),
        help="Path to speaker.txt",
    )
    parser.add_argument(
        "--enroll-dir",
        type=str,
        default=str(DEFAULT_ENROLL_DIR),
        help="Directory for enrollment wav/flac files",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="wespeaker_zh_cnceleb_resnet34.onnx",
        help="Speaker embedding model path",
    )
    parser.add_argument(
        "--silero-vad-model",
        type=str,
        default="silero_vad.onnx",
        help="Path to silero_vad.onnx",
    )
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=1,
        help="Number of threads for neural network computation",
    )
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument(
        "--provider",
        type=str,
        default="cpu",
        help="Valid values: cpu, cuda, coreml",
    )

    parser.add_argument(
        "--input-source",
        choices=["mic", "system"],
        default="mic",
        help="Audio source",
    )
    parser.add_argument(
        "--input-device",
        type=str,
        default="",
        help="Input device index or name substring",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio devices and exit",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate for input, VAD, and ASR",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=1,
        help="Input channels; audio is downmixed to mono",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="",
        help="Output file name (relative to output dir unless absolute)",
    )
    parser.add_argument(
        "--regenerate-speaker-file",
        action="store_true",
        help="Regenerate speaker.txt from enroll dir",
    )

    return parser.parse_args()


def resolve_path(base_dir: Path, path_str: str) -> str:
    if not path_str:
        return ""
    path = Path(path_str)
    if not path.is_absolute():
        path = base_dir / path
    return str(path)


def assert_file_exists(filename: str) -> None:
    if not Path(filename).is_file():
        raise FileNotFoundError(
            f"{filename} does not exist. Check your model paths."
        )


def create_recognizer(args: argparse.Namespace) -> sherpa_onnx.OfflineRecognizer:
    if args.encoder:
        assert not args.paraformer
        assert not args.wenet_ctc
        assert not args.whisper_encoder
        assert not args.whisper_decoder

        assert_file_exists(args.encoder)
        assert_file_exists(args.decoder)
        assert_file_exists(args.joiner)

        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=args.encoder,
            decoder=args.decoder,
            joiner=args.joiner,
            tokens=args.tokens,
            num_threads=args.num_threads,
            sample_rate=args.sample_rate,
            feature_dim=args.feature_dim,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.paraformer:
        assert not args.wenet_ctc
        assert not args.whisper_encoder
        assert not args.whisper_decoder

        assert_file_exists(args.paraformer)

        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=args.paraformer,
            tokens=args.tokens,
            num_threads=args.num_threads,
            sample_rate=args.sample_rate,
            feature_dim=args.feature_dim,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.wenet_ctc:
        assert not args.whisper_encoder
        assert not args.whisper_decoder

        assert_file_exists(args.wenet_ctc)

        recognizer = sherpa_onnx.OfflineRecognizer.from_wenet_ctc(
            model=args.wenet_ctc,
            tokens=args.tokens,
            num_threads=args.num_threads,
            sample_rate=args.sample_rate,
            feature_dim=args.feature_dim,
            decoding_method=args.decoding_method,
            debug=args.debug,
        )
    elif args.whisper_encoder:
        assert_file_exists(args.whisper_encoder)
        assert_file_exists(args.whisper_decoder)

        recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=args.whisper_encoder,
            decoder=args.whisper_decoder,
            tokens=args.tokens,
            num_threads=args.num_threads,
            decoding_method=args.decoding_method,
            debug=args.debug,
            language=args.whisper_language,
            task=args.whisper_task,
            tail_paddings=args.whisper_tail_paddings,
        )
    elif args.sense_voice:
        assert_file_exists(args.sense_voice)
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=args.sense_voice,
            tokens=args.tokens,
            num_threads=args.num_threads,
            use_itn=True,
            debug=args.debug,
        )
    else:
        raise ValueError("Please specify at least one ASR model")

    return recognizer


def load_speaker_embedding_model(args: argparse.Namespace) -> sherpa_onnx.SpeakerEmbeddingExtractor:
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=args.embedding_model,
        num_threads=args.num_threads,
        debug=args.debug,
        provider=args.provider,
    )
    if not config.validate():
        raise ValueError(f"Invalid config. {config}")
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)


def load_speaker_file(speaker_file: str) -> Dict[str, List[str]]:
    if not Path(speaker_file).is_file():
        raise FileNotFoundError(f"speaker file not found: {speaker_file}")

    ans: Dict[str, List[str]] = defaultdict(list)
    with open(speaker_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"Invalid line: {line}")
            speaker_name, filename = fields
            ans[speaker_name].append(filename)
    return ans


def load_audio(filename: str) -> Tuple[np.ndarray, int]:
    data, sample_rate = sf.read(filename, always_2d=True, dtype="float32")
    data = data[:, 0]
    samples = np.ascontiguousarray(data)
    return samples, sample_rate


def compute_speaker_embedding(
    filenames: List[str],
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
) -> np.ndarray:
    if not filenames:
        raise ValueError("filenames is empty")

    ans = None
    for filename in filenames:
        samples, sample_rate = load_audio(filename)
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
        stream.input_finished()

        if not extractor.is_ready(stream):
            raise RuntimeError(f"Extractor is not ready for {filename}")
        embedding = np.array(extractor.compute(stream))
        if ans is None:
            ans = embedding
        else:
            ans += embedding

    return ans / len(filenames)


def parse_speaker_name(path: Path) -> str:
    stem = path.stem
    for sep in ("-", "_"):
        if sep in stem:
            return stem.split(sep)[0]
    return stem


def generate_speaker_file(enroll_dir: Path, speaker_file: Path) -> None:
    enroll_dir = enroll_dir.resolve()
    if not enroll_dir.is_dir():
        raise FileNotFoundError(f"Enroll dir not found: {enroll_dir}")

    wav_files = sorted(
        [*enroll_dir.glob("*.wav"), *enroll_dir.glob("*.flac")]
    )
    if not wav_files:
        raise FileNotFoundError(f"No wav/flac files found in {enroll_dir}")

    lines = []
    for wav_path in wav_files:
        name = parse_speaker_name(wav_path)
        lines.append(f"{name} {wav_path.resolve()}")

    speaker_file.parent.mkdir(parents=True, exist_ok=True)
    with open(speaker_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def prepare_output_file(output_dir: Path, output_file: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_file:
        out_path = Path(output_file)
        if not out_path.is_absolute():
            out_path = output_dir / out_path
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"asr_{ts}.txt"
    return out_path


def list_devices() -> None:
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        name = d.get("name", "")
        in_ch = d.get("max_input_channels", 0)
        out_ch = d.get("max_output_channels", 0)
        print(f"{i}: {name} (in={in_ch}, out={out_ch})")
    default_in, default_out = sd.default.device
    print(f"default input: {default_in}, default output: {default_out}")


def find_system_audio_device(devices: List[dict]) -> int:
    keywords = ("monitor", "loopback", "stereo mix", "what u hear", "mix")
    for i, d in enumerate(devices):
        name = str(d.get("name", "")).lower()
        if d.get("max_input_channels", 0) <= 0:
            continue
        if any(k in name for k in keywords):
            return i
    return -1


def resolve_input_device(
    input_source: str, input_device: str, devices: List[dict]
) -> int:
    if input_device:
        if input_device.isdigit():
            idx = int(input_device)
            if 0 <= idx < len(devices):
                return idx
            raise ValueError(f"Invalid input device index: {input_device}")
        for i, d in enumerate(devices):
            if input_device.lower() in str(d.get("name", "")).lower():
                return i
        raise ValueError(f"Input device not found: {input_device}")

    if input_source == "mic":
        idx = sd.default.device[0]
        if idx is None or idx < 0:
            raise RuntimeError("No default input device found")
        return idx

    idx = find_system_audio_device(devices)
    if idx < 0:
        raise RuntimeError(
            "System audio device not found. Use --list-devices and --input-device."
        )
    return idx


def main() -> None:
    args = get_args()

    if args.list_devices:
        list_devices()
        return

    model_dir = Path(args.model_dir).resolve()
    args.silero_vad_model = resolve_path(model_dir, args.silero_vad_model)
    args.embedding_model = resolve_path(model_dir, args.embedding_model)
    if args.tokens:
        args.tokens = resolve_path(model_dir, args.tokens)
    if args.encoder:
        args.encoder = resolve_path(model_dir, args.encoder)
    if args.decoder:
        args.decoder = resolve_path(model_dir, args.decoder)
    if args.joiner:
        args.joiner = resolve_path(model_dir, args.joiner)
    if args.paraformer:
        args.paraformer = resolve_path(model_dir, args.paraformer)
    if args.wenet_ctc:
        args.wenet_ctc = resolve_path(model_dir, args.wenet_ctc)
    if args.whisper_encoder:
        args.whisper_encoder = resolve_path(model_dir, args.whisper_encoder)
    if args.whisper_decoder:
        args.whisper_decoder = resolve_path(model_dir, args.whisper_decoder)
    if args.sense_voice:
        args.sense_voice = resolve_path(model_dir, args.sense_voice)

    assert_file_exists(args.silero_vad_model)
    assert_file_exists(args.embedding_model)

    speaker_file = Path(args.speaker_file)
    enroll_dir = Path(args.enroll_dir)
    if args.regenerate_speaker_file or not speaker_file.is_file():
        generate_speaker_file(enroll_dir, speaker_file)

    recognizer = create_recognizer(args)
    extractor = load_speaker_embedding_model(args)

    speaker_map = load_speaker_file(str(speaker_file))
    manager = sherpa_onnx.SpeakerEmbeddingManager(extractor.dim)
    for name, filename_list in speaker_map.items():
        embedding = compute_speaker_embedding(filename_list, extractor)
        status = manager.add(name, embedding)
        if not status:
            raise RuntimeError(f"Failed to register speaker {name}")

    vad_config = sherpa_onnx.VadModelConfig()
    vad_config.silero_vad.model = args.silero_vad_model
    vad_config.silero_vad.min_silence_duration = 0.25
    vad_config.silero_vad.min_speech_duration = 0.25
    vad_config.sample_rate = args.sample_rate
    if not vad_config.validate():
        raise ValueError("Errors in VAD config")

    window_size = vad_config.silero_vad.window_size
    vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=100)

    samples_per_read = int(0.1 * args.sample_rate)
    buffer = np.zeros(0, dtype=np.float32)

    devices = sd.query_devices()
    if not devices:
        raise RuntimeError("No audio devices found")
    device_idx = resolve_input_device(args.input_source, args.input_device, devices)
    device_name = devices[device_idx].get("name", "")
    print(f"Using input device {device_idx}: {device_name}")

    output_path = prepare_output_file(Path(args.output_dir), args.output_file)
    print(f"Saving results to {output_path}")
    print("Started! Press Ctrl+C to stop.")

    idx = 0
    with open(output_path, "a", encoding="utf-8") as out_f:
        with sd.InputStream(
            channels=args.channels,
            dtype="float32",
            samplerate=args.sample_rate,
            blocksize=samples_per_read,
            device=device_idx,
        ) as stream:
            while True:
                samples, _ = stream.read(samples_per_read)
                if samples.ndim > 1:
                    samples = samples.mean(axis=1)
                samples = np.asarray(samples, dtype=np.float32).reshape(-1)
                buffer = np.concatenate([buffer, samples])

                while len(buffer) >= window_size:
                    vad.accept_waveform(buffer[:window_size])
                    buffer = buffer[window_size:]

                while not vad.empty():
                    if len(vad.front.samples) < 0.5 * args.sample_rate:
                        vad.pop()
                        continue

                    stream_spk = extractor.create_stream()
                    stream_spk.accept_waveform(
                        sample_rate=args.sample_rate, waveform=vad.front.samples
                    )
                    stream_spk.input_finished()
                    embedding = np.array(extractor.compute(stream_spk))
                    name = manager.search(embedding, threshold=args.threshold)
                    if not name:
                        name = "unknown"

                    asr_stream = recognizer.create_stream()
                    asr_stream.accept_waveform(
                        sample_rate=args.sample_rate, waveform=vad.front.samples
                    )
                    recognizer.decode_stream(asr_stream)
                    text = asr_stream.result.text.strip()

                    vad.pop()

                    timestamp = datetime.utcnow().isoformat() + "Z"
                    line = f"{timestamp}\t{idx}\t{name}\t{text}"
                    print(line)
                    out_f.write(line + "\n")
                    out_f.flush()
                    idx += 1


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCaught Ctrl+C. Exiting.")
