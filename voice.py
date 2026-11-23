# voice.py
# Local voice layer for EngineerBot: speech-to-text with faster-whisper and
# text-to-speech with Piper. Both run on-device, so voice data never leaves the machine.

import io
import os
import re
import wave

from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download
from piper import PiperVoice

# Speech-to-text settings. int8 keeps the Whisper model small and fast on CPU.
STT_MODEL = os.getenv("ENGINEERBOT_STT_MODEL", "base.en")
STT_DEVICE = os.getenv("ENGINEERBOT_STT_DEVICE", "cpu")
STT_COMPUTE_TYPE = os.getenv("ENGINEERBOT_STT_COMPUTE_TYPE", "int8")

# Text-to-speech settings. The Piper voice is downloaded once into ./voices.
TTS_VOICE = os.getenv("ENGINEERBOT_TTS_VOICE", "en_US-lessac-medium")
VOICES_DIR = os.getenv("ENGINEERBOT_VOICES_DIR", "./voices")
PIPER_VOICES_REPO = "rhasspy/piper-voices"

# Engineering vocabulary passed to Whisper so units are transcribed correctly.
STT_PROMPT = "Solar systems, turbines, batteries, inverters, kW, kWh, MW, Ah."


def load_stt_model() -> WhisperModel:
    return WhisperModel(STT_MODEL, device=STT_DEVICE, compute_type=STT_COMPUTE_TYPE)


def transcribe(model: WhisperModel, audio: bytes) -> str:
    """Turn recorded audio (WAV/MP3/WebM bytes) into text. Returns "" for silence."""
    segments, _ = model.transcribe(
        io.BytesIO(audio),
        language="en",
        beam_size=1,
        vad_filter=True,  # skip silence so empty recordings don't produce hallucinated text
        initial_prompt=STT_PROMPT,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def _voice_files(name: str) -> tuple[str, str]:
    """Return local paths of the Piper voice model, downloading them on first use."""
    lang, rest = name.split("_", 1)            # "en", "US-lessac-medium"
    region, speaker, quality = rest.split("-")  # "US", "lessac", "medium"
    prefix = f"{lang}/{lang}_{region}/{speaker}/{quality}/{name}"
    paths = [
        hf_hub_download(PIPER_VOICES_REPO, prefix + ext, local_dir=VOICES_DIR)
        for ext in (".onnx", ".onnx.json")
    ]
    return paths[0], paths[1]


def load_tts_voice() -> PiperVoice:
    model_path, config_path = _voice_files(TTS_VOICE)
    return PiperVoice.load(model_path, config_path=config_path)


def speakable(text: str) -> str:
    """Strip markdown and emoji so the voice reads the answer, not the formatting."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)          # code blocks
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)        # links -> label
    text = re.sub(r"[*_`#>|]+", " ", text)                      # markdown symbols
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)         # bullet markers
    text = re.sub(r"[^\x00-ɏ\s]", " ", text)               # emoji / symbols
    return re.sub(r"\s+", " ", text).strip()


def synthesize(voice: PiperVoice, text: str) -> bytes:
    """Turn text into WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(speakable(text), wav_file)
    return buf.getvalue()
