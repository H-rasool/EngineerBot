import io
import os
import sys
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import voice  # noqa: E402


def test_speakable_strips_markdown_and_emoji():
    text = "✅ **EngineerBot:**\n- Use `3` inverters\n- See [the notes](http://x)"
    assert voice.speakable(text) == "EngineerBot: Use 3 inverters See the notes"


@pytest.fixture(scope="module")
def tts():
    return voice.load_tts_voice()


@pytest.fixture(scope="module")
def stt():
    return voice.load_stt_model()


def test_synthesize_returns_valid_wav(tts):
    audio = voice.synthesize(tts, "Hello from EngineerBot.")
    with wave.open(io.BytesIO(audio)) as wav:
        assert wav.getnframes() / wav.getframerate() > 0.5  # at least half a second of speech


def test_round_trip_speech_to_text(tts, stt):
    question = "How many batteries did we specify for backup?"
    heard = voice.transcribe(stt, voice.synthesize(tts, question)).lower()
    for word in ("how many", "batteries", "backup"):
        assert word in heard, heard


def test_silence_transcribes_to_empty(stt):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000 * 2)  # 2 seconds of silence
    assert voice.transcribe(stt, buf.getvalue()) == ""
