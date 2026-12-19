"""
Whisper transcription test with a synthesized WAV audio file.
"""
import os
import sys
import wave
import struct
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.asr.transcriber import WhisperTranscriber
from src.config import TEMP_DIR


def generate_sample_wav(file_path: str, duration_sec: int = 2, sample_rate: int = 16000):
    """Generates a simple tone WAV file for ASR pipeline verification."""
    with wave.open(file_path, "w") as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)

        frequency = 440.0  # A4 tone
        total_samples = int(duration_sec * sample_rate)
        for i in range(total_samples):
            value = int(32767.0 * 0.1 * math.sin(2.0 * math.pi * frequency * (i / sample_rate)))
            data = struct.pack('<h', value)
            wav_file.writeframesraw(data)


def main():
    test_audio_path = str(TEMP_DIR / "test_whisper_tone.wav")
    print(f"Generating test audio at {test_audio_path}...")
    generate_sample_wav(test_audio_path)

    print("Initializing Whisper base model on CPU...")
    transcriber = WhisperTranscriber(model_name="base", device="cpu")
    
    print("Transcribing test audio...")
    result = transcriber.transcribe_file(test_audio_path)
    
    print("Whisper transcription result:")
    print(f"- Detected Language: {result.get('language')}")
    print(f"- Duration: {result.get('duration')}s")
    print(f"- Transcription Time: {result.get('transcription_time_sec')}s")
    print("[PASS] Whisper transcription pipeline completed successfully!")


if __name__ == "__main__":
    main()
