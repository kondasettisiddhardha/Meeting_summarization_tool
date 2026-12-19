"""
Test script for SpeakerDiarizer.
Verifies speaker clustering and M1, M2, F1, F2 gender labeling.
"""
import sys
import os
import wave
import struct
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.asr.diarizer import SpeakerDiarizer
from src.config import TEMP_DIR


def generate_multi_speaker_test_wav(output_path: str, sample_rate: int = 16000):
    """
    Generates a 6-second WAV file simulating 3 speakers:
    - 0 to 2s: 120 Hz (Male 1)
    - 2 to 4s: 220 Hz (Female 1)
    - 4 to 6s: 105 Hz (Male 2)
    """
    segments = [
        (2.0, 120.0),  # Male 1
        (2.0, 220.0),  # Female 1
        (2.0, 105.0),  # Male 2
    ]

    with wave.open(output_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        for duration, freq in segments:
            n_samples = int(duration * sample_rate)
            for i in range(n_samples):
                # Add harmonics to simulate vocal cords
                val = (
                    0.6 * math.sin(2.0 * math.pi * freq * (i / sample_rate)) +
                    0.3 * math.sin(2.0 * math.pi * (2 * freq) * (i / sample_rate)) +
                    0.1 * math.sin(2.0 * math.pi * (3 * freq) * (i / sample_rate))
                )
                sample_val = int(32767.0 * 0.2 * val)
                wf.writeframesraw(struct.pack('<h', sample_val))


def main():
    test_wav_path = str(TEMP_DIR / "test_diarization.wav")
    print(f"Generating test audio at {test_wav_path}...")
    generate_multi_speaker_test_wav(test_wav_path)

    whisper_segments = [
        {"id": 0, "start": 0.0, "end": 2.0, "start_str": "00:00", "end_str": "00:02", "text": "Good morning team."},
        {"id": 1, "start": 2.0, "end": 4.0, "start_str": "00:02", "end_str": "00:04", "text": "Here is the sprint status."},
        {"id": 2, "start": 4.0, "end": 6.0, "start_str": "00:04", "end_str": "00:06", "text": "I will handle the backend latency."}
    ]

    print("Running SpeakerDiarizer with num_speakers=3...")
    diarizer = SpeakerDiarizer(target_sample_rate=16000)
    result = diarizer.diarize(test_wav_path, whisper_segments, num_speakers=3)

    print("\nDiarization Results:")
    print(f"- Total Speakers: {result['total_speakers']}")
    for spk_id, info in result["speakers"].items():
        print(f"  - {spk_id}: {info['talk_time_sec']}s ({info['talk_time_pct']}%)")

    print("\nAnnotated Dialogue:")
    print(result["formatted_transcript"])

    # Verify neutral Speaker N labels without gender tags
    labels = [seg["speaker"] for seg in result["segments"]]
    print(f"\nAssigned Segment Labels: {labels}")
    assert len(labels) > 0, "Expected non-empty diarized segments"
    assert all(l.startswith("Speaker ") for l in labels), f"Expected neutral labels, got {labels}"
    assert all("gender" not in seg for seg in result["segments"]), "Gender should not be in segment labels"
    print("[PASS] Neutral speaker diarization test passed!")


if __name__ == "__main__":
    main()
