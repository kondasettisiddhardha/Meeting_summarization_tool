import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.asr.transcriber import WhisperTranscriber
from src.asr.diarizer import SpeakerDiarizer

audio_path = "temp/2 person.mp3"
transcriber = WhisperTranscriber("base")
res = transcriber.transcribe_file(audio_path)

print(f"Total Segments: {len(res['segments'])}")
for seg in res["segments"]:
    print(f"[{seg['start']:.1f} -> {seg['end']:.1f}] {seg['text']}")

diarizer = SpeakerDiarizer()
print("\n--- Auto-Detect Diarization ---")
out_auto = diarizer.diarize(audio_path, res["segments"], num_speakers=None)
print("Auto-detected speakers:", out_auto["speakers"])

print("\n--- 2-Speaker Diarization ---")
out_2 = diarizer.diarize(audio_path, res["segments"], num_speakers=2)
print("2-speakers result:", out_2["speakers"])
for s in out_2["segments"]:
    print(f"[{s['start']:.1f} -> {s['end']:.1f}] {s['speaker']} ({s.get('gender')}, pitch={s.get('pitch_hz')}Hz): {s['text']}")
