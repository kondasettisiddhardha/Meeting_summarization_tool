import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import re
from src.nlp.textrank import TextRankSummarizer

dialogue = """
M1: Did you send in your application?
M1: I literally just finished my MIT one.
F1: You?
M1: Same.
M1: You imagine if people had gone in.
F1: And Ned?
M1: Yeah, but we have to get scholarships so that we could actually go.
M1: Come on, you got the scores and the grades and...
M1: You think I'm being too pragmatic?
M1: No, no, no, no.
F1: Well, kind of.
F1: That's okay.
M1: That's one of my favorite things about you.
F1: Really?
F1: Yeah.
M1: Well, what are your other favorite things?
M1: I love your relentless optimism.
M1: Yeah, I am a glass half full kind of girl.
M1: I really like how you're a people person.
M1: I love people.
F1: I love people.
M1: I love them so much.
"""

CHITCHAT_PATTERNS = [
    r"^(?:no,?\s*)+$",
    r"^(?:yeah,?\s*)+$",
    r"^(?:okay|same|really\??|well,?\s*kind of|that's okay|sure|right)\.?$",
    r"^i love (?:people|them).*",
    r"^you\??$",
    r"^and [a-z]+\??$",
]

lines = [l.strip() for l in dialogue.strip().split("\n") if l.strip()]
filtered = []
for line in lines:
    parts = line.split(":", 1)
    speaker = parts[0].strip() if len(parts) > 1 else ""
    text = parts[1].strip() if len(parts) > 1 else line
    
    # Check if chitchat
    is_chitchat = False
    for pat in CHITCHAT_PATTERNS:
        if re.match(pat, text.lower()):
            is_chitchat = True
            break
            
    if not is_chitchat and len(text.split()) >= 4:
        filtered.append(f"{speaker}: {text}")

print("FILTERED INFORMATIVE LINES:")
for f in filtered:
    print(" ", f)
