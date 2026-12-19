"""
Meeting Minutes (MOM) & Comparison Report Generator.
Exports polished, navy/teal/mint-themed reports to:
  - PDF via HTML + headless Chromium (Playwright / Chrome CLI) with native HarfBuzz
    complex-script shaping (Hindi Devanagari, Urdu Arabic RTL), per-page footers, and
    fpdf2 + uharfbuzz fallback
  - Word (.docx) with explicit w:ascii/w:hAnsi/w:cs Noto fonts, <w:bidi/> RTL, cantSplit
    table rows, and per-page Word footer fields
  - Markdown
Automatically skips any section that has no content and never embeds comparison metrics
in the MOM report (comparison reports are exported via separate methods).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import html
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.config import FONTS_DIR


_SCRIPT_SPLIT_RE = re.compile(
    r"([\u0900-\u097F]+|[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+)"
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HAS_RTL_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_WORD_MATCH_RE = re.compile(r"[^\W_]{3,}|[\u0900-\u097F]{2,}|[\u0600-\u06FF]{2,}", re.UNICODE)

_LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English (EN)",
    "hi": "Hindi (HI)",
    "ur": "Urdu (UR)",
    "mr": "Marathi (MR)",
    "ta": "Tamil (TA)",
    "te": "Telugu (TE)",
    "bn": "Bengali (BN)",
    "es": "Spanish (ES)",
    "fr": "French (FR)",
    "de": "German (DE)",
    "ar": "Arabic (AR)",
    "pt": "Portuguese (PT)",
    "it": "Italian (IT)",
    "ja": "Japanese (JA)",
    "ko": "Korean (KO)",
    "zh": "Chinese (ZH)",
    "ru": "Russian (RU)",
}

_BREVORA_LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 36 36" fill="none">
  <rect width="36" height="36" rx="9" fill="#14B8A6"/>
  <rect x="8" y="13" width="3.2" height="10" rx="1.6" fill="#0B1F3A"/>
  <rect x="13.5" y="8" width="3.2" height="20" rx="1.6" fill="#FFFFFF"/>
  <rect x="19" y="11" width="3.2" height="14" rx="1.6" fill="#D1FAE5"/>
  <rect x="24.5" y="15" width="3.2" height="6" rx="1.6" fill="#0B1F3A"/>
</svg>"""


def _format_duration_human(sec: Any) -> str:
    try:
        total = max(0, int(round(float(sec or 0))))
    except (TypeError, ValueError):
        return "0s"
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def _format_mm_ss(sec: Any) -> str:
    """Format seconds cleanly as mm:ss."""
    try:
        total = max(0, int(round(float(sec or 0))))
    except (TypeError, ValueError):
        return "00:00"
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _abbreviate_tz_name(raw_name: Optional[str], local_dt: datetime) -> str:
    """Convert verbose OS timezone labels like 'India Standard Time' to short labels like 'IST'."""
    name = (raw_name or "").strip()
    if name:
        if len(name) <= 6 and " " not in name:
            return name
        words = [w for w in name.split() if w and w[0].isalpha()]
        if len(words) >= 2:
            return "".join(w[0].upper() for w in words)
        return name
    offset = local_dt.utcoffset()
    if offset is None:
        return "Local"
    total_mins = int(offset.total_seconds() // 60)
    if total_mins == 0:
        return "UTC"
    sign = "+" if total_mins >= 0 else "-"
    abs_m = abs(total_mins)
    h, m = divmod(abs_m, 60)
    return f"UTC{sign}{h:02d}:{m:02d}" if m else f"UTC{sign}{h:02d}"


def _format_datetime_human(
    iso_str: Optional[str],
    tz_offset_minutes: Optional[int] = None,
    tz_label: Optional[str] = None,
) -> str:
    """Format an ISO timestamp in the user's local timezone with timezone abbreviation."""
    if not iso_str:
        return ""
    try:
        raw = str(iso_str).strip()
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if tz_offset_minutes is not None:
            target_tz = timezone(
                timedelta(minutes=-int(tz_offset_minutes)),
                name=(tz_label or "Local"),
            )
            local_dt = dt.astimezone(target_tz)
            abbr = _abbreviate_tz_name(tz_label, local_dt)
        else:
            local_dt = dt.astimezone()
            abbr = _abbreviate_tz_name(tz_label or local_dt.tzname(), local_dt)
        return f"{local_dt.strftime('%b %d, %Y · %I:%M %p')} {abbr}".strip()
    except Exception:
        return str(iso_str)


def _format_language_human(code: Optional[str]) -> str:
    clean = str(code or "en").strip().lower()
    return _LANGUAGE_NAMES.get(clean, clean.upper())


def _is_rtl_text(text: str, language: Optional[str] = None) -> bool:
    """Return True when text contains Arabic/Urdu characters or uses an RTL language."""
    raw = str(text or "").strip()
    if _HAS_RTL_RE.search(raw):
        return True
    lang = (language or "").strip().lower()
    return lang in {"ur", "ar"} and bool(raw) and not raw.isascii()


def _detect_primary_script(text: str, language: Optional[str] = None) -> str:
    raw = str(text or "")
    if _HAS_RTL_RE.search(raw):
        return "arab"
    if _DEVANAGARI_RE.search(raw):
        return "deva"
    lang = (language or "").strip().lower()
    if lang in {"ur", "ar"}:
        return "arab"
    if lang in {"hi", "mr", "ne", "sa"}:
        return "deva"
    return "latin"


def _format_html_runs(text: str, language: Optional[str] = None) -> Tuple[str, str]:
    """
    Split text into script-tagged HTML spans (Devanagari, Arabic/Urdu, Latin)
    and determine block direction ('rtl' or 'ltr').
    """
    raw = str(text or "")
    dir_attr = "rtl" if _is_rtl_text(raw, language) else "ltr"
    parts = _SCRIPT_SPLIT_RE.split(raw)
    rendered: List[str] = []
    for part in parts:
        if not part:
            continue
        escaped = html.escape(part)
        if _HAS_RTL_RE.search(part):
            rendered.append(f'<span class="run-arab" dir="rtl">{escaped}</span>')
        elif _DEVANAGARI_RE.search(part):
            rendered.append(f'<span class="run-deva">{escaped}</span>')
        else:
            rendered.append(escaped)
    return "".join(rendered), dir_attr


def _font_face_css() -> str:
    """Build @font-face declarations pointing to bundled TTF files inside fonts/."""
    font_specs = [
        ("NotoSansLocal", FONTS_DIR / "NotoSans-Regular.ttf", "400"),
        ("NotoSansLocal", FONTS_DIR / "NotoSans-Bold.ttf", "700"),
        ("NotoDevanagariLocal", FONTS_DIR / "NotoSansDevanagari-Regular.ttf", "400"),
        ("NotoNaskhArabicLocal", FONTS_DIR / "NotoNaskhArabic-Regular.ttf", "400"),
    ]
    rules: List[str] = []
    for family, path, weight in font_specs:
        if path.exists():
            uri = path.resolve().as_uri()
            rules.append(
                f"""
@font-face {{
  font-family: '{family}';
  src: url('{uri}') format('truetype');
  font-weight: {weight};
  font-style: normal;
}}""".strip()
            )
    return "\n".join(rules)


def _find_system_chromium() -> Optional[str]:
    """Locate system Chrome or Edge executable as fallback if Playwright Chromium isn't downloaded."""
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


def _render_pdf_with_chromium(html_content: str, output_path: Path) -> bool:
    """
    Attempt HTML -> PDF via Playwright first, then headless system Chrome/Edge CLI.
    Returns True if a valid non-empty PDF was written, else False.
    """
    import subprocess

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = output_path.with_suffix(".render.html")
    tmp_html.write_text(html_content, encoding="utf-8")
    html_uri = tmp_html.resolve().as_uri()

    try:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = None
                for launch_kwargs in (
                    {"headless": True},
                    {"headless": True, "channel": "chrome"},
                    {"headless": True, "channel": "msedge"},
                ):
                    try:
                        browser = p.chromium.launch(**launch_kwargs)
                        break
                    except Exception:
                        continue
                if browser is None:
                    sys_exe = _find_system_chromium()
                    if sys_exe:
                        browser = p.chromium.launch(headless=True, executable_path=sys_exe)
                if browser is not None:
                    try:
                        page = browser.new_page()
                        page.goto(html_uri, wait_until="load")
                        page.evaluate("() => document.fonts.ready")
                        page.pdf(
                            path=str(output_path),
                            format="Letter",
                            print_background=True,
                            margin={
                                "top": "0.55in",
                                "right": "0.6in",
                                "bottom": "0.72in",
                                "left": "0.6in",
                            },
                        )
                        if output_path.exists() and output_path.stat().st_size > 0:
                            return True
                    finally:
                        browser.close()
        except Exception:
            pass

        sys_exe = _find_system_chromium()
        if sys_exe:
            try:
                res = subprocess.run(
                    [
                        sys_exe,
                        "--headless=new",
                        "--disable-gpu",
                        "--no-pdf-header-footer",
                        f"--print-to-pdf={output_path}",
                        html_uri,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
                    return True
            except Exception:
                pass
        return False
    finally:
        try:
            if tmp_html.exists():
                tmp_html.unlink()
        except OSError:
            pass


def _add_docx_script_runs(
    paragraph,
    text: str,
    language: Optional[str] = None,
    bold: bool = False,
    font_size: Optional[Pt] = None,
    rgb_color: Optional[RGBColor] = None,
) -> None:
    """
    Append text to a python-docx paragraph split into script-matched runs, setting
    w:ascii, w:hAnsi, w:eastAsia, and w:cs fonts plus <w:rtl/> / <w:bidi/> for Urdu/Arabic.
    """
    raw = str(text or "")
    is_rtl_para = _is_rtl_text(raw, language)
    if is_rtl_para:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p_pr = paragraph._p.get_or_add_pPr()
        if p_pr.find(qn("w:bidi")) is None:
            p_pr.append(OxmlElement("w:bidi"))

    parts = [p for p in _SCRIPT_SPLIT_RE.split(raw) if p] or [""]
    for part in parts:
        run = paragraph.add_run(part)
        run.bold = bold
        if font_size is not None:
            run.font.size = font_size
        if rgb_color is not None:
            run.font.color.rgb = rgb_color

        is_rtl_run = bool(_HAS_RTL_RE.search(part))
        if is_rtl_run:
            font_name = "Noto Naskh Arabic"
        elif _DEVANAGARI_RE.search(part):
            font_name = "Noto Sans Devanagari"
        else:
            font_name = "Noto Sans"

        run.font.name = font_name
        r_pr = run._r.get_or_add_rPr()
        r_fonts = r_pr.find(qn("w:rFonts"))
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            r_pr.append(r_fonts)
        r_fonts.set(qn("w:ascii"), font_name)
        r_fonts.set(qn("w:hAnsi"), font_name)
        r_fonts.set(qn("w:eastAsia"), font_name)
        r_fonts.set(qn("w:cs"), font_name)

        if is_rtl_run and r_pr.find(qn("w:rtl")) is None:
            r_pr.append(OxmlElement("w:rtl"))


def _add_docx_page_footer(
    doc: Document,
    title: str,
    language: Optional[str] = None,
    footer_note: Optional[str] = None,
) -> None:
    """Add per-page footer: 'Generated by BREVORA — <title>' (plus routing note if any) and 'Page X of Y'."""
    section = doc.sections[0]
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    note_part = f"  •  {footer_note}" if footer_note else ""
    _add_docx_script_runs(
        fp,
        f"Generated by BREVORA  •  {title or 'Meeting Minutes'}{note_part}    |    Page ",
        language=language,
        font_size=Pt(8.5),
        rgb_color=RGBColor(100, 116, 139),
    )

    def _append_field(field_name: str) -> None:
        run = fp.add_run()
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(100, 116, 139)
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_name} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.extend([fld_begin, instr, fld_sep, fld_end])

    _append_field("PAGE")
    _add_docx_script_runs(
        fp,
        " of ",
        language="en",
        font_size=Pt(8.5),
        rgb_color=RGBColor(100, 116, 139),
    )
    _append_field("NUMPAGES")


def _prevent_docx_row_split(row) -> None:
    """Set <w:cantSplit/> on a python-docx table row so page breaks never split rows."""
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def _normalize_sentence_cmp(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0900-\u097F\u0600-\u06FF]", "", (text or "").lower())).strip()


_TOPIC_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are",
    "have", "has", "had", "into", "about", "will", "would", "could", "should",
    "there", "their", "they", "been", "being", "also", "more", "most", "some",
    "team", "meeting", "discussed", "discussion", "review", "reviewed",
}


def _match_topic_segment(
    point_text: str,
    segments: Optional[List[Dict[str, Any]]],
) -> Tuple[Optional[int], str]:
    """
    Find the best matching real transcript segment (excluding '[unclear]') for a topic.
    Returns (segment_index, mm_ss_timestamp) or (None, '') if no reliable match exists.
    """
    if not segments:
        return None, ""
    pt_tokens = {
        tok
        for tok in _WORD_MATCH_RE.findall((point_text or "").lower())
        if tok not in _TOPIC_STOPWORDS
    }
    if not pt_tokens:
        return None, ""

    best_score = 0
    best_idx: Optional[int] = None
    best_start_sec: Optional[float] = None
    best_matched_long = False

    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        raw_txt = str(seg.get("text") or "").strip()
        if not raw_txt or raw_txt.lower() == "[unclear]":
            continue
        seg_tokens = {
            tok
            for tok in _WORD_MATCH_RE.findall(raw_txt.lower())
            if tok not in _TOPIC_STOPWORDS
        }
        common = pt_tokens & seg_tokens
        overlap = len(common)
        if overlap > best_score:
            best_score = overlap
            best_idx = idx
            best_matched_long = any(len(t) >= 5 for t in common)
            if seg.get("start") is not None:
                best_start_sec = float(seg["start"])
            else:
                best_start_sec = None

    if best_idx is None or not (best_score >= 2 or (best_score == 1 and best_matched_long)):
        return None, ""

    if best_start_sec is not None:
        return best_idx, _format_mm_ss(best_start_sec)

    raw_ts = str(segments[best_idx].get("start_str") or "").strip()
    if re.match(r"^\d{1,2}:\d{2}$", raw_ts):
        return best_idx, raw_ts
    return None, ""


def _prepare_discussion_topics(
    topics: Optional[List[Dict[str, Any]]],
    executive_summary: str,
    segments: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, str]]:
    """
    Build clean one-line discussion topics with real mm:ss segment timestamps:
      - Never repeats Executive Summary sentences.
      - Merges topics matched to the same transcript segment.
      - If no reliable timestamp exists across topics (or multiple point to unaligned 00:00),
        omits timestamps from ALL topics consistently.
    """
    summary_norm_sents = {
        _normalize_sentence_cmp(s)
        for s in re.split(r"(?<=[.!?।\u0964\u06D4])\s+|\n+", executive_summary or "")
        if _normalize_sentence_cmp(s)
    }
    full_summary_norm = _normalize_sentence_cmp(executive_summary)

    raw_items: List[Dict[str, str]] = []
    for entry in topics or []:
        if isinstance(entry, str):
            raw_items.append({"summary": entry.strip(), "start_time": ""})
        elif isinstance(entry, dict):
            if "summary" in entry or "title" in entry:
                line = str(entry.get("summary") or entry.get("title") or "").strip()
                st = str(entry.get("start_time") or "").strip()
                if line:
                    raw_items.append({"summary": line, "start_time": st})
            elif "points" in entry:
                for pt in entry.get("points") or []:
                    line = str(pt).strip()
                    if line:
                        raw_items.append({"summary": line, "start_time": ""})

    cleaned: List[Dict[str, Any]] = []
    seen = set()
    by_seg_idx: Dict[int, Dict[str, Any]] = {}

    for item in raw_items:
        line = item["summary"]
        norm = _normalize_sentence_cmp(line)
        if not norm or norm in seen:
            continue
        if norm in summary_norm_sents or (len(norm) > 20 and norm in full_summary_norm):
            continue
        seen.add(norm)

        seg_idx, matched_ts = _match_topic_segment(line, segments)
        explicit_ts = item["start_time"].strip()
        if explicit_ts and not matched_ts and re.match(r"^\d{1,2}:\d{2}$", explicit_ts):
            matched_ts = explicit_ts

        if seg_idx is not None and seg_idx in by_seg_idx:
            # Merge topics pointing to the same transcript segment
            existing = by_seg_idx[seg_idx]
            if norm not in _normalize_sentence_cmp(existing["summary"]):
                existing["summary"] = f"{existing['summary'].rstrip('.; ')}; {line}"
            continue

        row = {"summary": line, "start_time": matched_ts, "_seg_idx": seg_idx}
        if seg_idx is not None:
            by_seg_idx[seg_idx] = row
        cleaned.append(row)

    if not cleaned:
        return []

    zero_count = sum(1 for r in cleaned if r["start_time"] == "00:00")
    all_have_reliable_ts = all(bool(r["start_time"]) for r in cleaned)
    has_bogus_zeros = len(cleaned) > 1 and zero_count > 1

    keep_timestamps = all_have_reliable_ts and not has_bogus_zeros
    return [
        {"summary": r["summary"], "start_time": r["start_time"] if keep_timestamps else ""}
        for r in cleaned
    ]


def _extract_method_routing_note(technical_details: Optional[Dict[str, Any]]) -> str:
    """Return 'Requested: X, used: Y' when requested_method and used_method differ."""
    details = dict(technical_details or {})
    explicit = str(details.get("method_routing_note") or "").strip()
    if explicit:
        return explicit
    req = str(details.get("requested_method") or "").strip()
    used = str(details.get("used_method") or "").strip()
    if req and used and req.lower() != used.lower():
        return f"Requested: {req}, used: {used}"
    return ""


def _format_technical_line(
    technical_details: Optional[Dict[str, Any]],
    summarization_method: Optional[str],
    metadata: Optional[Dict[str, str]],
) -> str:
    details = dict(technical_details or {})
    whisper_model = details.get("whisper_model") or (metadata or {}).get("Whisper Model")
    method_label = (
        details.get("summarization_method")
        or summarization_method
        or (metadata or {}).get("Summarization Method")
    )
    routing_note = _extract_method_routing_note(details)
    proc_sec = details.get("processing_time_sec")

    parts: List[str] = []
    if whisper_model:
        parts.append(f"Whisper model: {whisper_model}")
    if routing_note:
        parts.append(routing_note)
    elif method_label:
        parts.append(f"Summarization: {method_label}")
    if proc_sec is not None and str(proc_sec) != "":
        try:
            parts.append(f"Processing time: {float(proc_sec):.2f}s")
        except (TypeError, ValueError):
            parts.append(f"Processing time: {proc_sec}")
    return "Technical Details: " + "  •  ".join(parts) if parts else ""


def _build_fpdf_renderer(
    title: str,
    language: Optional[str] = None,
    footer_note: Optional[str] = None,
):
    """Build an FPDF2 subclass with per-page 'Generated by BREVORA' footer and HarfBuzz shaping."""
    from fpdf import FPDF

    class _BrevoraFPDF(FPDF):
        def footer(self) -> None:
            self.set_y(-13)
            self.set_font("NotoSans" if "notosans" in self.fonts else "Helvetica", "", 8)
            self.set_text_color(100, 116, 139)
            self.set_text_shaping(use_shaping_engine=True, direction="ltr")
            note_part = f"  •  {footer_note}" if footer_note else ""
            left_text = f"Generated by BREVORA  •  {title or 'Meeting Minutes'}{note_part}"
            self.cell(self.epw * 0.72, 6, left_text, align="L")
            self.cell(self.epw * 0.28, 6, f"Page {self.page_no()} of {{nb}}", align="R")

    pdf = _BrevoraFPDF(format="Letter")
    pdf.alias_nb_pages()
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    latin_reg = FONTS_DIR / "NotoSans-Regular.ttf"
    latin_bold = FONTS_DIR / "NotoSans-Bold.ttf"
    deva_reg = FONTS_DIR / "NotoSansDevanagari-Regular.ttf"
    arab_reg = FONTS_DIR / "NotoNaskhArabic-Regular.ttf"

    has_latin = latin_reg.exists()
    base_font = "NotoSans" if has_latin else "Helvetica"
    if has_latin:
        pdf.add_font("NotoSans", "", str(latin_reg))
        pdf.add_font("NotoSans", "B", str(latin_bold if latin_bold.exists() else latin_reg))
    fallbacks: List[str] = []
    if deva_reg.exists():
        pdf.add_font("NotoDevanagari", "", str(deva_reg))
        pdf.add_font("NotoDevanagari", "B", str(deva_reg))
        fallbacks.append("NotoDevanagari")
    if arab_reg.exists():
        pdf.add_font("NotoNaskhArabic", "", str(arab_reg))
        pdf.add_font("NotoNaskhArabic", "B", str(arab_reg))
        fallbacks.append("NotoNaskhArabic")

    pdf.set_text_shaping(use_shaping_engine=True, direction="ltr")
    if fallbacks:
        pdf.set_fallback_fonts(fallbacks, exact_match=True)

    return pdf, base_font


_FILLER_ONLY_PHRASES = {
    "um", "uh", "umm", "uhh", "uhm", "er", "erm", "ah", "oh", "hmm", "hm", "mhm",
    "mm", "uh huh", "uh-huh", "uhhuh", "yeah", "yep", "yup", "ok", "okay",
    "right", "alright", "well", "so", "like", "you know", "i mean",
    "हाँ", "हां", "हम्म", "जी", "अच्छा", "ठीक", "ठीक है",
    "ہاں", "جی", "اچھا", "ٹھیک", "ٹھیک ہے",
}


def _is_filler_only(text: str) -> bool:
    """Return True if a transcript line consists exclusively of spoken fillers."""
    cleaned = re.sub(r"[.,!?;:\-—…।۔\"'()\[\]]+", " ", (text or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return True
    if cleaned in _FILLER_ONLY_PHRASES:
        return True
    tokens = cleaned.split()
    return bool(tokens) and all(tok in _FILLER_ONLY_PHRASES for tok in tokens)


def _prepare_compact_transcript_paragraphs(
    segments: Optional[List[Dict[str, Any]]],
    skip_fillers: bool = True,
    max_paragraph_span_sec: float = 35.0,
) -> List[Dict[str, str]]:
    """
    Compact transcript formatter:
      1. Optionally skips filler-only lines.
      2. Merges consecutive turns from the same speaker, starting a new paragraph
         at every speaker change OR after ~35 seconds (within 30-40s window).
      3. Preserves mm:ss start/end timestamps per paragraph.
    """
    merged: List[Dict[str, Any]] = []
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        raw_txt = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        raw_txt = re.sub(r"(?:\[unclear\]\s*){2,}", "[unclear] ", raw_txt).strip()
        if not raw_txt:
            continue
        if skip_fillers and _is_filler_only(raw_txt):
            continue

        speaker = str(seg.get("speaker") or "Speaker 1").strip()
        seg_start_sec = float(seg["start"]) if seg.get("start") is not None else None
        seg_end_sec = float(seg["end"]) if seg.get("end") is not None else seg_start_sec
        start_str = (
            _format_mm_ss(seg_start_sec)
            if seg_start_sec is not None
            else str(seg.get("start_str") or "00:00").strip()
        )
        end_str = (
            _format_mm_ss(seg_end_sec)
            if seg_end_sec is not None
            else str(seg.get("end_str") or start_str or "00:00").strip()
        )

        same_speaker = bool(merged and merged[-1]["speaker"] == speaker)
        within_time_window = (
            same_speaker
            and seg_start_sec is not None
            and merged[-1]["_para_start_sec"] is not None
            and (seg_start_sec - merged[-1]["_para_start_sec"]) < max_paragraph_span_sec
        )
        if same_speaker and (within_time_window or seg_start_sec is None or merged[-1]["_para_start_sec"] is None):
            merged[-1]["text"] = f"{merged[-1]['text']} {raw_txt}"
            if end_str:
                merged[-1]["end_str"] = end_str
        else:
            merged.append(
                {
                    "speaker": speaker,
                    "start_str": start_str or "00:00",
                    "end_str": end_str or start_str or "00:00",
                    "_para_start_sec": seg_start_sec,
                    "text": raw_txt,
                }
            )
    return [
        {
            "speaker": m["speaker"],
            "start_str": m["start_str"],
            "end_str": m["end_str"],
            "text": m["text"],
        }
        for m in merged
    ]


def _render_mom_pdf_with_fpdf2(
    output_path: Path,
    title: str,
    created_at: Optional[str],
    duration_sec: Optional[float],
    language: Optional[str],
    participants: List[Dict[str, Any]],
    executive_summary: str,
    decisions: List[str],
    action_items: List[Dict[str, Any]],
    discussion_topics: List[Dict[str, str]],
    open_questions: List[str],
    segments: List[Dict[str, Any]],
    technical_line: str,
    footer_note: str = "",
    quality_warning: str = "",
    tz_offset_minutes: Optional[int] = None,
    tz_label: Optional[str] = None,
) -> None:
    """Fallback MOM PDF renderer using fpdf2 + uharfbuzz."""
    pdf, base_font = _build_fpdf_renderer(title, language, footer_note=footer_note)

    def _write_block(text: str, size: int = 10, bold: bool = False, lh: float = 5.8, color: Tuple[int, int, int] = (30, 41, 59)) -> None:
        is_rtl = _is_rtl_text(text, language)
        pdf.set_text_color(*color)
        pdf.set_font(base_font, "B" if bold else "", size)
        pdf.set_text_shaping(use_shaping_engine=True, direction="rtl" if is_rtl else "ltr")
        pdf.multi_cell(pdf.epw, lh, str(text or ""), align="R" if is_rtl else "L", new_x="LMARGIN", new_y="NEXT")

    # 1. Header
    _write_block("BREVORA  •  Minutes of Meeting", size=9, bold=True, lh=5.0, color=(20, 184, 166))
    _write_block(title or "Official Meeting Minutes", size=18, bold=True, lh=8.5, color=(11, 31, 58))
    meta_bits: List[str] = []
    if created_at:
        meta_bits.append(f"Date: {_format_datetime_human(created_at, tz_offset_minutes=tz_offset_minutes, tz_label=tz_label)}")
    if duration_sec is not None:
        meta_bits.append(f"Duration: {_format_duration_human(duration_sec)}")
    if language:
        meta_bits.append(f"Language: {_format_language_human(language)}")
    if meta_bits:
        _write_block("   |   ".join(meta_bits), size=9, lh=5.0, color=(71, 85, 105))
    if quality_warning:
        pdf.ln(2)
        _write_block(f"Quality Notice: {quality_warning}", size=9.5, bold=True, lh=5.4, color=(146, 64, 14))
    pdf.ln(2)
    pdf.set_draw_color(20, 184, 166)
    pdf.set_line_width(0.6)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(4)

    # 2. Participants
    if participants:
        _write_block("Participants", size=12, bold=True, lh=7.0, color=(11, 31, 58))
        for p in participants:
            _write_block(
                f"• {p['speaker']}  —  {_format_duration_human(p.get('seconds', 0))} ({float(p.get('percentage', 0)):.1f}%)",
                size=10,
                lh=5.6,
            )
        pdf.ln(2)

    # 3. Executive Summary
    if (executive_summary or "").strip():
        _write_block("Executive Summary", size=12, bold=True, lh=7.0, color=(11, 31, 58))
        for para in [p.strip() for p in executive_summary.split("\n\n") if p.strip()]:
            _write_block(para, size=10, lh=5.8)
            pdf.ln(1)

    # 4. Key Decisions
    if decisions:
        pdf.ln(2)
        _write_block("Key Decisions", size=12, bold=True, lh=7.0, color=(11, 31, 58))
        for dec in decisions:
            _write_block(f"• {dec}", size=10, lh=5.6)

    # 5. Action Items
    if action_items:
        pdf.ln(2)
        _write_block("Action Items", size=12, bold=True, lh=7.0, color=(11, 31, 58))
        for item in action_items:
            owner = item.get("owner") or item.get("assignee") or "Unassigned"
            deadline = item.get("deadline") or "Not specified"
            status = item.get("status") or "Open"
            _write_block(
                f"• {item.get('task', '')}  |  Owner: {owner}  |  Deadline: {deadline}  |  Status: {status}",
                size=9,
                lh=5.4,
            )

    # 6. Discussion Topics
    if discussion_topics:
        pdf.ln(2)
        _write_block("Discussion Topics", size=12, bold=True, lh=7.0, color=(11, 31, 58))
        for t in discussion_topics:
            prefix = f"[{t['start_time']}] " if t.get("start_time") else ""
            _write_block(f"• {prefix}{t['summary']}", size=10, lh=5.6)

    # 7. Open Questions / Risks
    if open_questions:
        pdf.ln(2)
        _write_block("Open Questions / Risks", size=12, bold=True, lh=7.0, color=(11, 31, 58))
        for q in open_questions:
            _write_block(f"• {q}", size=10, lh=5.6)

    # 8. Compact Transcript Appendix (New page, only if included)
    if segments:
        pdf.add_page()
        _write_block("Transcript Appendix", size=12, bold=True, lh=6.5, color=(11, 31, 58))
        for seg in segments:
            ts = f"[{seg.get('start_str', '00:00')}]"
            spk = seg.get("speaker") or "Speaker 1"
            _write_block(f"{ts} {spk}: {seg.get('text', '')}", size=8, lh=4.6)

    # 9. Small technical line at the end (only if requested)
    if technical_line:
        pdf.ln(4)
        _write_block(technical_line, size=8, lh=4.6, color=(100, 116, 139))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))


class MeetingReportGenerator:
    """Generates restructured 9-section MOM reports and standalone Comparison reports."""

    @staticmethod
    def _clean_decisions(decisions: Optional[List[str]]) -> List[str]:
        return [
            str(d).strip()
            for d in (decisions or [])
            if str(d).strip() and "not available for this method" not in str(d).lower()
        ]

    @staticmethod
    def _clean_actions(action_items: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        cleaned = []
        for item in action_items or []:
            if not isinstance(item, dict):
                continue
            task = str(item.get("task") or "").strip()
            if not task or "not available for this method" in task.lower():
                continue
            cleaned.append(item)
        return cleaned

    @staticmethod
    def _clean_participants(participants: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        cleaned = []
        for p in participants or []:
            if isinstance(p, dict) and str(p.get("speaker") or "").strip():
                cleaned.append(
                    {
                        "speaker": str(p["speaker"]).strip(),
                        "seconds": float(p.get("seconds") or 0.0),
                        "percentage": float(p.get("percentage") or 0.0),
                    }
                )
        return cleaned

    @staticmethod
    def _clean_open_questions(open_questions: Optional[List[str]]) -> List[str]:
        return [str(q).strip() for q in (open_questions or []) if str(q).strip()]

    @staticmethod
    def _prepare_comparison_rows(
        comparison_metrics: Optional[List[Dict[str, Any]]]
    ) -> Tuple[List[Dict[str, Any]], bool, Dict[str, float]]:
        valid = [
            row
            for row in (comparison_metrics or [])
            if isinstance(row, dict) and (row.get("label") or row.get("method"))
        ]
        if not valid:
            return [], False, {}

        active = [r for r in valid if not r.get("error") and not r.get("skipped")]
        has_rouge = any(row.get("rouge_1") is not None for row in active)
        metric_rules = {
            "processing_time_sec": min,
            "summary_word_count": min,
            "compression_ratio": min,
        }
        if has_rouge:
            metric_rules.update({"rouge_1": max, "rouge_2": max, "rouge_l": max})

        best: Dict[str, float] = {}
        for field, reducer in metric_rules.items():
            vals = [float(r[field]) for r in active if r.get(field) is not None]
            if vals:
                best[field] = reducer(vals)

        return valid, has_rouge, best

    @staticmethod
    def _shade_docx_cell(cell, hex_color: str) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_color)
        tc_pr.append(shd)

    @staticmethod
    def _build_mom_html(
        title: str,
        created_at: Optional[str],
        duration_sec: Optional[float],
        language: Optional[str],
        participants: List[Dict[str, Any]],
        executive_summary: str,
        decisions: List[str],
        action_items: List[Dict[str, Any]],
        discussion_topics: List[Dict[str, str]],
        open_questions: List[str],
        segments: List[Dict[str, Any]],
        technical_line: str,
        footer_note: str = "",
        quality_warning: str = "",
        tz_offset_minutes: Optional[int] = None,
        tz_label: Optional[str] = None,
    ) -> str:
        """Build HTML5 for the restructured 9-section BREVORA MOM report."""
        font_css = _font_face_css()
        doc_title_raw = title or "Official Meeting Minutes"
        title_html, title_dir = _format_html_runs(doc_title_raw, language)
        footer_full = (
            f"{doc_title_raw}  •  {footer_note}" if footer_note else doc_title_raw
        )
        footer_title_escaped = footer_full.replace("'", "\\'").replace('"', '\\"')

        # 1. Header metadata chips (Date/Time in local timezone, Duration, Language only)
        header_meta_items: List[str] = []
        date_disp = _format_datetime_human(
            created_at, tz_offset_minutes=tz_offset_minutes, tz_label=tz_label
        )
        if date_disp:
            header_meta_items.append(f"<span><strong>Date &amp; Time:</strong> {html.escape(date_disp)}</span>")
        if duration_sec is not None:
            header_meta_items.append(f"<span><strong>Duration:</strong> {html.escape(_format_duration_human(duration_sec))}</span>")
        if language:
            header_meta_items.append(f"<span><strong>Language:</strong> {html.escape(_format_language_human(language))}</span>")

        sections: List[str] = []
        if quality_warning:
            sections.append(
                '<div class="quality-banner">'
                f'<strong>Transcript Quality Notice:</strong> {html.escape(quality_warning)}'
                "</div>"
            )

        # 2. Participants table
        if participants:
            p_rows = []
            for p in participants:
                spk_html, spk_dir = _format_html_runs(p["speaker"], language)
                talk_txt = f"{_format_duration_human(p['seconds'])} ({p['percentage']:.1f}%)"
                p_rows.append(
                    "<tr>"
                    f'<td dir="{spk_dir}"><strong>{spk_html}</strong></td>'
                    f'<td class="metric-cell">{html.escape(talk_txt)}</td>'
                    "</tr>"
                )
            sections.append(
                "<section><h2>Participants</h2>"
                '<table class="data-table"><thead><tr>'
                '<th style="width:65%">Speaker</th>'
                '<th style="width:35%; text-align:center;">Talk Time &amp; Share</th>'
                f'</tr></thead><tbody>{"".join(p_rows)}</tbody></table></section>'
            )

        # 3. Executive Summary
        summary_paras = [p.strip() for p in (executive_summary or "").split("\n\n") if p.strip()]
        if summary_paras:
            para_blocks = []
            for para in summary_paras:
                p_html, p_dir = _format_html_runs(para, language)
                rtl_cls = " rtl-block" if p_dir == "rtl" else ""
                para_blocks.append(f'<p class="body-para{rtl_cls}" dir="{p_dir}">{p_html}</p>')
            sections.append(
                f'<section class="summary-card"><h2>Executive Summary</h2>{"".join(para_blocks)}</section>'
            )

        # 4. Key Decisions
        if decisions:
            dec_items = []
            for dec in decisions:
                d_html, d_dir = _format_html_runs(dec, language)
                rtl_cls = " rtl-block" if d_dir == "rtl" else ""
                dec_items.append(f'<li class="{rtl_cls}" dir="{d_dir}">{d_html}</li>')
            sections.append(
                f'<section><h2>Key Decisions</h2><ul class="bullet-list">{"".join(dec_items)}</ul></section>'
            )

        # 5. Action Items table: Task | Owner | Deadline | Status
        if action_items:
            act_rows = []
            for item in action_items:
                task_html, task_dir = _format_html_runs(str(item.get("task", "")), language)
                owner_html, owner_dir = _format_html_runs(
                    str(item.get("owner") or item.get("assignee") or "Unassigned"), language
                )
                deadline_html, deadline_dir = _format_html_runs(
                    str(item.get("deadline") or "Not specified"), language
                )
                status_html, status_dir = _format_html_runs(
                    str(item.get("status") or "Open"), language
                )
                act_rows.append(
                    "<tr>"
                    f'<td dir="{task_dir}">{task_html}</td>'
                    f'<td dir="{owner_dir}"><span class="owner-pill">{owner_html}</span></td>'
                    f'<td dir="{deadline_dir}">{deadline_html}</td>'
                    f'<td dir="{status_dir}"><span class="status-pill">{status_html}</span></td>'
                    "</tr>"
                )
            sections.append(
                "<section><h2>Action Items</h2>"
                '<table class="data-table"><thead><tr>'
                '<th style="width:44%">Task</th>'
                '<th style="width:20%">Owner</th>'
                '<th style="width:20%">Deadline</th>'
                '<th style="width:16%">Status</th>'
                f'</tr></thead><tbody>{"".join(act_rows)}</tbody></table></section>'
            )

        # 6. Discussion Topics: one-line summary + approximate start time
        if discussion_topics:
            topic_rows = []
            for t in discussion_topics:
                t_html, t_dir = _format_html_runs(t["summary"], language)
                rtl_cls = " rtl-block" if t_dir == "rtl" else ""
                st_badge = (
                    f'<span class="time-badge">{html.escape(t["start_time"])}</span>'
                    if t.get("start_time")
                    else ""
                )
                topic_rows.append(
                    f'<div class="topic-row{rtl_cls}" dir="{t_dir}">{st_badge}<span>{t_html}</span></div>'
                )
            sections.append(
                f'<section><h2>Discussion Topics</h2>{"".join(topic_rows)}</section>'
            )

        # 7. Open Questions / Risks (only if present)
        if open_questions:
            oq_items = []
            for q in open_questions:
                q_html, q_dir = _format_html_runs(q, language)
                rtl_cls = " rtl-block" if q_dir == "rtl" else ""
                oq_items.append(f'<li class="{rtl_cls}" dir="{q_dir}">{q_html}</li>')
            sections.append(
                f'<section><h2>Open Questions / Risks</h2><ul class="bullet-list">{"".join(oq_items)}</ul></section>'
            )

        # 8. Compact Transcript Appendix (new page, small font, one timestamp per merged speaker paragraph)
        if segments:
            compact_blocks = []
            for seg in segments:
                ts = str(seg.get("start_str") or "00:00")
                spk_html, spk_dir = _format_html_runs(str(seg.get("speaker") or "Speaker 1"), language)
                txt_html, txt_dir = _format_html_runs(str(seg.get("text") or ""), language)
                rtl_cls = " rtl-block" if txt_dir == "rtl" else ""
                compact_blocks.append(
                    f'<p class="compact-seg{rtl_cls}" dir="{txt_dir}">'
                    f'<span class="compact-ts">[{html.escape(ts)}]</span> '
                    f'<span class="compact-spk" dir="{spk_dir}">{spk_html}:</span> '
                    f'{txt_html}</p>'
                )
            sections.append(
                '<section class="page-break"><h2>Transcript Appendix</h2>'
                f'{"".join(compact_blocks)}</section>'
            )

        # 9. Small technical details line at the end of the report
        tech_footer_html = (
            f'<div class="tech-note">{html.escape(technical_line)}</div>'
            if technical_line
            else ""
        )

        return f"""<!DOCTYPE html>
<html lang="{html.escape((language or 'en').lower())}">
<head>
<meta charset="UTF-8" />
<style>
{font_css}

@page {{
  size: letter;
  margin: 0.55in 0.6in 0.72in 0.6in;
  @bottom-left {{
    content: "Generated by BREVORA  •  {footer_title_escaped}";
    font-family: 'NotoSansLocal', 'NotoDevanagariLocal', sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}
  @bottom-right {{
    content: "Page " counter(page) " of " counter(pages);
    font-family: 'NotoSansLocal', sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}
}}

* {{ box-sizing: border-box; }}

body {{
  margin: 0;
  padding: 0;
  font-family: 'NotoSansLocal', 'NotoSansDevanagari', 'NotoSans', system-ui, sans-serif;
  color: #1E293B;
  font-size: 10pt;
  line-height: 1.55;
}}

.run-deva {{
  font-family: 'NotoDevanagariLocal', 'Noto Sans Devanagari', 'NotoSansLocal', sans-serif;
}}

.run-arab {{
  font-family: 'NotoNaskhArabicLocal', 'Noto Naskh Arabic', 'NotoSansLocal', sans-serif;
  direction: rtl;
  unicode-bidi: embed;
}}

.rtl-block {{
  direction: rtl;
  text-align: right;
  unicode-bidi: plaintext;
  list-style-position: inside;
}}

header.mom-header {{
  background-color: #0B1F3A;
  color: #FFFFFF;
  border-radius: 10px;
  padding: 16px 20px;
  margin-bottom: 18px;
  border-bottom: 4px solid #14B8A6;
}}

.brand-row {{
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}}

.brand-name {{
  font-size: 11pt;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: #D1FAE5;
}}

h1.doc-title {{
  margin: 0 0 8px 0;
  font-size: 19pt;
  font-weight: 700;
  line-height: 1.28;
  color: #FFFFFF;
}}

.header-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-size: 9pt;
  color: #CBD5E1;
}}

.header-meta strong {{
  color: #2DD4BF;
}}

section {{
  margin-bottom: 16px;
}}

h2 {{
  margin: 12px 0 8px 0;
  font-size: 12.5pt;
  font-weight: 700;
  color: #0B1F3A;
  border-left: 4px solid #14B8A6;
  padding-left: 8px;
  page-break-after: avoid;
  break-after: avoid;
}}

.summary-card {{
  background-color: #ECFDF5;
  border: 1px solid #A7F3D0;
  border-radius: 8px;
  padding: 12px 14px;
  break-inside: avoid;
}}

.body-para {{
  margin: 0 0 6px 0;
}}

.bullet-list {{
  margin: 4px 0 8px 0;
  padding-inline-start: 20px;
}}

.bullet-list li {{
  margin-bottom: 4px;
  break-inside: avoid;
}}

.data-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 9.2pt;
  margin-top: 4px;
}}

.data-table thead {{
  display: table-header-group;
}}

.data-table tr {{
  page-break-inside: avoid;
  break-inside: avoid;
}}

.data-table th {{
  background-color: #0B1F3A;
  color: #FFFFFF;
  font-weight: 700;
  text-align: left;
  padding: 7px 9px;
  border: 1px solid #0B1F3A;
}}

.data-table td {{
  padding: 6px 9px;
  border: 1px solid #CBD5E1;
  vertical-align: top;
}}

.data-table tbody tr:nth-child(even) {{
  background-color: #F8FAFC;
}}

.data-table .metric-cell {{
  text-align: center;
}}

.owner-pill {{
  display: inline-block;
  background-color: #D1FAE5;
  color: #0B1F3A;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 8.5pt;
  font-weight: 700;
}}

.status-pill {{
  display: inline-block;
  background-color: #E2E8F0;
  color: #0F172A;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 8.5pt;
}}

.topic-row {{
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 5px 8px;
  border-bottom: 1px solid #E2E8F0;
  break-inside: avoid;
}}

.time-badge {{
  flex-shrink: 0;
  font-size: 8.2pt;
  font-weight: 700;
  color: #0D9488;
  background-color: #ECFDF5;
  border: 1px solid #99F6E4;
  border-radius: 6px;
  padding: 1px 6px;
}}

.page-break {{
  page-break-before: always;
  break-before: page;
}}

.seg-row {{
  border: 1px solid #E2E8F0;
  border-radius: 6px;
  padding: 7px 10px;
  margin-bottom: 7px;
  background-color: #F8FAFC;
  page-break-inside: avoid;
  break-inside: avoid;
}}

.seg-meta {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 3px;
}}

.speaker-badge {{
  background-color: #D1FAE5;
  color: #0B1F3A;
  font-size: 8.5pt;
  font-weight: 700;
  padding: 1px 8px;
  border-radius: 999px;
}}

.seg-time {{
  font-size: 8pt;
  color: #64748B;
}}

.seg-text {{
  margin: 0;
  font-size: 9.4pt;
}}

.compact-seg {{
  margin: 0 0 4.5px 0;
  font-size: 8.4pt;
  line-height: 1.38;
  color: #1E293B;
}}

.compact-ts {{
  color: #64748B;
  font-size: 7.8pt;
  font-weight: 700;
}}

.compact-spk {{
  color: #0B1F3A;
  font-weight: 700;
}}

.tech-note {{
  margin-top: 18px;
  padding-top: 8px;
  border-top: 1px solid #CBD5E1;
  font-size: 8pt;
  color: #64748B;
}}

.quality-banner {{
  background-color: #FEF3C7;
  border: 1px solid #F59E0B;
  border-left: 4px solid #D97706;
  border-radius: 8px;
  padding: 9px 12px;
  margin-bottom: 14px;
  font-size: 9.2pt;
  color: #92400E;
}}
</style>
</head>
<body>
  <header class="mom-header">
    <div class="brand-row">
      {_BREVORA_LOGO_SVG}
      <span class="brand-name">BREVORA</span>
    </div>
    <h1 class="doc-title{' rtl-block' if title_dir == 'rtl' else ''}" dir="{title_dir}">{title_html}</h1>
    {f'<div class="header-meta">{"".join(header_meta_items)}</div>' if header_meta_items else ''}
  </header>
  {"".join(sections)}
  {tech_footer_html}
</body>
</html>"""

    @staticmethod
    def _build_comparison_html(
        title: str,
        comparison_metrics: List[Dict[str, Any]],
        language: Optional[str] = None,
    ) -> str:
        """Build standalone HTML5 report for Method Comparison Metrics."""
        font_css = _font_face_css()
        doc_title_raw = f"{title or 'Meeting'} — Model Comparison Report"
        title_html, title_dir = _format_html_runs(doc_title_raw, language)
        footer_title_escaped = doc_title_raw.replace("'", "\\'").replace('"', '\\"')

        comp_rows, has_rouge, best_vals = MeetingReportGenerator._prepare_comparison_rows(
            comparison_metrics
        )

        headers = ["Method", "Time", "Words", "Compression"]
        fields = ["processing_time_sec", "summary_word_count", "compression_ratio"]
        if has_rouge:
            headers.extend(["ROUGE-1", "ROUGE-2", "ROUGE-L"])
            fields.extend(["rouge_1", "rouge_2", "rouge_l"])

        hdr_cells = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        body_rows = []
        preview_cards = []
        for item in comp_rows:
            method_text = str(item.get("label") or item.get("method") or "")
            m_html, m_dir = _format_html_runs(method_text, language)
            tds = [f'<td dir="{m_dir}"><strong>{m_html}</strong></td>']
            is_skipped = bool(item.get("skipped"))
            is_err = bool(item.get("error"))
            for field in fields:
                raw_val = item.get(field)
                if is_skipped or is_err or raw_val is None:
                    disp = "Skipped" if (is_skipped and field == "processing_time_sec") else "—"
                elif field == "processing_time_sec":
                    disp = f"{float(raw_val):.2f}s"
                elif field == "summary_word_count":
                    disp = f"{int(raw_val)}"
                elif field == "compression_ratio":
                    disp = f"{float(raw_val):.3f}"
                else:
                    disp = f"{float(raw_val):.4f}"
                is_best = (
                    not is_skipped
                    and not is_err
                    and raw_val is not None
                    and field in best_vals
                    and float(raw_val) == best_vals[field]
                )
                cls = ' class="metric-cell best-metric"' if is_best else ' class="metric-cell"'
                val_html = f"<strong>{html.escape(disp)}</strong>" if is_best else html.escape(disp)
                tds.append(f"<td{cls}>{val_html}</td>")
            body_rows.append(f'<tr>{"".join(tds)}</tr>')

            ov = str(item.get("overview") or item.get("note") or item.get("error") or "").strip()
            if ov:
                ov_html, ov_dir = _format_html_runs(ov, language)
                rtl_cls = " rtl-block" if ov_dir == "rtl" else ""
                preview_cards.append(
                    f'<div class="preview-card"><h3>{m_html}</h3>'
                    f'<p class="{rtl_cls}" dir="{ov_dir}">{ov_html}</p></div>'
                )

        return f"""<!DOCTYPE html>
<html lang="{html.escape((language or 'en').lower())}">
<head>
<meta charset="UTF-8" />
<style>
{font_css}
@page {{
  size: letter;
  margin: 0.55in 0.6in 0.72in 0.6in;
  @bottom-left {{
    content: "Generated by BREVORA  •  {footer_title_escaped}";
    font-family: 'NotoSansLocal', sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}
  @bottom-right {{
    content: "Page " counter(page) " of " counter(pages);
    font-family: 'NotoSansLocal', sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: 'NotoSansLocal', sans-serif; color: #1E293B; font-size: 10pt; line-height: 1.55; }}
.run-deva {{ font-family: 'NotoDevanagariLocal', sans-serif; }}
.run-arab {{ font-family: 'NotoNaskhArabicLocal', sans-serif; direction: rtl; unicode-bidi: embed; }}
.rtl-block {{ direction: rtl; text-align: right; unicode-bidi: plaintext; }}
header.mom-header {{ background-color: #0B1F3A; color: #FFFFFF; border-radius: 10px; padding: 16px 20px; margin-bottom: 18px; border-bottom: 4px solid #14B8A6; }}
.brand-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
.brand-name {{ font-size: 11pt; font-weight: 700; letter-spacing: 0.14em; color: #D1FAE5; }}
h1 {{ margin: 0; font-size: 18pt; color: #FFFFFF; }}
h2 {{ margin: 14px 0 8px 0; font-size: 12.5pt; color: #0B1F3A; border-left: 4px solid #14B8A6; padding-left: 8px; page-break-after: avoid; }}
.data-table {{ width: 100%; border-collapse: collapse; font-size: 9.2pt; margin-bottom: 16px; }}
.data-table tr {{ page-break-inside: avoid; break-inside: avoid; }}
.data-table th {{ background-color: #0B1F3A; color: #FFFFFF; padding: 7px 9px; text-align: left; border: 1px solid #0B1F3A; }}
.data-table td {{ padding: 6px 9px; border: 1px solid #CBD5E1; }}
.data-table .metric-cell {{ text-align: center; }}
.data-table .best-metric {{ background-color: #D1FAE5; color: #065F46; }}
.preview-card {{ border: 1px solid #CBD5E1; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; background: #F8FAFC; break-inside: avoid; }}
.preview-card h3 {{ margin: 0 0 6px 0; font-size: 11pt; color: #0B1F3A; }}
.preview-card p {{ margin: 0; font-size: 9.5pt; }}
</style>
</head>
<body>
  <header class="mom-header">
    <div class="brand-row">{_BREVORA_LOGO_SVG}<span class="brand-name">BREVORA</span></div>
    <h1 dir="{title_dir}">{title_html}</h1>
  </header>
  <section>
    <h2>Method Comparison Metrics</h2>
    <table class="data-table"><thead><tr>{hdr_cells}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>
  </section>
  {f'<section><h2>Summary Outputs by Engine</h2>{"".join(preview_cards)}</section>' if preview_cards else ''}
</body>
</html>"""

    @staticmethod
    def _execute_pdf_render(html_doc: str, output_path: Path, fallback_fn=None) -> str:
        in_running_loop = False
        try:
            asyncio.get_running_loop()
            in_running_loop = True
        except RuntimeError:
            in_running_loop = False

        if in_running_loop:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                ok = pool.submit(_render_pdf_with_chromium, html_doc, output_path).result()
        else:
            ok = _render_pdf_with_chromium(html_doc, output_path)

        if not ok and fallback_fn is not None:
            fallback_fn()
        return str(output_path)

    @staticmethod
    def generate_pdf(
        output_path: str,
        title: str,
        executive_summary: str,
        action_items: List[Dict[str, Any]],
        topics: Optional[List[Dict[str, Any]]] = None,
        decisions: Optional[List[str]] = None,
        metadata: Optional[Dict[str, str]] = None,
        summarization_method: Optional[str] = None,
        comparison_metrics: Optional[List[Dict[str, Any]]] = None,
        language: Optional[str] = None,
        created_at: Optional[str] = None,
        duration_sec: Optional[float] = None,
        participants: Optional[List[Dict[str, Any]]] = None,
        open_questions: Optional[List[str]] = None,
        segments: Optional[List[Dict[str, Any]]] = None,
        technical_details: Optional[Dict[str, Any]] = None,
        include_transcript: bool = False,
        include_technical_details: bool = False,
        quality_warning: Optional[str] = None,
        tz_offset_minutes: Optional[int] = None,
        tz_label: Optional[str] = None,
    ) -> str:
        """
        Generate the concise BREVORA MOM PDF (transcript and technical details omitted by default).
        When include_transcript=True, renders a compact appendix on a new page at the end.
        """
        clean_participants = MeetingReportGenerator._clean_participants(participants)
        clean_decisions = MeetingReportGenerator._clean_decisions(decisions)
        clean_actions = MeetingReportGenerator._clean_actions(action_items)
        clean_topics = _prepare_discussion_topics(topics, executive_summary, segments)
        clean_questions = MeetingReportGenerator._clean_open_questions(open_questions)
        compact_segments = (
            _prepare_compact_transcript_paragraphs(segments, skip_fillers=True)
            if include_transcript
            else []
        )
        routing_note = _extract_method_routing_note(technical_details)
        tech_line = (
            _format_technical_line(technical_details, summarization_method, metadata)
            if include_technical_details
            else ""
        )
        warn_text = (quality_warning or "").strip()

        html_doc = MeetingReportGenerator._build_mom_html(
            title=title,
            created_at=created_at,
            duration_sec=duration_sec,
            language=language,
            participants=clean_participants,
            executive_summary=executive_summary,
            decisions=clean_decisions,
            action_items=clean_actions,
            discussion_topics=clean_topics,
            open_questions=clean_questions,
            segments=compact_segments,
            technical_line=tech_line,
            footer_note=routing_note,
            quality_warning=warn_text,
            tz_offset_minutes=tz_offset_minutes,
            tz_label=tz_label,
        )
        out = Path(output_path)
        return MeetingReportGenerator._execute_pdf_render(
            html_doc,
            out,
            fallback_fn=lambda: _render_mom_pdf_with_fpdf2(
                output_path=out,
                title=title,
                created_at=created_at,
                duration_sec=duration_sec,
                language=language,
                participants=clean_participants,
                executive_summary=executive_summary,
                decisions=clean_decisions,
                action_items=clean_actions,
                discussion_topics=clean_topics,
                open_questions=clean_questions,
                segments=compact_segments,
                technical_line=tech_line,
                footer_note=routing_note,
                quality_warning=warn_text,
                tz_offset_minutes=tz_offset_minutes,
                tz_label=tz_label,
            ),
        )

    @staticmethod
    def generate_comparison_pdf(
        output_path: str,
        title: str,
        comparison_metrics: List[Dict[str, Any]],
        language: Optional[str] = None,
    ) -> str:
        """Generate a separate standalone PDF containing the Method Comparison Metrics report."""
        html_doc = MeetingReportGenerator._build_comparison_html(
            title=title,
            comparison_metrics=comparison_metrics,
            language=language,
        )
        out = Path(output_path)

        def _fpdf_cmp() -> None:
            pdf, base_font = _build_fpdf_renderer(f"{title} Comparison", language)
            comp_rows, has_rouge, _ = MeetingReportGenerator._prepare_comparison_rows(comparison_metrics)
            pdf.set_font(base_font, "B", 16)
            pdf.set_text_color(11, 31, 58)
            pdf.multi_cell(pdf.epw, 8, f"BREVORA — {title} Comparison Report", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
            pdf.set_font(base_font, "", 10)
            for item in comp_rows:
                line = f"{item.get('label') or item.get('method')} | Time: {float(item.get('processing_time_sec') or 0):.2f}s | Words: {int(item.get('summary_word_count') or 0)} | Compression: {float(item.get('compression_ratio') or 0):.3f}"
                if has_rouge and item.get("rouge_1") is not None:
                    line += f" | R1: {float(item['rouge_1']):.4f} | R2: {float(item['rouge_2']):.4f} | RL: {float(item['rouge_l']):.4f}"
                pdf.multi_cell(pdf.epw, 6, line, new_x="LMARGIN", new_y="NEXT")
            out.parent.mkdir(parents=True, exist_ok=True)
            pdf.output(str(out))

        return MeetingReportGenerator._execute_pdf_render(html_doc, out, fallback_fn=_fpdf_cmp)

    @staticmethod
    def generate_docx(
        output_path: str,
        title: str,
        executive_summary: str,
        action_items: List[Dict[str, Any]],
        topics: Optional[List[Dict[str, Any]]] = None,
        decisions: Optional[List[str]] = None,
        metadata: Optional[Dict[str, str]] = None,
        summarization_method: Optional[str] = None,
        comparison_metrics: Optional[List[Dict[str, Any]]] = None,
        language: Optional[str] = None,
        created_at: Optional[str] = None,
        duration_sec: Optional[float] = None,
        participants: Optional[List[Dict[str, Any]]] = None,
        open_questions: Optional[List[str]] = None,
        segments: Optional[List[Dict[str, Any]]] = None,
        technical_details: Optional[Dict[str, Any]] = None,
        include_transcript: bool = False,
        include_technical_details: bool = False,
        quality_warning: Optional[str] = None,
        tz_offset_minutes: Optional[int] = None,
        tz_label: Optional[str] = None,
    ) -> str:
        """
        Generate the concise BREVORA MOM DOCX (transcript and technical details omitted by default).
        """
        doc = Document()

        primary_script = _detect_primary_script(executive_summary or title or "", language)
        default_doc_font = (
            "Noto Naskh Arabic"
            if primary_script == "arab"
            else "Noto Sans Devanagari"
            if primary_script == "deva"
            else "Noto Sans"
        )
        normal_style = doc.styles["Normal"]
        normal_style.font.name = default_doc_font
        style_r_pr = normal_style.element.get_or_add_rPr()
        style_r_fonts = style_r_pr.find(qn("w:rFonts"))
        if style_r_fonts is None:
            style_r_fonts = OxmlElement("w:rFonts")
            style_r_pr.append(style_r_fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            style_r_fonts.set(qn(attr), default_doc_font)

        doc_title = title or "Official Meeting Minutes"
        routing_note = _extract_method_routing_note(technical_details)
        _add_docx_page_footer(doc, doc_title, language=language, footer_note=routing_note or None)

        def _add_section_heading(label: str) -> None:
            h = doc.add_heading("", level=1)
            h.paragraph_format.space_before = Pt(12)
            h.paragraph_format.keep_with_next = True
            _add_docx_script_runs(h, label, language="en", bold=True, font_size=Pt(13), rgb_color=RGBColor(11, 31, 58))

        # 1. Header: BREVORA brand banner, meeting title, date/time, duration, language
        brand_p = doc.add_paragraph()
        _add_docx_script_runs(brand_p, "BREVORA  •  MINUTES OF MEETING", language="en", bold=True, font_size=Pt(9.5), rgb_color=RGBColor(13, 148, 136))

        title_p = doc.add_paragraph()
        _add_docx_script_runs(title_p, doc_title, language=language, bold=True, font_size=Pt(20), rgb_color=RGBColor(11, 31, 58))

        meta_parts: List[str] = []
        date_disp = _format_datetime_human(
            created_at, tz_offset_minutes=tz_offset_minutes, tz_label=tz_label
        )
        if date_disp:
            meta_parts.append(f"Date & Time: {date_disp}")
        if duration_sec is not None:
            meta_parts.append(f"Duration: {_format_duration_human(duration_sec)}")
        if language:
            meta_parts.append(f"Language: {_format_language_human(language)}")
        if meta_parts:
            mp = doc.add_paragraph()
            _add_docx_script_runs(mp, "   |   ".join(meta_parts), language="en", font_size=Pt(9.5), rgb_color=RGBColor(71, 85, 105))

        warn_text = (quality_warning or "").strip()
        if warn_text:
            wp = doc.add_paragraph()
            wp.paragraph_format.space_before = Pt(6)
            wp.paragraph_format.space_after = Pt(6)
            _add_docx_script_runs(
                wp,
                f"Transcript Quality Notice: {warn_text}",
                language="en",
                bold=True,
                font_size=Pt(9.5),
                rgb_color=RGBColor(146, 64, 14),
            )

        # 2. Participants table
        clean_participants = MeetingReportGenerator._clean_participants(participants)
        if clean_participants:
            _add_section_heading("Participants")
            p_table = doc.add_table(rows=1, cols=2)
            p_table.style = "Table Grid"
            p_table.alignment = WD_TABLE_ALIGNMENT.CENTER
            _prevent_docx_row_split(p_table.rows[0])
            for idx, hdr in enumerate(("Speaker", "Talk Time & Share")):
                cell = p_table.rows[0].cells[idx]
                cell.text = ""
                _add_docx_script_runs(cell.paragraphs[0], hdr, language="en", bold=True, rgb_color=RGBColor(255, 255, 255))
                MeetingReportGenerator._shade_docx_cell(cell, "0B1F3A")
            for p in clean_participants:
                row = p_table.add_row()
                _prevent_docx_row_split(row)
                row.cells[0].text = ""
                row.cells[1].text = ""
                _add_docx_script_runs(row.cells[0].paragraphs[0], p["speaker"], language=language, bold=True)
                _add_docx_script_runs(
                    row.cells[1].paragraphs[0],
                    f"{_format_duration_human(p['seconds'])} ({p['percentage']:.1f}%)",
                    language="en",
                )

        # 3. Executive Summary
        summary_paras = [p.strip() for p in (executive_summary or "").split("\n\n") if p.strip()]
        if summary_paras:
            _add_section_heading("Executive Summary")
            for para in summary_paras:
                p = doc.add_paragraph()
                _add_docx_script_runs(p, para, language=language)

        # 4. Key Decisions
        clean_decisions = MeetingReportGenerator._clean_decisions(decisions)
        if clean_decisions:
            _add_section_heading("Key Decisions")
            for d in clean_decisions:
                p = doc.add_paragraph(style="List Bullet")
                _add_docx_script_runs(p, d, language=language)

        # 5. Action Items table: Task | Owner | Deadline | Status
        clean_actions = MeetingReportGenerator._clean_actions(action_items)
        if clean_actions:
            _add_section_heading("Action Items")
            act_table = doc.add_table(rows=1, cols=4)
            act_table.style = "Table Grid"
            _prevent_docx_row_split(act_table.rows[0])
            for idx, hdr in enumerate(["Task", "Owner", "Deadline", "Status"]):
                hdr_cell = act_table.rows[0].cells[idx]
                hdr_cell.text = ""
                _add_docx_script_runs(hdr_cell.paragraphs[0], hdr, language="en", bold=True, rgb_color=RGBColor(255, 255, 255))
                MeetingReportGenerator._shade_docx_cell(hdr_cell, "0B1F3A")

            for item in clean_actions:
                row = act_table.add_row()
                _prevent_docx_row_split(row)
                vals = [
                    str(item.get("task", "")),
                    str(item.get("owner") or item.get("assignee") or "Unassigned"),
                    str(item.get("deadline") or "Not specified"),
                    str(item.get("status") or "Open"),
                ]
                for idx, val in enumerate(vals):
                    row.cells[idx].text = ""
                    _add_docx_script_runs(row.cells[idx].paragraphs[0], val, language=language)

        # 6. Discussion Topics: one-line summary + approximate start time
        clean_topics = _prepare_discussion_topics(topics, executive_summary, segments)
        if clean_topics:
            _add_section_heading("Discussion Topics")
            for t in clean_topics:
                p = doc.add_paragraph(style="List Bullet")
                prefix = f"[{t['start_time']}] " if t.get("start_time") else ""
                if prefix:
                    _add_docx_script_runs(p, prefix, language="en", bold=True, rgb_color=RGBColor(13, 148, 136))
                _add_docx_script_runs(p, t["summary"], language=language)

        # 7. Open Questions / Risks
        clean_questions = MeetingReportGenerator._clean_open_questions(open_questions)
        if clean_questions:
            _add_section_heading("Open Questions / Risks")
            for q in clean_questions:
                p = doc.add_paragraph(style="List Bullet")
                _add_docx_script_runs(p, q, language=language)

        # 8. Compact Transcript Appendix on a new page (only if include_transcript=True)
        compact_segments = (
            _prepare_compact_transcript_paragraphs(segments, skip_fillers=True)
            if include_transcript
            else []
        )
        if compact_segments:
            doc.add_page_break()
            _add_section_heading("Transcript Appendix")
            for seg in compact_segments:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(3)
                ts = f"[{seg.get('start_str', '00:00')}] "
                spk = f"{seg.get('speaker') or 'Speaker 1'}: "
                _add_docx_script_runs(p, ts, language="en", font_size=Pt(8), rgb_color=RGBColor(100, 116, 139))
                _add_docx_script_runs(p, spk, language=language, bold=True, font_size=Pt(8.5), rgb_color=RGBColor(11, 31, 58))
                _add_docx_script_runs(p, str(seg.get("text") or ""), language=language, font_size=Pt(8.5))

        # 9. Small technical line at the end (only if include_technical_details=True)
        tech_line = (
            _format_technical_line(technical_details, summarization_method, metadata)
            if include_technical_details
            else ""
        )
        if tech_line:
            tp = doc.add_paragraph()
            tp.paragraph_format.space_before = Pt(14)
            _add_docx_script_runs(tp, tech_line, language="en", font_size=Pt(8.5), rgb_color=RGBColor(100, 116, 139))

        doc.save(output_path)
        return output_path

    @staticmethod
    def generate_transcript_pdf(
        output_path: str,
        title: str,
        segments: List[Dict[str, Any]],
        language: Optional[str] = None,
        created_at: Optional[str] = None,
        duration_sec: Optional[float] = None,
        tz_offset_minutes: Optional[int] = None,
        tz_label: Optional[str] = None,
    ) -> str:
        """Generate a standalone transcript-only PDF with timestamps and renamed speakers."""
        font_css = _font_face_css()
        doc_title_raw = f"{title or 'Meeting'} — Full Transcript"
        title_html, title_dir = _format_html_runs(doc_title_raw, language)
        footer_title_escaped = doc_title_raw.replace("'", "\\'").replace('"', '\\"')

        header_meta_items: List[str] = []
        date_disp = _format_datetime_human(
            created_at, tz_offset_minutes=tz_offset_minutes, tz_label=tz_label
        )
        if date_disp:
            header_meta_items.append(f"<span><strong>Date &amp; Time:</strong> {html.escape(date_disp)}</span>")
        if duration_sec is not None:
            header_meta_items.append(f"<span><strong>Duration:</strong> {html.escape(_format_duration_human(duration_sec))}</span>")
        if language:
            header_meta_items.append(f"<span><strong>Language:</strong> {html.escape(_format_language_human(language))}</span>")

        turns = _prepare_compact_transcript_paragraphs(segments, skip_fillers=False)
        rows_html = []
        for turn in turns:
            ts = f"{turn['start_str']} → {turn['end_str']}"
            spk_html, spk_dir = _format_html_runs(turn["speaker"], language)
            txt_html, txt_dir = _format_html_runs(turn["text"], language)
            rtl_cls = " rtl-block" if txt_dir == "rtl" else ""
            rows_html.append(
                '<div class="seg-row">'
                f'<div class="seg-meta"><span class="speaker-badge" dir="{spk_dir}">{spk_html}</span>'
                f'<span class="seg-time">{html.escape(ts)}</span></div>'
                f'<p class="seg-text{rtl_cls}" dir="{txt_dir}">{txt_html}</p>'
                "</div>"
            )

        html_doc = f"""<!DOCTYPE html>
<html lang="{html.escape((language or 'en').lower())}">
<head>
<meta charset="UTF-8" />
<style>
{font_css}
@page {{
  size: letter;
  margin: 0.55in 0.6in 0.72in 0.6in;
  @bottom-left {{
    content: "Generated by BREVORA  •  {footer_title_escaped}";
    font-family: 'NotoSansLocal', 'NotoDevanagariLocal', sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}
  @bottom-right {{
    content: "Page " counter(page) " of " counter(pages);
    font-family: 'NotoSansLocal', sans-serif;
    font-size: 8.5pt;
    color: #64748B;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: 'NotoSansLocal', sans-serif; color: #1E293B; font-size: 10pt; line-height: 1.5; }}
.run-deva {{ font-family: 'NotoDevanagariLocal', sans-serif; }}
.run-arab {{ font-family: 'NotoNaskhArabicLocal', sans-serif; direction: rtl; unicode-bidi: embed; }}
.rtl-block {{ direction: rtl; text-align: right; unicode-bidi: plaintext; }}
header.mom-header {{ background-color: #0B1F3A; color: #FFFFFF; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; border-bottom: 4px solid #14B8A6; }}
.brand-row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }}
.brand-name {{ font-size: 10.5pt; font-weight: 700; letter-spacing: 0.14em; color: #D1FAE5; }}
h1 {{ margin: 0 0 6px 0; font-size: 17pt; color: #FFFFFF; }}
.header-meta {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 8.8pt; color: #CBD5E1; }}
.header-meta strong {{ color: #2DD4BF; }}
.seg-row {{ border: 1px solid #E2E8F0; border-radius: 6px; padding: 6px 10px; margin-bottom: 6px; background: #F8FAFC; break-inside: avoid; }}
.seg-meta {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px; }}
.speaker-badge {{ background-color: #D1FAE5; color: #0B1F3A; font-size: 8.4pt; font-weight: 700; padding: 1px 8px; border-radius: 999px; }}
.seg-time {{ font-size: 8pt; color: #64748B; }}
.seg-text {{ margin: 0; font-size: 9.2pt; }}
</style>
</head>
<body>
  <header class="mom-header">
    <div class="brand-row">{_BREVORA_LOGO_SVG}<span class="brand-name">BREVORA</span></div>
    <h1 dir="{title_dir}">{title_html}</h1>
    {f'<div class="header-meta">{"".join(header_meta_items)}</div>' if header_meta_items else ''}
  </header>
  {"".join(rows_html)}
</body>
</html>"""

        out = Path(output_path)

        def _fpdf_transcript() -> None:
            pdf, base_font = _build_fpdf_renderer(doc_title_raw, language)
            pdf.set_font(base_font, "B", 15)
            pdf.set_text_color(11, 31, 58)
            pdf.multi_cell(pdf.epw, 8, doc_title_raw, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
            for turn in turns:
                line = f"[{turn['start_str']} -> {turn['end_str']}] {turn['speaker']}: {turn['text']}"
                is_rtl = _is_rtl_text(line, language)
                pdf.set_font(base_font, "", 9)
                pdf.set_text_color(30, 41, 59)
                pdf.set_text_shaping(use_shaping_engine=True, direction="rtl" if is_rtl else "ltr")
                pdf.multi_cell(pdf.epw, 5.2, line, align="R" if is_rtl else "L", new_x="LMARGIN", new_y="NEXT")
            out.parent.mkdir(parents=True, exist_ok=True)
            pdf.output(str(out))

        return MeetingReportGenerator._execute_pdf_render(html_doc, out, fallback_fn=_fpdf_transcript)

    @staticmethod
    def generate_transcript_docx(
        output_path: str,
        title: str,
        segments: List[Dict[str, Any]],
        language: Optional[str] = None,
        created_at: Optional[str] = None,
        duration_sec: Optional[float] = None,
        tz_offset_minutes: Optional[int] = None,
        tz_label: Optional[str] = None,
    ) -> str:
        """Generate a standalone transcript-only Word (.docx) file with renamed speakers and timestamps."""
        doc = Document()
        doc_title = f"{title or 'Meeting'} — Full Transcript"
        _add_docx_page_footer(doc, doc_title, language=language)

        brand_p = doc.add_paragraph()
        _add_docx_script_runs(brand_p, "BREVORA  •  MEETING TRANSCRIPT", language="en", bold=True, font_size=Pt(9.5), rgb_color=RGBColor(13, 148, 136))

        title_p = doc.add_paragraph()
        _add_docx_script_runs(title_p, doc_title, language=language, bold=True, font_size=Pt(18), rgb_color=RGBColor(11, 31, 58))

        meta_parts: List[str] = []
        if created_at:
            meta_parts.append(
                f"Date & Time: {_format_datetime_human(created_at, tz_offset_minutes=tz_offset_minutes, tz_label=tz_label)}"
            )
        if duration_sec is not None:
            meta_parts.append(f"Duration: {_format_duration_human(duration_sec)}")
        if language:
            meta_parts.append(f"Language: {_format_language_human(language)}")
        if meta_parts:
            mp = doc.add_paragraph()
            _add_docx_script_runs(mp, "   |   ".join(meta_parts), language="en", font_size=Pt(9.5), rgb_color=RGBColor(71, 85, 105))

        turns = _prepare_compact_transcript_paragraphs(segments, skip_fillers=False)
        for turn in turns:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            _add_docx_script_runs(p, f"[{turn['start_str']} -> {turn['end_str']}] ", language="en", font_size=Pt(8.5), rgb_color=RGBColor(100, 116, 139))
            _add_docx_script_runs(p, f"{turn['speaker']}: ", language=language, bold=True, font_size=Pt(9.5), rgb_color=RGBColor(11, 31, 58))
            _add_docx_script_runs(p, turn["text"], language=language, font_size=Pt(9.5))

        doc.save(output_path)
        return output_path

    @staticmethod
    def generate_transcript_txt(
        output_path: str,
        title: str,
        segments: List[Dict[str, Any]],
        language: Optional[str] = None,
        created_at: Optional[str] = None,
        duration_sec: Optional[float] = None,
        tz_offset_minutes: Optional[int] = None,
        tz_label: Optional[str] = None,
    ) -> str:
        """Generate a clean UTF-8 plain-text transcript file with timestamps and renamed speakers."""
        lines = [
            f"{title or 'Meeting'} — Full Transcript",
            f"Generated by BREVORA",
        ]
        meta_parts: List[str] = []
        if created_at:
            meta_parts.append(
                f"Date: {_format_datetime_human(created_at, tz_offset_minutes=tz_offset_minutes, tz_label=tz_label)}"
            )
        if duration_sec is not None:
            meta_parts.append(f"Duration: {_format_duration_human(duration_sec)}")
        if language:
            meta_parts.append(f"Language: {_format_language_human(language)}")
        if meta_parts:
            lines.append(" | ".join(meta_parts))
        lines.append("-" * 60)
        lines.append("")

        turns = _prepare_compact_transcript_paragraphs(segments, skip_fillers=False)
        for turn in turns:
            lines.append(f"[{turn['start_str']} -> {turn['end_str']}] {turn['speaker']}: {turn['text']}")
            lines.append("")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")
        return str(out)

    @staticmethod
    def generate_comparison_docx(
        output_path: str,
        title: str,
        comparison_metrics: List[Dict[str, Any]],
        language: Optional[str] = None,
    ) -> str:
        """Generate a standalone Word (.docx) report containing Method Comparison Metrics."""
        doc = Document()
        doc_title = f"{title or 'Meeting'} — Model Comparison Report"
        _add_docx_page_footer(doc, doc_title, language=language)

        brand_p = doc.add_paragraph()
        _add_docx_script_runs(brand_p, "BREVORA  •  MODEL COMPARISON REPORT", language="en", bold=True, font_size=Pt(9.5), rgb_color=RGBColor(13, 148, 136))

        title_p = doc.add_paragraph()
        _add_docx_script_runs(title_p, doc_title, language=language, bold=True, font_size=Pt(18), rgb_color=RGBColor(11, 31, 58))

        comp_rows, has_rouge, best_vals = MeetingReportGenerator._prepare_comparison_rows(comparison_metrics)
        if comp_rows:
            h = doc.add_heading("", level=1)
            _add_docx_script_runs(h, "Method Comparison Metrics", language="en", bold=True, font_size=Pt(13), rgb_color=RGBColor(11, 31, 58))
            headers = ["Method", "Time", "Words", "Compression"]
            fields = ["processing_time_sec", "summary_word_count", "compression_ratio"]
            if has_rouge:
                headers.extend(["ROUGE-1", "ROUGE-2", "ROUGE-L"])
                fields.extend(["rouge_1", "rouge_2", "rouge_l"])

            comp_table = doc.add_table(rows=1, cols=len(headers))
            comp_table.style = "Table Grid"
            _prevent_docx_row_split(comp_table.rows[0])
            for idx, title_text in enumerate(headers):
                cell = comp_table.rows[0].cells[idx]
                cell.text = ""
                _add_docx_script_runs(cell.paragraphs[0], title_text, language="en", bold=True, rgb_color=RGBColor(255, 255, 255))
                MeetingReportGenerator._shade_docx_cell(cell, "0B1F3A")

            for item in comp_rows:
                row = comp_table.add_row()
                _prevent_docx_row_split(row)
                row.cells[0].text = ""
                _add_docx_script_runs(row.cells[0].paragraphs[0], str(item.get("label") or item.get("method") or ""), language="en", bold=True)
                is_skipped = bool(item.get("skipped"))
                is_err = bool(item.get("error"))
                for c_idx, field in enumerate(fields, start=1):
                    raw_val = item.get(field)
                    if is_skipped or is_err or raw_val is None:
                        disp = "Skipped" if (is_skipped and field == "processing_time_sec") else "-"
                    elif field == "processing_time_sec":
                        disp = f"{float(raw_val):.2f}s"
                    elif field == "summary_word_count":
                        disp = f"{int(raw_val)}"
                    elif field == "compression_ratio":
                        disp = f"{float(raw_val):.3f}"
                    else:
                        disp = f"{float(raw_val):.4f}"
                    is_best = (
                        not is_skipped
                        and not is_err
                        and raw_val is not None
                        and field in best_vals
                        and float(raw_val) == best_vals[field]
                    )
                    row.cells[c_idx].text = ""
                    _add_docx_script_runs(row.cells[c_idx].paragraphs[0], disp, language="en", bold=is_best)
                    if is_best:
                        MeetingReportGenerator._shade_docx_cell(row.cells[c_idx], "D1FAE5")

            for item in comp_rows:
                ov = str(item.get("overview") or item.get("note") or item.get("error") or "").strip()
                if ov:
                    sub_h = doc.add_heading("", level=2)
                    _add_docx_script_runs(sub_h, str(item.get("label") or item.get("method") or ""), language="en", bold=True)
                    p = doc.add_paragraph()
                    _add_docx_script_runs(p, ov, language=language)

        doc.save(output_path)
        return output_path

    @staticmethod
    def generate_markdown(
        title: str,
        executive_summary: str,
        action_items: List[Dict[str, Any]],
        topics: Optional[List[Dict[str, Any]]] = None,
        decisions: Optional[List[str]] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        """Generate formatted Markdown text of the Meeting Minutes, skipping empty sections."""
        lines = [f"# {title or 'Official Meeting Minutes'}", ""]
        lines.append("*Generated by BREVORA*\n")

        if (executive_summary or "").strip():
            lines.append("## Executive Summary")
            lines.append(executive_summary.strip())
            lines.append("")

        clean_decisions = MeetingReportGenerator._clean_decisions(decisions)
        if clean_decisions:
            lines.append("## Key Decisions")
            for d in clean_decisions:
                lines.append(f"- {d}")
            lines.append("")

        clean_actions = MeetingReportGenerator._clean_actions(action_items)
        if clean_actions:
            lines.append("## Action Items")
            lines.append("| Task | Owner | Deadline | Status |")
            lines.append("|---|---|---|---|")
            for item in clean_actions:
                task = str(item.get("task", "")).replace("|", "-")
                owner = str(item.get("owner") or item.get("assignee") or "Unassigned")
                deadline = str(item.get("deadline") or "Not specified")
                status = str(item.get("status") or "Open")
                lines.append(f"| {task} | {owner} | {deadline} | {status} |")
            lines.append("")

        return "\n".join(lines)
