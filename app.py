import io
import os
import time
import re
import csv
import json
from bisect import bisect_right
from dataclasses import dataclass, field

import requests
import streamlit as st
import pymupdf

st.set_page_config(page_title="NOVA", page_icon="✨", layout="wide")

# ---------------------------------------------------------------- styling
CSS = """
<style>
.stApp {background:#0f0a1f; color:#f1eeff;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#140e2b; border-right:1px solid rgba(255,255,255,.08);}
[data-testid="stSidebar"] * {color:#f1eeff;}
.block-container {padding-top:1.6rem; max-width:1250px;}
h1,h2,h3,p,label,span,div {color:#f1eeff;}
.stButton>button, .stDownloadButton>button {
    background:#1d1640; color:#f1eeff; border:1px solid rgba(255,255,255,.12);
    border-radius:10px; width:100%; text-align:left;}
.stButton>button:hover, .stDownloadButton>button:hover {border-color:#8b6dff; color:#fff;}
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"] {
    background:#5b3fd6; border:none; color:#fff;}
textarea, input, [data-baseweb="select"]>div {
    background:#181230 !important; color:#f1eeff !important;
    border:1px solid rgba(255,255,255,.12) !important; border-radius:10px !important;}
[data-testid="stFileUploader"] section {background:#181230; border:1px dashed #5b3fd6; border-radius:12px;}
[data-testid="stBottom"], [data-testid="stBottom"] > div {background:#0f0a1f !important;}
[data-testid="stChatInput"] {background:#181230; border:1px solid #5b3fd6; border-radius:20px;}
[data-testid="stChatInput"] textarea {border:none !important;}
[data-testid="stChatMessage"] {background:#181230; border-radius:14px;}
.hero {background:#4a2db5; border-radius:16px; padding:18px 22px; display:flex; align-items:center; gap:18px;}
.hero h3 {margin:0 0 4px 0; font-size:20px;}
.hero p {margin:0; color:#d9d0ff; font-size:13px;}
.card {border-radius:14px; padding:14px; min-height:112px;}
.card b {display:block; margin-top:6px; font-size:14px;}
.card small {color:rgba(255,255,255,.7); font-size:12px;}
.panel {background:#181230; border-radius:14px; padding:14px; margin-bottom:12px;}
.muted {color:#a79fc9; font-size:12px;}
.act {display:flex; gap:10px; align-items:center; margin:10px 0;}
.act .ic {font-size:20px;}
.tip {background:#1d1640; border-radius:14px; padding:12px; font-size:12px; color:#a79fc9; line-height:1.5;}
.pill {display:inline-block; background:#5b3fd6; color:#fff; padding:6px 14px; border-radius:16px; font-size:12px;}
@media (max-width:768px) {.hero {flex-direction:column; text-align:center;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s: str):
    s = "\n".join(l.strip() for l in s.splitlines() if l.strip())
    st.markdown(s, unsafe_allow_html=True)


# ---------------------------------------------------------------- state
def init():
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("sources", {})   # name -> text
    st.session_state.setdefault("pdfs", {})      # name -> bytes
    st.session_state.setdefault("seen", set())
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("activity", [])  # (icon, title, detail)
    st.session_state.setdefault("counts", {"chat": 0, "youtube": 0, "audio": 0, "edit": 0})
    st.session_state.setdefault("yt_summary", "")
    st.session_state.setdefault("editors", {})   # pdf name -> {"versions": [bytes], "messages": [dict]}


init()


def log(icon, title, detail, feature=None):
    st.session_state.activity.insert(0, (icon, title, detail))
    st.session_state.activity = st.session_state.activity[:5]
    if feature:
        st.session_state.counts[feature] += 1


def go(page):
    st.session_state.page = page
    st.rerun()


# ---------------------------------------------------------------- AI (Gemini via REST)
def secret(name, default=""):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, default)


GROUNDED = (
    "You are NOVA, a grounded study assistant. Use ONLY the SOURCES provided. "
    "Never add facts, opinions or content of your own. If the answer is not in the "
    "sources, say: 'That is not in your sources.'"
)


def _models():
    custom = secret("GEMINI_MODEL")
    return ([custom] if custom else []) + ["gemini-3.5-flash-lite", "gemini-3.5-flash",
                                           "gemini-2.5-flash-lite", "gemini-2.5-flash"]


def _body(prompt, system, json_mode, video_url, fast, max_tokens=None):
    part = {"fileData": {"fileUri": video_url}}
    if fast:
        part["videoMetadata"] = {"fps": 0.5}
    parts = ([part] if video_url else []) + [{"text": prompt}]
    cfg = {"temperature": 0.2}
    if max_tokens:
        cfg["maxOutputTokens"] = max_tokens
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    if video_url:
        cfg["mediaResolution"] = "MEDIA_RESOLUTION_LOW"
    if fast:
        cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": cfg}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def _key():
    key = secret("GEMINI_API_KEY") or st.session_state.get("api_key", "")
    if not key:
        raise RuntimeError("Add your GEMINI_API_KEY in Settings (sidebar) or in Streamlit secrets.")
    return key


RETRYABLE = {429, 500, 503, 504}


def llm(prompt, system=None, json_mode=False, video_url=None, max_tokens=None):
    """Calls Gemini. If Google is busy, tries the next model and waits briefly before retrying."""
    key, last, busy = _key(), "", False
    for attempt in range(3):
        busy = False
        for model in _models():
            for fast in (True, False):
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                try:
                    r = requests.post(url, headers={"x-goog-api-key": key}, timeout=300,
                                      json=_body(prompt, system, json_mode, video_url, fast, max_tokens))
                except requests.RequestException as e:
                    last, busy = f"Network error: {e}", True
                    break
                if r.status_code == 200:
                    try:
                        parts = r.json()["candidates"][0]["content"]["parts"]
                        out = "".join(p.get("text", "") for p in parts)
                    except (KeyError, IndexError):
                        out = ""
                    if out.strip() and not (video_url and fast and len(out.strip()) < 80):
                        return out
                    last = "Gemini returned an empty answer."
                    continue
                last = f"Gemini error {r.status_code}: {r.text[:200]}"
                if r.status_code in RETRYABLE:
                    busy = True
                    break
                if r.status_code not in (400, 404):
                    raise RuntimeError(last)
        if not busy:
            break
        time.sleep(2 * (attempt + 1))
    if busy:
        raise RuntimeError("Google's AI is busy right now. Please try again in a minute.")
    raise RuntimeError(last)


def llm_stream(prompt, system=None, video_url=None):
    """Yields text as it is generated, so the answer appears right away."""
    key, last = _key(), ""
    for model in _models():
        for fast in (True, False):
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
                   ":streamGenerateContent?alt=sse")
            r = requests.post(url, headers={"x-goog-api-key": key}, stream=True, timeout=120,
                              json=_body(prompt, system, False, video_url, fast))
            if r.status_code != 200:
                last = f"Gemini error {r.status_code}: {r.text[:200]}"
                if r.status_code not in (400, 404):
                    raise RuntimeError(last)
                continue
            for line in r.iter_lines(decode_unicode=True):
                if line and line.startswith("data:"):
                    try:
                        chunk = json.loads(line[5:])
                        for p in chunk["candidates"][0]["content"].get("parts", []):
                            yield p.get("text", "")
                    except (KeyError, IndexError, ValueError):
                        continue
            return
    raise RuntimeError(last)


def sources_text(limit=60000):
    parts = [f"### {n}\n{t}" for n, t in st.session_state.sources.items()]
    return "\n\n".join(parts)[:limit]


# ---------------------------------------------------------------- study notes
DEPTHS = {"Brief": 2000, "Detailed": 8000, "Comprehensive": 16000}


def notes_prompt(depth):
    if depth == "Brief":
        return "Give a short overview and the 5 most important points (about 250 words)."
    level = ("detailed study notes" if depth == "Detailed"
             else "very thorough, exam-ready study notes that miss nothing")
    return f"""Write {level} in Markdown with these sections:
## Overview
What the video is about, who is speaking, and the main message, in one solid paragraph.
## Detailed breakdown
Go through the video in order. For each topic use a ### heading, then explain it fully: the claims made, the reasoning, specific facts, numbers, names, examples, and any steps or demonstrations. Never compress several topics into one line.
## Key concepts and terms
Define each important term exactly as the video explains it.
## Takeaways
The main conclusions the viewer should remember.
## Review questions
Five questions with short answers to test understanding.
Rules: use only what is in the video; add no outside facts; keep every specific detail (numbers, names, examples); the length must grow with the length and density of the video; no filler."""


def show_notes(text):
    st.markdown("---")
    st.markdown(text)
    st.download_button("Download notes (.md)", text, "notes.md", "text/markdown")


# ---------------------------------------------------------------- sources
def ingest(files):
    for f in files or []:
        sig = (f.name, f.size)
        if sig in st.session_state.seen:
            continue
        st.session_state.seen.add(sig)
        data = f.getvalue()
        if f.name.lower().endswith(".pdf"):
            doc = pymupdf.open(stream=data, filetype="pdf")
            st.session_state.sources[f.name] = "\n".join(p.get_text() for p in doc)
            st.session_state.pdfs[f.name] = data
            log("📄", f.name, f"{len(doc)} pages added")
        else:
            st.session_state.sources[f.name] = data.decode("utf-8", errors="ignore")
            log("📝", f.name, "text added")


def uploader(key):
    files = st.file_uploader("Upload PDF or text files", type=["pdf", "txt", "md"],
                             accept_multiple_files=True, key=key)
    ingest(files)


# ---------------------------------------------------------------- exact PDF editing engine
# Strategy: only the characters that must change are removed (a redaction with no fill, so the
# background, images and lines underneath stay untouched). The new text is written at the same
# baseline, size and colour, in the original embedded font whenever it can draw every character,
# otherwise in the closest standard font. Nothing else on the page is modified.
IMG_NONE = getattr(pymupdf, "PDF_REDACT_IMAGE_NONE", 0)
ART_NONE = getattr(pymupdf, "PDF_REDACT_LINE_ART_NONE", 0)
BASE_FONTS = {"sans": ["helv", "hebo", "heit", "hebi"],
              "serif": ["tiro", "tibo", "tiit", "tibi"],
              "mono": ["cour", "cobo", "coit", "cobi"]}


@dataclass
class Edit:
    redact: "pymupdf.Rect"   # area whose old glyphs are removed
    x: float                 # where the new text starts
    y: float                 # baseline of the new text
    text: str
    span: dict               # style source: font, size, colour, flags
    limit: float             # right-most x the new text may reach
    keys: list               # the "find" strings this edit covers (for the report)


@dataclass
class EditResult:
    counts: dict
    pages: list = field(default_factory=list)
    substituted: set = field(default_factory=set)
    skipped: dict = field(default_factory=dict)


def base_font_name(flags, name):
    n = name.lower()
    bold = bool(flags & 16) or "bold" in n or "black" in n
    italic = bool(flags & 2) or "italic" in n or "oblique" in n
    if flags & 8 or "mono" in n or "courier" in n:
        family = "mono"
    elif flags & 4 or "times" in n or ("serif" in n and "sans" not in n):
        family = "serif"
    else:
        family = "sans"
    return BASE_FONTS[family][int(bold) + 2 * int(italic)]


def span_text(span):
    return "".join(c["c"] for c in span["chars"])


def page_lines(page):
    """Text lines of a page, each a list of spans that carry per-character data."""
    lines = []
    for block in page.get_text("rawdict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s.get("chars")]
            if spans:
                lines.append(spans)
    return lines


def embedded_font(doc, page, font_name):
    """The font program embedded in the PDF for this span, if it can be reused."""
    def norm(n):
        return re.sub(r"[^a-z0-9]", "", n.split("+")[-1].lower())

    short = norm(font_name)
    for f in page.get_fonts(full=True):
        other = norm(f[3])
        if other and (other == short or (len(short) >= 4 and (short in other or other in short))):
            try:
                _, ext, _, buf = doc.extract_font(f[0])
                if buf and ext in ("ttf", "otf"):
                    return pymupdf.Font(fontbuffer=buf)
            except Exception:
                return None
    return None


def can_draw(font, text):
    return font is not None and all(font.has_glyph(ord(c)) for c in text if not c.isspace())


def resolve_font(doc, page, span, text, cache):
    """(font, kept_original). font is None if no available font can draw the text."""
    name = span["font"]
    if name not in cache:
        cache[name] = embedded_font(doc, page, name)
    if can_draw(cache[name], text):
        return cache[name], True
    fallback = pymupdf.Font(base_font_name(span["flags"], name))
    # A standard font (Helvetica, Times, Courier) is the same font, so it is not a substitution.
    standard = cache[name] is None and re.match(r"(helvetica|arial|times|courier)", name.lower()) is not None
    return (fallback, standard) if can_draw(fallback, text) else (None, False)


def plan_line(spans, pattern, lookup, ignore_case, page_right, counts):
    """Edits for one text line: rewrite each span from its first match to its end."""
    edits = []
    for i, span in enumerate(spans):
        chars, text = span["chars"], span_text(span)
        first = pattern.search(text)
        if not first:
            continue
        offsets, pos = [], 0
        for c in chars:
            offsets.append(pos)
            pos += len(c["c"])
        idx = max(0, bisect_right(offsets, first.start()) - 1)
        keys = []

        def swap(m):
            old, new = lookup[m.group(0).lower() if ignore_case else m.group(0)]
            keys.append(old)
            return new

        tail_new = pattern.sub(swap, text[offsets[idx]:])
        for k in keys:
            counts[k] += 1
        ox, oy = chars[idx]["origin"]
        _, y0, x1, y1 = span["bbox"]
        pad = (y1 - y0) * 0.2
        limit = spans[i + 1]["bbox"][0] if i + 1 < len(spans) else page_right
        edits.append(Edit(pymupdf.Rect(ox + 0.3, y0 + pad, x1 - 0.3, y1 - pad),
                          ox, oy, tail_new, span, limit, keys))
    return edits


def plan_fallback(page, old, new, match_case, page_right):
    """Edits for text that is split across spans (found with the page search)."""
    spans = [s for line in page_lines(page) for s in line]
    edits = []
    for rect in page.search_for(old):
        if match_case:
            around = pymupdf.Rect(rect.x0 - 1, rect.y0 - 1, rect.x1 + 1, rect.y1 + 1)
            if old not in page.get_textbox(around):
                continue
        center = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        span = next((s for s in spans if pymupdf.Rect(s["bbox"]).contains(center)), None)
        if span is None:
            continue
        pad = rect.height * 0.2
        edits.append(Edit(pymupdf.Rect(rect.x0 + 0.3, rect.y0 + pad, rect.x1 - 0.3, rect.y1 - pad),
                          rect.x0, span["chars"][0]["origin"][1], new, span, page_right, [old]))
    return edits


def apply_edits(doc, page, edits, result):
    cache, writers, kept = {}, {}, []
    for e in edits:
        font, original = resolve_font(doc, page, e.span, e.text, cache) if e.text else (None, True)
        if e.text and font is None:
            for k in e.keys:
                result.counts[k] -= 1
                result.skipped[k] = result.skipped.get(k, 0) + 1
            continue
        if not original:
            result.substituted.add(e.span["font"].split("+")[-1])
        kept.append((e, font))
    if not kept:
        return
    for e, _ in kept:
        page.add_redact_annot(e.redact, fill=False)
    page.apply_redactions(images=IMG_NONE, graphics=ART_NONE)
    for e, font in kept:
        if not e.text.strip():
            continue
        size = e.span["size"]
        width = font.text_length(e.text, fontsize=size)
        room = e.limit - e.x - 1
        if width > room > 0:
            size *= max(0.8, room / width)
        color = tuple(pymupdf.sRGB_to_pdf(e.span["color"]))
        writer = writers.setdefault(color, pymupdf.TextWriter(page.rect))
        writer.append((e.x, e.y), e.text, font=font, fontsize=size)
    for color, writer in writers.items():
        writer.write_text(page, color=color)
    result.pages.append(page.number)


def edit_pdf(data, pairs, match_case=True):
    """Apply [(find, replace), ...] to the PDF. Returns (new_pdf_bytes, EditResult)."""
    pairs = [(o, n) for o, n in dict(pairs).items() if o]
    counts = {o: 0 for o, _ in pairs}
    result = EditResult(counts)
    if not pairs:
        return data, result
    lookup = {(o if match_case else o.lower()): (o, n) for o, n in pairs}
    pattern = re.compile("|".join(re.escape(o) for o in sorted(counts, key=len, reverse=True)),
                         0 if match_case else re.I)
    doc = pymupdf.open(stream=data, filetype="pdf")
    planned = {}
    for page in doc:
        right = page.rect.x1 - 18
        for spans in page_lines(page):
            planned.setdefault(page.number, []).extend(
                plan_line(spans, pattern, lookup, not match_case, right, counts))
    for old, new in [p for p in pairs if counts[p[0]] == 0]:
        for page in doc:
            found = plan_fallback(page, old, new, match_case, page.rect.x1 - 18)
            counts[old] += len(found)
            planned.setdefault(page.number, []).extend(found)
    for number, edits in planned.items():
        apply_edits(doc, doc[number], edits, result)
    out = doc.tobytes(garbage=1, deflate=True) if result.pages else data
    doc.close()
    return out, result


def parse_list(text, csv_file):
    """Pairs from 'old -> new' lines and/or a two-column CSV."""
    pairs = []
    for line in text.splitlines():
        m = re.match(r'^\s*["“\']?(.+?)["”\']?\s*(?:->|→|=>)\s*["“\']?(.*?)["”\']?\s*$', line)
        if m:
            pairs.append((m.group(1), m.group(2)))
    if csv_file is not None:
        for i, row in enumerate(csv.reader(io.StringIO(csv_file.getvalue().decode("utf-8-sig")))):
            if len(row) >= 2 and row[0].strip():
                if i == 0 and row[0].strip().lower() in {"old", "from", "find"}:
                    continue
                pairs.append((row[0].strip(), row[1].strip()))
    return pairs


def pdf_text(data):
    doc = pymupdf.open(stream=data, filetype="pdf")
    text = "\n".join(f"=== Page {p.number + 1} ===\n{p.get_text()}" for p in doc)
    doc.close()
    return text[:150000]


def previews(data, pages, limit=2):
    doc = pymupdf.open(stream=data, filetype="pdf")
    out = [(f"Page {n + 1} after the edit", doc[n].get_pixmap(dpi=80).tobytes("png"))
           for n in sorted(set(pages))[:limit]]
    doc.close()
    return out


# ---------------------------------------------------------------- PDF assistant (chat + edits)
EDITOR_SYSTEM = """You are NOVA, an assistant for one PDF document. You receive the PDF text, the recent conversation and the user's latest message. Reply with JSON only:
{"type": "answer" | "edit" | "clarify", "reply": "<text for the user>", "edits": [{"find": "<exact text>", "replace": "<new text>"}]}

Rules:
- Question about the PDF: type "answer". Use ONLY the PDF text. If it is not there, say so. edits is [].
- Request to change, correct, rename, update or remove something: type "edit". Put every needed replacement in edits. "find" must be copied character for character from the PDF text. Use "replace": "" to delete text. Change only what the user asked and nothing else. If the user wants a name changed everywhere, one edit is enough because it applies to all places. In reply, say briefly what you are changing.
- If the request is unclear, or needs something other than text changes (moving images, restyling, reordering pages): type "clarify" and explain or ask one short question.
- Never invent content the user did not provide. Reply in the language of the user."""


def plan_request(text, messages, user_msg):
    history = "\n".join(f"{m['role']}: {m['text'][:500]}" for m in messages[-6:])
    raw = llm(f"PDF TEXT:\n{text}\n\nCONVERSATION:\n{history}\n\nUSER MESSAGE:\n{user_msg}",
              system=EDITOR_SYSTEM, json_mode=True, max_tokens=8000)
    found = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(found.group(0) if found else raw)
    except ValueError:
        return {"type": "answer", "reply": raw, "edits": []}
    edits = [(str(e.get("find", "")), str(e.get("replace", ""))) for e in data.get("edits") or []
             if isinstance(e, dict) and e.get("find")]
    return {"type": data.get("type", "answer"), "reply": str(data.get("reply", "")), "edits": edits}


def edit_report(pairs, result):
    if len(pairs) <= 15:
        lines = []
        for old, new in pairs:
            n = result.counts.get(old, 0)
            what = f"**{old}** → **{new}**" if new else f"deleted **{old}**"
            if n:
                extra = (f", {result.skipped[old]} skipped because the PDF's font cannot draw the new text"
                         if old in result.skipped else "")
                lines.append(f"✅ {what} ({n} place{'s' if n != 1 else ''}{extra})")
            elif old in result.skipped:
                lines.append(f"⚠️ **{old}** skipped: the PDF's font cannot draw the new text")
            else:
                lines.append(f"❌ **{old}** was not found")
    else:
        done = sum(1 for o, _ in pairs if result.counts.get(o, 0))
        lines = [f"✅ {done} of {len(pairs)} items changed ({sum(result.counts.values())} places in total)"]
        missing = [o for o, _ in pairs if not result.counts.get(o, 0)]
        if missing:
            lines.append("❌ Not found: " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
    if result.substituted:
        lines.append("ℹ️ A font in this PDF is only partly embedded, so the closest matching font was used "
                     "for the changed words.")
    return "\n\n".join(lines)


def run_edit(ed, pairs, lead=""):
    out, result = edit_pdf(ed["versions"][-1], pairs)
    msg = {"role": "assistant", "text": (lead + "\n\n" if lead else "") + edit_report(pairs, result)}
    if sum(result.counts.values()) and out is not ed["versions"][-1]:
        ed["versions"].append(out)
        if len(ed["versions"]) > 11:
            del ed["versions"][1]
        msg["previews"] = previews(out, result.pages)
        log("✏️", "PDF edited", f"{sum(result.counts.values())} replacements", "edit")
    return msg


def handle_turn(ed, user_msg):
    text = pdf_text(ed["versions"][-1])
    if not text.strip():
        return {"role": "assistant", "text": "This PDF has no selectable text (it looks like a scan), "
                                              "so I cannot read or edit it."}
    try:
        plan = plan_request(text, ed["messages"], user_msg)
        if plan["type"] == "edit" and plan["edits"]:
            return run_edit(ed, plan["edits"], plan["reply"])
        return {"role": "assistant", "text": plan["reply"] or "I could not work out what to do. Please rephrase."}
    except Exception as e:
        return {"role": "assistant", "text": f"Error: {e}"}


# ---------------------------------------------------------------- YouTube
def video_id(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def get_transcript(vid):
    from youtube_transcript_api import YouTubeTranscriptApi
    try:
        t = YouTubeTranscriptApi().fetch(vid)
        return " ".join(s.text for s in t)
    except AttributeError:
        t = YouTubeTranscriptApi.get_transcript(vid)
        return " ".join(s["text"] for s in t)


# ---------------------------------------------------------------- layout: sidebar
PAGES = [("Home", ":material/home:"), ("Chat with Sources", ":material/forum:"),
         ("YouTube Summary", ":material/smart_display:"),
         ("Audio Overview", ":material/headphones:"), ("PDF Editor", ":material/edit_document:")]

with st.sidebar:
    html("""<div style="display:flex;align-items:center;gap:8px;padding:4px 0 12px;">
    <span style="font-size:26px;">✨</span>
    <div><div style="font-size:20px;font-weight:600;line-height:1.1;">NOVA</div>
    <div class="muted">Your AI study companion</div></div></div>""")
    for name, icon in PAGES:
        active = st.session_state.page == name
        if st.button(name, key=f"nav_{name}", icon=icon, use_container_width=True,
                     type="primary" if active else "secondary"):
            go(name)
    st.divider()
    done = sum(1 for v in st.session_state.counts.values() if v)
    pct = done * 25
    html(f"""<div class="tip"><b style="color:#f1eeff;">Keep going!</b><br>
    {len(st.session_state.sources)} source(s) added
    <div style="height:5px;border-radius:3px;background:#2e2560;margin-top:8px;">
    <div style="width:{pct}%;height:5px;border-radius:3px;background:#8b6dff;"></div></div></div>""")
    if not secret("GEMINI_API_KEY"):
        with st.expander("Settings"):
            st.session_state.api_key = st.text_input("Gemini API key", type="password",
                                                     value=st.session_state.get("api_key", ""))

page = st.session_state.page


def title(text, sub=""):
    html(f"<h2 style='margin:0;'>{text}</h2><p class='muted'>{sub}</p>")


def need_sources():
    if not st.session_state.sources:
        st.info("No sources yet. Upload a file on Home or add a YouTube video first.")
        return True
    return False


# ---------------------------------------------------------------- pages
if page == "Home":
    main, side = st.columns([3.2, 1.2], gap="large")
    with main:
        html("""<h1 style="margin:0;font-size:30px;">Hello, <span style="color:#8b6dff;">Aryanic!</span> 👋</h1>
        <p class="muted">Your personal AI study companion is here to help you learn, understand and excel.</p>""")
        html("""<div class="hero">
        <svg width="96" height="86" viewBox="0 0 74 66"><rect x="12" y="10" width="50" height="40" rx="16" fill="#f1eeff"/>
        <rect x="19" y="18" width="36" height="24" rx="10" fill="#1a1238"/><circle cx="30" cy="30" r="4" fill="#5de0e6"/>
        <circle cx="44" cy="30" r="4" fill="#5de0e6"/><rect x="4" y="24" width="8" height="14" rx="4" fill="#8b6dff"/>
        <rect x="62" y="24" width="8" height="14" rx="4" fill="#8b6dff"/><rect x="34" y="2" width="6" height="8" rx="3" fill="#8b6dff"/></svg>
        <div><h3>Let's make studying easier together!</h3>
        <p>Upload your files, ask questions, and get exact edits with NOVA.</p></div></div>""")
        uploader("home_up")
        with st.expander("Paste notes as a source"):
            note = st.text_area("Notes", height=120, key="note_box")
            if st.button("Add notes", key="add_note") and note.strip():
                st.session_state.sources["My notes"] = note
                log("📝", "My notes", "text added")
                st.rerun()

        st.markdown("#### ⚡ Quick actions")
        cards = [("#1b2a63", "💬", "Chat with sources", "Ask your documents", "Chat with Sources"),
                 ("#4a1d1d", "▶️", "YouTube summary", "Paste a link", "YouTube Summary"),
                 ("#4a2a17", "🎧", "Audio overview", "Listen to your notes", "Audio Overview"),
                 ("#3a1f6b", "✏️", "Edit PDF exactly", "Bulk changes, same format", "PDF Editor")]
        cols = st.columns(4)
        for c, (bg, ic, t, sub, target) in zip(cols, cards):
            with c:
                html(f"""<div class="card" style="background:{bg};"><span style="font-size:22px;">{ic}</span>
                <b>{t}</b><small>{sub}</small></div>""")
                if st.button("Open", key=f"q_{target}"):
                    go(target)

        counts = st.session_state.counts
        mx = max(list(counts.values()) + [1])
        bars = "".join(
            f"""<div style="flex:1;text-align:center;"><div style="height:{max(8, int(60 * v / mx))}px;
            background:{'#3ddbc0' if v else '#2e2560'};border-radius:3px;"></div>
            <div class="muted">{k}</div></div>""" for k, v in counts.items())
        circ = 163.4
        html(f"""<div class="panel" style="display:flex;align-items:center;gap:22px;">
        <svg width="84" height="84" viewBox="0 0 64 64"><circle cx="32" cy="32" r="26" fill="none" stroke="#2e2560" stroke-width="7"/>
        <circle cx="32" cy="32" r="26" fill="none" stroke="#3ddbc0" stroke-width="7" stroke-linecap="round"
        stroke-dasharray="{circ * pct / 100:.1f} {circ}" transform="rotate(-90 32 32)"/>
        <text x="32" y="37" text-anchor="middle" font-size="14" font-weight="600" fill="#f1eeff">{pct}%</text></svg>
        <div style="flex:1;"><b>Your study progress</b><div class="muted">Features tried</div>
        <div style="display:flex;align-items:flex-end;gap:10px;margin-top:8px;height:84px;">{bars}</div></div></div>""")
    with side:
        rows = "".join(
            f"<div class='act'><span class='ic'>{ic}</span><div>{t}<div class='muted'>{d}</div></div></div>"
            for ic, t, d in st.session_state.activity
        ) or "<p class='muted'>Nothing yet. Upload a document to start.</p>"
        html(f"<div class='panel'><b>🕘 Recent activity</b>{rows}</div>")
        html("""<div class="tip"><b style="color:#f1eeff;">💡 Tip</b><br>Say exactly what to change, like
        "Ali -> Ahmed". NOVA edits only that and changes nothing else.</div>""")

elif page == "Chat with Sources":
    title("Chat with Sources", "Answers come only from your sources.")
    uploader("chat_up")
    if not need_sources():
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["text"])
        q = st.chat_input("Ask anything about your study material...")
        if q:
            st.session_state.chat.append({"role": "user", "text": q})
            history = "\n".join(f"{m['role']}: {m['text']}" for m in st.session_state.chat[-6:])
            try:
                ans = llm(f"SOURCES:\n{sources_text()}\n\nCONVERSATION:\n{history}\n\nAnswer the last user message.",
                          system=GROUNDED)
            except Exception as e:
                ans = f"Error: {e}"
            st.session_state.chat.append({"role": "assistant", "text": ans})
            log("💬", "Chat", q[:40], "chat")
            st.rerun()

elif page == "YouTube Summary":
    title("YouTube Summary", "Paste a link and get the key points.")
    url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
    depth = st.radio("Detail level", list(DEPTHS), index=1, horizontal=True)
    manual = st.text_area("If the transcript cannot be fetched, paste it here (optional)", height=100)
    shown = False
    if st.button("Summarize", type="primary"):
        text = manual.strip()
        vid = video_id(url)
        if not text and not vid:
            st.error("That does not look like a YouTube link.")
        else:
            try:
                if not text:
                    try:
                        from concurrent.futures import ThreadPoolExecutor
                        text = ThreadPoolExecutor(1).submit(get_transcript, vid).result(timeout=4)
                    except Exception:
                        text = ""
                with st.spinner("Writing your notes..."):
                    if text:
                        summary = llm(f"SOURCE TRANSCRIPT:\n{text[:200000]}\n\n" + notes_prompt(depth),
                                      system=GROUNDED, max_tokens=DEPTHS[depth])
                    else:
                        summary = llm(notes_prompt(depth), system=GROUNDED, max_tokens=DEPTHS[depth],
                                      video_url=f"https://www.youtube.com/watch?v={vid}")
                st.session_state.yt_summary = summary
                st.session_state.sources[f"YouTube {vid or 'notes'}"] = text or summary
                log("▶️", "YouTube notes", url[:40] or "pasted transcript", "youtube")
                show_notes(summary)
                shown = True
            except Exception as e:
                st.error(f"Could not summarize this video: {e}. Make sure it is public, or paste the transcript above.")
    if st.session_state.yt_summary and not shown:
        show_notes(st.session_state.yt_summary)

elif page == "Audio Overview":
    title("Audio Overview", "Listen to a spoken summary of your sources.")
    uploader("audio_up")
    if not need_sources():
        picks = st.multiselect("Sources to include", list(st.session_state.sources),
                               default=list(st.session_state.sources))
        if st.button("Generate audio", type="primary") and picks:
            try:
                from gtts import gTTS
                text = "\n\n".join(st.session_state.sources[p] for p in picks)[:50000]
                with st.spinner("Writing the script and recording..."):
                    script = llm(f"SOURCES:\n{text}\n\nWrite a spoken overview of about 600 words that covers every major topic with its key details. "
                                 "Plain sentences, no headings or symbols. Use only the sources.",
                                 system=GROUNDED)
                    buf = io.BytesIO()
                    gTTS(script, lang="en").write_to_fp(buf)
                st.audio(buf.getvalue(), format="audio/mp3")
                st.download_button("Download MP3", buf.getvalue(), "overview.mp3", "audio/mp3")
                with st.expander("Script"):
                    st.write(script)
                log("🎧", "Audio overview", f"{len(picks)} source(s)", "audio")
            except Exception as e:
                st.error(str(e))

elif page == "PDF Editor":
    title("PDF Editor", "Ask about your PDF, or tell me what to change. Everything else stays exactly as it is.")
    uploader("edit_up")
    if not st.session_state.pdfs:
        st.info("Upload a PDF to begin.")
    else:
        name = st.selectbox("PDF", list(st.session_state.pdfs))
        ed = st.session_state.editors.setdefault(
            name, {"versions": [st.session_state.pdfs[name]], "messages": []})
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            if len(ed["versions"]) > 1:
                st.download_button("Download edited PDF", ed["versions"][-1], f"edited_{name}",
                                   "application/pdf", type="primary")
            else:
                st.caption("No changes yet. This is your original PDF.")
        with c2:
            if len(ed["versions"]) > 1 and st.button("Undo last edit", key="undo"):
                ed["versions"].pop()
                ed["messages"].append({"role": "assistant", "text": "Undid the last edit."})
                st.rerun()
        with c3:
            if len(ed["versions"]) > 1 and st.button("Back to original", key="reset"):
                del ed["versions"][1:]
                ed["messages"].append({"role": "assistant", "text": "Restored your original PDF."})
                st.rerun()

        with st.chat_message("assistant"):
            st.markdown("Ask me anything about this PDF, or tell me what to change. For example: "
                        "*Who is the author?*  or  *Change the name Ali to Ahmed everywhere.*")
        for m in ed["messages"]:
            with st.chat_message(m["role"]):
                st.markdown(m["text"])
                for caption, img in m.get("previews", []):
                    st.image(img, caption=caption)

        with st.expander("Many changes at once (list or CSV)"):
            lst = st.text_area("One change per line, like  old -> new", height=110, key="bulk_text")
            csv_file = st.file_uploader("Or a CSV with two columns: old, new", type=["csv"], key="bulk_csv")
            if st.button("Apply list", key="bulk_go"):
                pairs = parse_list(lst, csv_file)
                if not pairs:
                    st.warning("No changes found. Write them like:  old -> new")
                else:
                    with st.spinner("Editing..."):
                        ed["messages"].append({"role": "user", "text": f"Apply a list of {len(pairs)} change(s)."})
                        ed["messages"].append(run_edit(ed, pairs))
                    st.rerun()

        q = st.chat_input("Ask about the PDF or describe a change...")
        if q:
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Working on it..."):
                    reply = handle_turn(ed, q)
            ed["messages"].append({"role": "user", "text": q})
            ed["messages"].append(reply)
            st.rerun()
