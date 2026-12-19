import io
import os
import re
import csv
import json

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
    st.session_state.setdefault("edited", None)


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


def llm(prompt, system=None, json_mode=False, video_url=None, max_tokens=None):
    key, last = _key(), ""
    for model in _models():
        for fast in (True, False):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            r = requests.post(url, headers={"x-goog-api-key": key},
                              json=_body(prompt, system, json_mode, video_url, fast, max_tokens), timeout=300)
            if r.status_code == 200:
                try:
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    out = "".join(p.get("text", "") for p in parts)
                except (KeyError, IndexError):
                    out = ""
                if video_url and len(out.strip()) < 80 and fast:
                    last = "Gemini returned an empty answer."
                    continue
                if out.strip():
                    return out
                last = "Gemini returned an empty answer."
                continue
            last = f"Gemini error {r.status_code}: {r.text[:200]}"
            if r.status_code not in (400, 404):
                raise RuntimeError(last)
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


# ---------------------------------------------------------------- exact PDF editing
FAMILIES = {"helv": ["helv", "hebo", "heit", "hebi"],
            "tiro": ["tiro", "tibo", "tiit", "tibi"],
            "cour": ["cour", "cobo", "coit", "cobi"]}


def pick_font(flags, name):
    n = name.lower()
    bold = bool(flags & 16) or "bold" in n
    italic = bool(flags & 2) or "italic" in n or "oblique" in n
    fam = "cour" if flags & 8 or "mono" in n or "courier" in n else \
          "tiro" if flags & 4 or "times" in n or "serif" in n and "sans" not in n else "helv"
    return FAMILIES[fam][int(bold) + 2 * int(italic)]


def bg_color(page, rect, has_bg):
    if not has_bg or rect.x0 < 3:
        return (1, 1, 1)
    try:
        clip = pymupdf.Rect(rect.x0 - 2.5, rect.y0 + rect.height / 2 - 0.5,
                            rect.x0 - 1.5, rect.y0 + rect.height / 2 + 0.5)
        pix = page.get_pixmap(clip=clip, dpi=72)
        r, g, b = pix.pixel(0, 0)[:3]
        return (r / 255, g / 255, b / 255)
    except Exception:
        return (1, 1, 1)


def edit_pdf(data, pairs, match_case):
    doc = pymupdf.open(stream=data, filetype="pdf")
    counts = {old: 0 for old, _ in pairs}
    for page in doc:
        spans = [s for b in page.get_text("dict")["blocks"] if b.get("type") == 0
                 for l in b["lines"] for s in l["spans"]]
        has_bg = bool(page.get_images()) or bool(page.get_drawings())
        inserts = []
        for old, new in pairs:
            for rect in page.search_for(old):
                if match_case:
                    around = pymupdf.Rect(rect.x0 - 1, rect.y0 - 1, rect.x1 + 1, rect.y1 + 1)
                    if old not in page.get_textbox(around):
                        continue
                center = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
                span = next((s for s in spans if pymupdf.Rect(s["bbox"]).contains(center)), None)
                size = span["size"] if span else 11
                color = pymupdf.sRGB_to_pdf(span["color"]) if span else (0, 0, 0)
                font = pick_font(span["flags"], span["font"]) if span else "helv"
                origin = span["origin"][1] if span else rect.y1 - 2
                page.add_redact_annot(rect, fill=bg_color(page, rect, has_bg))
                inserts.append((rect.x0, origin, new, font, size, color))
                counts[old] += 1
        if inserts:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
            for x, y, text, font, size, color in inserts:
                page.insert_text(pymupdf.Point(x, y), text, fontname=font,
                                 fontsize=size, color=color)
    out = doc.tobytes(garbage=3, deflate=True)
    return out, counts


def parse_pairs(instr, csv_file):
    pairs = []
    for line in instr.splitlines():
        m = re.match(r'^\s*["“\']?(.+?)["”\']?\s*(?:->|→|=>)\s*["“\']?(.+?)["”\']?\s*$', line)
        if m:
            pairs.append((m.group(1), m.group(2)))
    if csv_file is not None:
        rows = csv.reader(io.StringIO(csv_file.getvalue().decode("utf-8-sig")))
        for i, row in enumerate(rows):
            if len(row) >= 2 and row[0].strip():
                if i == 0 and row[0].strip().lower() in {"old", "from", "find", "name"}:
                    continue
                pairs.append((row[0].strip(), row[1].strip()))
    if not pairs and instr.strip():
        raw = llm(
            "Convert this instruction into a JSON list of exact text replacements: "
            '[{"old": "...", "new": "..."}]. Include ONLY what the user asked. '
            "Return [] if unclear.\n\nInstruction: " + instr,
            json_mode=True)
        pairs = [(d["old"], d["new"]) for d in json.loads(raw) if d.get("old")]
    seen, clean = set(), []
    for o, n in pairs:
        if o not in seen:
            seen.add(o)
            clean.append((o, n))
    return clean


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
    title("Exact PDF Editor", "Changes only what you ask. Same layout, same fonts.")
    uploader("edit_up")
    if not st.session_state.pdfs:
        st.info("Upload a PDF first.")
    else:
        name = st.selectbox("PDF", list(st.session_state.pdfs))
        instr = st.text_area("What should change? One per line like  Ali -> Ahmed  or plain English",
                             height=130, placeholder="Ali -> Ahmed\nKhan -> Shah")
        csv_file = st.file_uploader("Or upload a CSV with two columns: old, new (for hundreds of changes)",
                                    type=["csv"], key="csv_up")
        case = st.checkbox("Match upper/lower case exactly", value=True)
        if st.button("Apply changes", type="primary"):
            try:
                pairs = parse_pairs(instr, csv_file)
                if not pairs:
                    st.warning("No changes found. Write them like:  old -> new")
                else:
                    with st.spinner("Editing..."):
                        out, counts = edit_pdf(st.session_state.pdfs[name], pairs, case)
                    st.session_state.edited = (name, out, counts)
                    log("✏️", name, f"{sum(counts.values())} replacements", "edit")
            except Exception as e:
                st.error(str(e))
        if st.session_state.edited:
            n, out, counts = st.session_state.edited
            st.success(f"Done: {sum(counts.values())} replacement(s) in {n}.")
            missed = [k for k, v in counts.items() if v == 0]
            if missed:
                st.warning("Not found: " + ", ".join(missed[:20]))
            st.download_button("Download edited PDF", out, f"edited_{n}", "application/pdf",
                               type="primary")
