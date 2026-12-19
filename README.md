# NOVA - Grounded Study Notebook

A NotebookLM-style app built with Streamlit. It only uses your sources and edits only what you ask.

## Features
- **Chat with Sources**: answers come only from your PDFs, notes and videos.
- **YouTube Summary**: paste a link, get a summary and 5 key points (or paste the transcript).
- **Audio Overview**: a spoken MP3 summary of your sources.
- **Exact PDF Editor**: bulk text replacements (`Ali -> Ahmed`, or a CSV with hundreds of rows) that keep the same layout and font style.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (GitHub + Streamlit Cloud)
1. Put `app.py`, `requirements.txt` and `README.md` in your GitHub repo (Mini-LLM).
2. On share.streamlit.io, create the app from that repo, main file `app.py`.
3. In the app's **Settings > Secrets**, add:
```
GEMINI_API_KEY = "your-key-from-aistudio.google.com"
```
   Optional: `GEMINI_MODEL = "gemini-2.5-flash"`

## Notes
- The PDF editor matches fonts to the closest standard family (sans, serif, mono) with the same size, color, bold and italic. Names in non-Latin scripts (e.g. Urdu) may not render.
- If YouTube blocks the transcript on Streamlit Cloud, paste the transcript into the box.
- Open the app on your phone with its Streamlit URL.
