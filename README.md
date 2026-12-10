
**Live demo:** https://pdf-assistant-mariam.streamlit.app

![Chat example](screenshots/chat.png)

# AI PDF Assistant

Upload a PDF (English or Arabic), ask questions about it, and get answers with page citations. Text is extracted locally (with OCR for scanned files), indexed with multilingual embeddings, and only the relevant excerpts are sent to an LLM.

## Features

- Multilingual semantic search (`paraphrase-multilingual-MiniLM-L12-v2`), using FAISS when available and a NumPy fallback otherwise.
- Local OCR (Tesseract, English + Arabic) for scanned or image-based PDFs.
- Streamed answers with page citations.
- Groq as the primary LLM, with automatic failover to Google Gemini.
- The first two pages are always included, and you can ask about a specific page by number ("page 229", "صفحة 229").
- The chat input is locked while an answer is being generated.
- A "Clear File and Conversation" button.

## Requirements

- Python 3.10 or 3.11 recommended (3.13 works but some packages lag behind).
- At least one API key: [Groq](https://console.groq.com/keys) (recommended) and/or [Google AI Studio](https://aistudio.google.com/apikey) (fallback).
- Tesseract OCR with the English and Arabic language packs. It is only used for scanned PDFs or PDFs with poor text extraction.

### Installing Tesseract on Windows

```powershell
winget install UB-Mannheim.TesseractOCR
```

The winget package includes English only. To add Arabic, download `ara.traineddata` from the `tesseract-ocr/tessdata` repository and place it in `C:\Program Files\Tesseract-OCR\tessdata`. Alternatively, use the UB Mannheim installer and select Arabic under "Additional language data".

Check the installation with `tesseract --list-langs`. If the command is not found, set `TESSERACT_CMD` in `.env` (see below).

## Setup

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key
# Only if Tesseract is not in PATH (Windows):
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Run:

```bash
streamlit run app.py
```

On Windows, if Streamlit or `torch` fails to start with a DLL error, install the latest [Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and restart.

The first run downloads the embedding model (about 470 MB) and can take a few minutes. After that it loads from the local cache.

## Deploying to Streamlit Community Cloud

1. Push the project to GitHub. Make sure `.env` is listed in `.gitignore` and is never committed.
2. Add a `packages.txt` file in the project root so Tesseract is installed on the server:

   ```
   tesseract-ocr
   tesseract-ocr-ara
   tesseract-ocr-eng
   ```

3. In the app's **Settings → Secrets**, add your keys:

   ```toml
   GROQ_API_KEY = "your_groq_key"
   GEMINI_API_KEY = "your_gemini_key"
   ```

4. Deploy, and test with a small PDF first. Large files need more memory and time for indexing, and free-tier servers have limited resources.

## Privacy

- The PDF is processed inside the app session and is not intentionally saved to disk or sent in full to any AI provider.
- For each question, the app sends the following to Groq (primary) or Google Gemini (fallback): your question, the last few chat messages, the first two pages of the document, the most relevant text excerpts, and the full text of any page you ask about by number. These excerpts may contain private information. Do not use confidential documents unless you accept the data-handling terms of those providers.
- Session state is session-scoped. "Clear File and Conversation" removes the document, index, and chat from the session. The embedding model is cached globally, but document vectors are never saved to a database or file.
- Keep `.env` private and never commit API keys. If a key has ever been shared or exposed, rotate it.

## Project structure

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state, indexing workflow, chat flow, page-number lookup |
| `pdf_utils.py` | Text extraction, local OCR fallback, page-aware chunking |
| `retriever.py` | Sentence Transformers embeddings and FAISS / NumPy search |
| `llm.py` | Groq streaming with Gemini failover, system prompt, API key loading (`.env` or Streamlit secrets) |

## How it works

1. `pypdf` extracts text per page. If the text is too short or low quality, local OCR runs instead.
2. Pages are split into overlapping chunks (1200 characters, 180 overlap), embedded once, and indexed.
3. For each question, the 6 most similar chunks are retrieved. The first two pages and any page named in the question are added.
4. The LLM answers only from these excerpts and cites page numbers. On 429/503 errors the app retries, then falls back to the next provider.

## Limitations

- Indexing time grows with file size. A 234-page image-only PDF took about 4 minutes on a local CPU, mostly OCR. This happens once per file.
- Retrieval sees only a handful of excerpts, so broad questions ("summarize everything") and "list every place that mentions X" can be incomplete.
- Free-tier LLM limits apply (for Groq, roughly 8K tokens per minute for the default model). Rapid consecutive questions may be delayed or fall back to Gemini.
- Page numbers are the PDF's own page order, which may differ from numbers printed on the pages.
- OCR quality depends on scan quality and installed language packs.
- Model names (`openai/gpt-oss-20b` on Groq, `gemini-3.1-flash-lite` and `gemini-3.8-flash` on Gemini) can be retired by the providers. Update `GROQ_MODEL` and `GEMINI_MODELS` in `llm.py` if you get 404 errors.
- Numbers inside tables are the weakest case: a question about a specific table value can return "not found" when the table chunk is not among the retrieved excerpts, even if it is in the document. Asking about the page number (for example "page 6") reliably returns the page contents.
- Checkbox and radio-button selections drawn as graphics are not visible in extracted text, so the app cannot tell which option is selected.
- Hyperlinks hidden behind words (for example "LinkedIn") appear as plain text without the URL.
- A list that continues across a page break (for example a skills section) can be reported incompletely.
- Arabic OCR quality varies on decorative fonts or low-quality scans.