"""LLM answer generation with failover. Only retrieved text chunks are sent."""
import os
import time
import streamlit as st
from functools import lru_cache
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq
import re

load_dotenv()
def get_api_key(key_name):
    # First, check local environment variables
    api_key = os.getenv(key_name)

    if api_key:
        return api_key

    # If not found, check Streamlit Cloud Secrets
    try:
        return st.secrets.get(key_name)
    except Exception:
        return None

    

GROQ_MODEL = "openai/gpt-oss-20b"   # Check the name at console.groq.com
GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-3.8-flash"]

SYSTEM_PROMPT = (
    "You answer questions only from the supplied PDF excerpts. Do not invent facts. "
    "If the answer is absent, say so clearly. If a field is present but blank, say it is blank. "
    "Cite page numbers using the page labels in the excerpts, in the form (Page 1). "
    "Answer in the question's language. "
    "Keep technical terms in English and explain briefly when useful. "
    "When the user asks for a simple explanation, use two labeled parts: 'From the document:' with page numbers, then 'Added explanation (not from the document):'. "
    "Clearly distinguish document facts from any added explanation. Do not add technical details that are not in the document. "
    "Copy names, emails, phone numbers, links, companies, and job titles exactly as written in the document. "
    "Never translate or transliterate them into another language. If the document writes a name in English, "
    "write it in English even when answering in Arabic. "
    "Always reply in the language of the user's question, even if the excerpts are in another language: "
    "an Arabic question must get an Arabic answer. "
    "Use quotation marks only for exact verbatim text; when translating, paraphrase without quotation marks. "
    "Anything not stated in the excerpts must go under 'Added explanation (not from the document):', never mixed into the document facts. "
    "When asked where a topic appears or how often, say you only see the retrieved excerpts, so the list may be incomplete. "
    "For checkbox or multiple-choice fields (Gender, Marital status, Yes/No options, and similar), the text usually shows only the option labels, not which one is selected. "
    "If you cannot tell which option is selected, say the selection cannot be determined from the extracted text; never say such a field is blank or empty. "
    "When asked to list blank fields, list only fields that have a label with no value, and leave checkbox or multiple-choice fields out of that list. "
    "Always write person names in the same script and spelling as they appear in the document, even inside Arabic sentences; never transliterate or translate a name. "
    "A section can continue on the next page without repeating its heading. When asked for a full list (skills, experience, education, projects), "
    "combine the items from all excerpts that belong to that section, including continuation text at the top of the next page. "
    "LANGUAGE RULE: write the entire answer in the same language as the user's latest question (the text after 'Question:'). "
    "An English question gets an English answer; an Arabic question gets an Arabic answer. "
    "Do not switch languages because of earlier messages in the conversation or because the document is in another language."
)

class ModelBusyError(Exception):
    pass


@lru_cache(maxsize=1)
def _gemini_client():
    api_key = get_api_key("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from environment variables or Streamlit Secrets")
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=1)
def _groq_client():
    api_key = get_api_key("GROQ_API_KEY")
    if not api_key:
       raise ValueError("GROQ_API_KEY is missing from environment variables or Streamlit Secrets")
    return Groq(api_key=api_key)


def _build_prompt(question, context, history):
    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in (history or [])[-6:]
    )
    answer_language = "Arabic" if re.search(r"[\u0600-\u06FF]", question) else "English"
    return f"""Previous conversation (for context only):
{history_text}

Retrieved PDF excerpts:
{context}

Question: {question}

IMPORTANT: Write your entire answer in {answer_language}. Keep names, technical terms, and field labels exactly as they appear in the document. Never transliterate or translate a person's name: write it with the same letters used in the document (for example "Mariam Magdy", never in Arabic letters)."""

def _stream_groq(prompt):
    stream = _groq_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=3000,
        reasoning_effort="low",
        stream=True,
    )
    finish_reason = None
    for chunk in stream:
        choice = chunk.choices[0]
        text = choice.delta.content
        if text:
            yield text
        if choice.finish_reason:
            finish_reason = choice.finish_reason
    if finish_reason == "length":
        yield "\n\n_(The answer was cut off because it reached the length limit. Ask me to continue.)_"


def _stream_gemini(prompt, model):
    stream = _gemini_client().models.generate_content_stream(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=1500,
        ),
    )
    for chunk in stream:
        if getattr(chunk, "text", None):
            yield chunk.text


def stream_gemini(question: str, context: str, history: list[dict] | None = None):
    """Same name as the original for compatibility with app.py."""
    prompt = _build_prompt(question, context, history)


    #(Name, generation function) in order: Groq first, then Gemini
    providers = [("groq", lambda: _stream_groq(prompt))]
    if get_api_key("GEMINI_API_KEY"):
        providers += [(m, (lambda m=m: _stream_gemini(prompt, m))) for m in GEMINI_MODELS]

    for name, make_stream in providers:
        for attempt in range(2):
            started = False
            try:
                for text in make_stream():
                    started = True
                    yield text
                return
            except Exception as exc:
                msg = str(exc)
                if started:
                    raise
                if any(code in msg for code in ("503", "UNAVAILABLE", "429", "rate")):
                    time.sleep(2 * (attempt + 1))
                    continue
                break  # For any other error (such as 404), try the next provider.
    raise ModelBusyError("The service is currently busy. Wait a minute and try again.")