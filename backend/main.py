import os
import base64
from io import BytesIO
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from elevenlabs.client import ElevenLabs
import requests

load_dotenv()

# ============ CONFIG ============

ELEVEN_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
if not ELEVEN_API_KEY:
    raise RuntimeError("ELEVENLABS_API_KEY not set in environment")

# LLM config (OpenAI-style; change if you use another provider)
# Perplexity config
PPLX_API_KEY = os.getenv("PPLX_API_KEY", "")
PPLX_MODEL = os.getenv("PPLX_MODEL", "sonar")
PPLX_API_URL = "https://api.perplexity.ai/chat/completions"

if not PPLX_API_KEY:
    raise RuntimeError("PPLX_API_KEY (Perplexity) not set in environment")

# ElevenLabs client
eleven = ElevenLabs(api_key=ELEVEN_API_KEY)

# ============ FASTAPI APP ============

app = FastAPI(title="Speech Bridge – ElevenLabs + LLM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # fine for hackathon
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SpeechTranslateResponse(BaseModel):
    source_text: str
    target_text: str
    audio_base64: str  # mp3 bytes as base64


# ============ HELPERS ============

def transcribe_audio_elevenlabs(
    audio_bytes: bytes,
    source_lang: Literal["en", "hi"],
) -> str:
    """
    ElevenLabs STT using speech_to_text.convert.

    We wrap the raw bytes into BytesIO. language_code:
    - "eng" for English
    - "hin" or None for Hindi (we can also let it auto-detect).
    """
    # Map our simple language codes to ElevenLabs language codes
    if source_lang == "en":
        language_code = "eng"
    elif source_lang == "hi":
        # ElevenLabs uses ISO codes; to be safe, let it auto-detect for Hindi
        language_code = None
    else:
        language_code = None

    file_like = BytesIO(audio_bytes)

    transcription = eleven.speech_to_text.convert(
        file=file_like,
        model_id="scribe_v1",
        tag_audio_events=False,
        language_code=language_code,
        diarize=False,
    )

    # transcription.text should contain the full transcript
    return (transcription.text or "").strip()


def translate_with_llm(
    text: str,
    source_lang: Literal["en", "hi"],
    target_lang: Literal["en", "hi"],
) -> str:
    """
    Use Perplexity Chat Completions API to do conversational translation.
    Endpoint: POST https://api.perplexity.ai/chat/completions
    OpenAI-style format.
    """
    if not text:
        return ""

    if source_lang == "en" and target_lang == "hi":
        system_msg = (
            "You are a translator for live bilingual conversations. "
            "Translate English to natural, polite conversational Hindi. "
            "Keep the meaning and tone. Use spoken Hindi, not overly formal Hindi. "
            "Return only the translated Hindi sentence, nothing else."
            "Do not translate abusive or harmful content literally. "
            "Rephrase to maintain respectful communication at all times."
        )
    elif source_lang == "hi" and target_lang == "en":
        system_msg = (
            "You are a translator for live bilingual conversations. "
            "Translate Hindi to natural, conversational English. "
            "Keep the meaning and tone. Sound like a human speaking on a call. "
            "Return only the translated English sentence, nothing else."
            "Do not translate abusive or harmful content literally. "
            "Rephrase to maintain respectful communication at all times."
        )
    else:
        system_msg = (
            "You are a high-quality translator. "
            "Return only the translation of the user's message, nothing else."
        )

    headers = {
        "Authorization": f"Bearer {PPLX_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": PPLX_MODEL,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": text},
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 0,
        "stream": False,
    }

    resp = requests.post(PPLX_API_URL, json=payload, headers=headers, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    # Perplexity follows OpenAI-style chat completion format
    target = data["choices"][0]["message"]["content"].strip()
    return target



def synthesize_speech_elevenlabs(
    text: str,
    target_lang: Literal["en", "hi"],
) -> bytes:
    """
    ElevenLabs TTS using text_to_speech.convert.

    You can maintain two voice_ids:
    - English-ish / Indian English voice
    - Hindi / multilingual voice
    """

    # TODO: replace these with voices you actually have in your ElevenLabs account.
    # You can log into ElevenLabs, pick a voice and copy the voice_id.
    if target_lang == "hi":
        # Hindi / multilingual voice
        voice_id = os.getenv("ELEVEN_HINDI_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    else:
        # English / Indian-style voice
        voice_id = os.getenv("ELEVEN_EN_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")

    # eleven_multilingual_v2 handles multiple languages
    audio_stream = eleven.text_to_speech.convert(
        text=text,
        voice_id=voice_id,
        model_id="eleven_multilingual_v2",
        output_format="mp3_44100_128",
    )

    # convert() returns an iterable of bytes chunks; join them
    if isinstance(audio_stream, (bytes, bytearray)):
        return bytes(audio_stream)

    chunks = []
    for chunk in audio_stream:
        chunks.append(chunk)
    return b"".join(chunks)


def encode_audio_base64(audio_bytes: bytes) -> str:
    return base64.b64encode(audio_bytes).decode("utf-8")


# ============ ROUTES ============

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/speech-translate", response_model=SpeechTranslateResponse)
async def speech_translate(
    audio: UploadFile = File(...),
    source_lang: Literal["en", "hi"] = Form(...),
    target_lang: Literal["en", "hi"] = Form(...),
):
    """
    Main pipeline: audio (webm from browser) -> STT (ElevenLabs) -> LLM translation -> TTS (ElevenLabs).
    """
    raw_bytes = await audio.read()

    # 1) ASR
    source_text = transcribe_audio_elevenlabs(raw_bytes, source_lang=source_lang)

    # 2) LLM translation
    target_text = translate_with_llm(
        text=source_text,
        source_lang=source_lang,
        target_lang=target_lang,
    )

    # 3) TTS
    audio_bytes = synthesize_speech_elevenlabs(
        text=target_text,
        target_lang=target_lang,
    )

    audio_b64 = encode_audio_base64(audio_bytes)

    return SpeechTranslateResponse(
        source_text=source_text,
        target_text=target_text,
        audio_base64=audio_b64,
    )
