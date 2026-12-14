"""Native speech server for voxeno on TOM: the part of the OpenAI audio API that VoiceMode uses, without Docker.

Runs Whisper large-v3-turbo (faster-whisper, CUDA 12) for speech-to-text and Kokoro-82M (onnxruntime-gpu,
CUDA 12) for text-to-speech, the same models the Speaches container used.

  GET  /health                    "OK" (the server only listens once both models are loaded)
  GET  /v1/models                 model ids, including the OpenAI names whisper-1, tts-1, tts-1-hd
  GET  /v1/audio/voices           Kokoro voice names
  POST /v1/audio/speech           JSON {input, voice, model, response_format, speed} -> audio
  POST /v1/audio/transcriptions   multipart {file, model, language, prompt, response_format} -> text
  POST /v1/audio/language         multipart {file} -> {language, probability, english}; no transcription
  GET  /idle                      seconds since the last audio request (for the gate's idle stop)
  POST /shutdown                  exit; accepted from 127.0.0.1 only (the gate uses it)

Speech-to-text is always English (--stt-language en), whatever language a request names.
Any model name is accepted, since each task has one model. OpenAI voice names map to the Kokoro voice of the
same name where there is one (alloy -> af_alloy, nova -> af_nova); unknown voices fall back to af_heart.

Started by tom/speaches-gate.py. Listens on 127.0.0.1 and TOM's Tailscale address, port 8000.
Log: server.log next to this file.
"""

import argparse
import glob
import io
import logging
import logging.handlers
import os
import socket
import sys
import threading
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))

# Make the CUDA 12 DLLs from the nvidia-*-cu12 wheels findable for ctranslate2 and onnxruntime.
_SITE = os.path.join(sys.prefix, "Lib", "site-packages")
_BINS = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(_SITE, "nvidia", "**", "*.dll"), recursive=True)})
os.environ["PATH"] = os.pathsep.join(_BINS + [os.environ["PATH"]])
for _b in _BINS:
    os.add_dll_directory(_b)

import av  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse, PlainTextResponse, Response  # noqa: E402
from faster_whisper import WhisperModel, decode_audio  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from kokoro_onnx import Kokoro  # noqa: E402
from pydantic import BaseModel, ConfigDict  # noqa: E402

STT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
TTS_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX"
DEFAULT_VOICE = "af_heart"
LANGS = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "j": "ja", "p": "pt-br", "z": "cmn"}
CONTENT_TYPES = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac",
                 "wav": "audio/wav", "pcm": "audio/pcm"}
ENCODERS = {"mp3": ("mp3", "libmp3lame", 24000), "opus": ("ogg", "libopus", 48000),
            "aac": ("adts", "aac", 24000), "flac": ("flac", "flac", 24000)}

log = logging.getLogger("voxeno-server")
app = FastAPI(title="voxeno speech server")
stt_lock = threading.Lock()
tts_lock = threading.Lock()
state = {"last_audio": time.time(), "audio_requests": 0, "started": time.time(), "server": None, "stt_language": "en"}
whisper = None
kokoro = None
voices = []


# --- helpers ---------------------------------------------------------------------------------

def touch():
    state["last_audio"] = time.time()


def resolve_voice(name):
    name = (name or DEFAULT_VOICE).strip()
    if name in voices:
        return name
    for v in voices:
        if v.split("_", 1)[-1] == name.lower():
            return v
    log.info("unknown voice %r, using %s", name, DEFAULT_VOICE)
    return DEFAULT_VOICE


def encode(samples, sr, fmt):
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    if fmt == "pcm":
        return pcm16.tobytes()
    if fmt == "wav":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm16.tobytes())
        return buf.getvalue()
    container, codec, rate = ENCODERS[fmt]
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=container) as out:
        stream = out.add_stream(codec, rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(pcm16.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def ts(seconds, sep):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


# --- endpoints -------------------------------------------------------------------------------

@app.get("/health")
def health():
    return PlainTextResponse("OK")


@app.get("/")
def root():
    return {"service": "voxeno speech server", "stt": STT_MODEL, "tts": TTS_MODEL}


MODELS = [(STT_MODEL, "automatic-speech-recognition"), ("whisper-1", "automatic-speech-recognition"),
          (TTS_MODEL, "text-to-speech"), ("tts-1", "text-to-speech"), ("tts-1-hd", "text-to-speech")]


def model_card(mid, task):
    return {"id": mid, "object": "model", "created": int(state["started"]), "owned_by": "voxeno", "task": task}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [model_card(m, t) for m, t in MODELS]}


@app.get("/v1/models/{model_id:path}")
def get_model(model_id: str):
    for m, t in MODELS:
        if m == model_id:
            return model_card(m, t)
    raise HTTPException(404, f"model {model_id!r} not found")


@app.get("/v1/audio/voices")
def list_voices():
    return {"voices": voices, "default": DEFAULT_VOICE}


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    input: str
    model: str = TTS_MODEL
    voice: str = DEFAULT_VOICE
    response_format: str = "mp3"
    speed: float = 1.0


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    touch()
    t0 = time.perf_counter()
    fmt = (req.response_format or "mp3").lower()
    if fmt not in CONTENT_TYPES:
        raise HTTPException(422, f"response_format must be one of {sorted(CONTENT_TYPES)}")
    text = req.input.strip()
    if not text:
        raise HTTPException(422, "input is empty")
    voice = resolve_voice(req.voice)
    speed = min(max(float(req.speed or 1.0), 0.5), 2.0)
    with tts_lock:
        samples, sr = kokoro.create(text, voice=voice, speed=speed, lang=LANGS.get(voice[0], "en-us"))
    data = encode(samples, sr, fmt)
    state["audio_requests"] += 1
    touch()
    log.info("speech: %d chars, voice %s, %s, %.2f s audio in %.2f s",
             len(text), voice, fmt, len(samples) / sr, time.perf_counter() - t0)
    return Response(content=data, media_type=CONTENT_TYPES[fmt])


@app.post("/v1/audio/language")
def language(file: UploadFile = File(...)):
    """Which language is spoken? Only Whisper's encoder runs. JERRY asks while the user is still talking, to ignore
    what isn't English (transcriptions are always made as English)."""
    touch()
    t0 = time.perf_counter()
    try:
        audio = decode_audio(io.BytesIO(file.file.read()))
    except (av.error.InvalidDataError, ValueError) as e:
        raise HTTPException(400, f"could not decode the audio file: {e}") from e
    with stt_lock:
        lang, prob, probs = whisper.detect_language(audio=audio)
    english = dict(probs).get("en", 0.0)
    state["audio_requests"] += 1
    touch()
    log.info("language: %.2f s audio: %s %.2f, English %.2f, in %.2f s",
             len(audio) / 16000, lang, prob, english, time.perf_counter() - t0)
    return {"language": lang, "probability": prob, "english": english}


@app.post("/v1/audio/transcriptions")
def transcriptions(file: UploadFile = File(...), model: str = Form(STT_MODEL), language: str | None = Form(None),
                   prompt: str | None = Form(None), response_format: str = Form("json"),
                   temperature: float = Form(0.0)):
    touch()
    t0 = time.perf_counter()
    fmt = (response_format or "json").lower()
    if fmt not in ("json", "text", "verbose_json", "srt", "vtt"):
        raise HTTPException(422, "response_format must be json, text, verbose_json, srt or vtt")
    data = file.file.read()
    # With --stt-language set (default "en") every request is transcribed in that language, whatever the client
    # sends; this also skips Whisper's language detection, about 0.25 s per request. Otherwise the request's
    # language is used, and "auto" (which VoiceMode sends to servers it thinks are local) means detect it.
    if state["stt_language"]:
        language = state["stt_language"]
    elif language and language.strip().lower() in ("auto", ""):
        language = None
    kwargs = {"language": language or None, "initial_prompt": prompt or None}
    if temperature:
        kwargs["temperature"] = temperature
    try:
        with stt_lock:
            segments, info = whisper.transcribe(io.BytesIO(data), **kwargs)
            segments = list(segments)
    except (av.error.InvalidDataError, ValueError) as e:
        raise HTTPException(400, f"could not decode the audio file: {e}") from e
    text = "".join(s.text for s in segments).strip()
    state["audio_requests"] += 1
    touch()
    log.info("transcription: %.2f s audio (%s) in %.2f s: %r",
             info.duration, info.language, time.perf_counter() - t0, text[:80])
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt == "json":
        return {"text": text}
    if fmt == "verbose_json":
        return {"task": "transcribe", "language": info.language, "duration": info.duration, "text": text,
                "segments": [{"id": i, "seek": s.seek, "start": s.start, "end": s.end, "text": s.text,
                              "tokens": s.tokens, "temperature": s.temperature, "avg_logprob": s.avg_logprob,
                              "compression_ratio": s.compression_ratio, "no_speech_prob": s.no_speech_prob}
                             for i, s in enumerate(segments)]}
    sep, head = (",", "") if fmt == "srt" else (".", "WEBVTT\n\n")
    blocks = []
    for i, s in enumerate(segments, 1):
        num = f"{i}\n" if fmt == "srt" else ""
        blocks.append(f"{num}{ts(s.start, sep)} --> {ts(s.end, sep)}\n{s.text.strip()}\n")
    return PlainTextResponse(head + "\n".join(blocks))


@app.get("/idle")
def idle():
    return {"seconds_since_audio": round(time.time() - state["last_audio"], 1),
            "audio_requests": state["audio_requests"], "uptime_seconds": round(time.time() - state["started"])}


@app.post("/shutdown")
def shutdown(request: Request):
    if request.client is None or request.client.host != "127.0.0.1":
        return JSONResponse({"error": "only from 127.0.0.1"}, status_code=403)
    log.info("shutdown requested")
    state["server"].should_exit = True
    return {"stopping": True}


# --- startup ---------------------------------------------------------------------------------

def load_models():
    global whisper, kokoro, voices
    t = time.perf_counter()
    whisper = WhisperModel(STT_MODEL, device="cuda", compute_type="float16")
    log.info("Whisper loaded in %.1f s", time.perf_counter() - t)
    t = time.perf_counter()
    model_path = hf_hub_download(TTS_MODEL, "model.onnx")
    voices_path = hf_hub_download(TTS_MODEL, "voices.bin")
    sess = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        log.warning("Kokoro is not on the GPU: providers %s", sess.get_providers())
    kokoro = Kokoro.from_session(sess, voices_path)
    voices = sorted(kokoro.get_voices())
    log.info("Kokoro loaded in %.1f s on %s, %d voices", time.perf_counter() - t, sess.get_providers()[0], len(voices))


def listen(hosts, port):
    socks = []
    for host in dict.fromkeys(h.strip() for h in hosts.split(",") if h.strip()):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind((host, port))
        except OSError as e:
            log.warning("cannot listen on %s:%d (%s)", host, port, e)
            s.close()
            continue
        socks.append(s)
        log.info("listening on http://%s:%d", host, port)
    return socks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hosts", default="127.0.0.1",
                    help="comma-separated addresses to listen on (the gate adds the Tailscale address)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--stt-language", default="en",
                    help='transcribe everything in this language; "" to use the language each request asks for')
    args = ap.parse_args()
    state["stt_language"] = args.stt_language.strip().lower()

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    handler = logging.handlers.RotatingFileHandler(os.path.join(HERE, "server.log"), maxBytes=1_000_000,
                                                   backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(message)s")
    ort.set_default_logger_severity(3)  # hide onnxruntime's memcpy and ScatterND warnings

    t0 = time.perf_counter()
    log.info("starting (pid %d)", os.getpid())
    load_models()
    socks = listen(args.hosts, args.port)
    if not socks:
        log.error("no address to listen on; exiting")
        sys.exit(1)
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=5))
    state["server"] = server
    log.info("ready in %.1f s", time.perf_counter() - t0)
    server.run(sockets=socks)
    log.info("stopped")


if __name__ == "__main__":
    main()
