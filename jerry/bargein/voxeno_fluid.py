"""voxeno_fluid: make VoiceMode turns feel like talking to a person (JERRY, VoiceMode 9.1).

Loaded inside the VoiceMode MCP server before it starts (see the `voicemode` start command in ~/.claude.json). It
also loads voxeno_bargein (interrupting Claude by talking over it) and takes over its listening hand-over.

Where a turn's time went before (VoiceMode event log, 2026-11-25), and what this add-on does about it:
- Reply audio: TOM synthesizes a whole request before it sends any of it, so first audio took 0.7-1.3 s.
  -> PCM speech requests are split into sentences and fetched one after another: the first sentence arrives in
     ~0.2 s and plays while the rest is synthesized. A short silence keeps the pause between sentences natural.
     VOXENO_TTS_SPLIT=0 switches this off.
- Before listening: a fixed 0.5 s pause plus the "listening" chime, ~1.7 s in all, and speech in that time was lost.
  -> No pause, no chime (VOXENO_START_CHIME=1 brings the chime back). Listening continues seamlessly on the mic
     stream the barge-in add-on already has open, with its echo canceller covering Claude's echo tail.
- End of your turn: VoiceMode waited for 2 s of silence, then played the "finished" chime (~1.2 s) before it even
  started transcribing (~0.9 s): ~4 s from your last word to text.
  -> After a short pause (VOXENO_SPEC_MS, 300) it transcribes what it has, speculatively, on TOM. If the text reads
     as finished it ends the turn after VOXENO_END_MS (600) of silence and reuses that transcript. If it ends on
     "and", "the", "um", "let me think" and the like, it waits for VoiceMode's full silence threshold
     (VOICEMODE_SILENCE_THRESHOLD_MS, 2000). The "finished" chime plays in the background
     (VOXENO_END_CHIME=async, or off / sync). Typical: ~0.7 s from your last word to text.

Since 2026-11-27 two small neural models (voxeno_turn.py, on JERRY's CPU) take part when onnxruntime and their files
are there: Silero VAD decides what is a voice (VOXENO_VAD=webrtc for the old detector), and Pipecat's Smart Turn
judges from the sound of the turn whether the user has finished (VOXENO_SMART_TURN=0 for the transcript rules alone).

VOXENO_FLUID=0 (environment or ~/.voicemode/voicemode.env) switches all of this off; VOXENO_BARGEIN=0 only the
interruptions. Log lines go to the VoiceMode server's stderr with the prefix "voxeno_fluid".
"""
import asyncio
import io
import json
import logging
import os
import queue
import re
import threading
import time
import wave

import numpy as np

log = logging.getLogger("voicemode.voxeno_fluid")

SR = 24000
FRAME = 720                      # 30 ms at 24 kHz, the frame VoiceMode's VAD uses too


def _env(name, default):
    return os.environ.get(name, default).strip().lower()


def _on(name, default="1"):
    return _env(name, default) not in ("0", "false", "no", "off", "")


def _num(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


# ---------------------------------------------------------------------------------------------------------------------
# Reply audio: sentence by sentence
# ---------------------------------------------------------------------------------------------------------------------
FIRST_MAX = 140                  # a longer first sentence is split at a comma, for a fast start
GROUP_MAX = 300                  # after the first two pieces, sentences are grouped up to this many characters
SENTENCE_GAP = 0.30              # s of silence added after a sentence (Kokoro: ~0.46 s inside one request, ~0.15 s
CLAUSE_GAP = 0.08                #   between separate ones); after a comma split
_BOUNDARY = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)")


def split_for_tts(text):
    """[(piece, gap_after_seconds)]. One piece when there is nothing to gain."""
    text = text.strip()
    sentences, last = [], 0
    for m in _BOUNDARY.finditer(text):
        piece = text[last:m.end()].strip()
        if piece:
            sentences.append(piece)
        last = m.end()
    if text[last:].strip():
        sentences.append(text[last:].strip())
    if not sentences:
        return [(text, 0.0)]
    pieces = []                                      # (text, gap)
    first = sentences.pop(0)
    k = first.find(", ", 40)
    if len(first) > FIRST_MAX and 0 < k < FIRST_MAX:
        pieces += [(first[:k + 1], CLAUSE_GAP), (first[k + 2:], SENTENCE_GAP)]
    else:
        pieces.append((first, SENTENCE_GAP))
    if sentences and len(pieces) == 1:
        pieces.append((sentences.pop(0), SENTENCE_GAP))  # the second piece short too: it must be ready in time
    group = ""
    for s in sentences:
        if group and len(group) + 1 + len(s) > GROUP_MAX:
            pieces.append((group, SENTENCE_GAP)); group = s
        else:
            group = f"{group} {s}" if group else s
    if group:
        pieces.append((group, SENTENCE_GAP))
    pieces[-1] = (pieces[-1][0], 0.0)
    return pieces


# Text that is fine on screen but not aloud: markdown, code, links, long paths (LiveKit and Pipecat strip these by
# default too). VOXENO_CLEAN=0 speaks the text as it is.
_FENCE = re.compile(r"```.*?(?:```|$)", re.S)
_MDLINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+")
_ABS_PATH = re.compile(r"(?<![\w/\\])(?:[A-Za-z]:)?(?:[\\/][\w.\-~]+){2,}[\\/]?")
_REL_PATH = re.compile(r"(?<![\w/\\.])[\w.\-~]+(?:[\\/][\w.\-~]+)+\.\w{1,5}\b")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def _basename(m):
    return re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1]


def clean_for_speech(text):
    t = _FENCE.sub(" The code is on screen. ", text)
    t = _MDLINK.sub(r"\1", t)
    t = _URL.sub("a link", t)
    t = _ABS_PATH.sub(_basename, t)
    t = _REL_PATH.sub(_basename, t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\1", t)
    t = _EMOJI.sub("", t)
    lines = []
    for line in t.splitlines():
        line = re.sub(r"^\s{0,3}(?:#{1,6}|[-*+]|\d+[.)])\s+", "", line).strip()
        if not line or re.fullmatch(r"\|?[\s:|-]+\|?", line):      # blank, or the rule under a table header
            continue
        line = re.sub(r"\s*\|\s*", ", ", line.strip("|")).strip(" ,")
        lines.append(line if line[-1] in ".!?:,;" else line + ".")
    t = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return t or text.strip()


# What the reply being spoken consists of, so that after an interruption Claude can be told what the user heard.
_spoken = {"pieces": [], "sizes": []}        # sizes: samples per piece, its pause included, as far as fetched


def heard_and_rest(played):
    """(text the user heard, text they did not) for a reply cut after `played` samples. A piece counts as heard
    when its speech was over by then; the piece that was cut counts as not heard."""
    pieces, sizes = _spoken["pieces"], _spoken["sizes"]
    n, acc = 0, 0
    for i, _ in enumerate(pieces):
        if played is None or i >= len(sizes) or acc + sizes[i] - int(0.4 * SR) > played:
            break
        acc += sizes[i]; n += 1
    return " ".join(pieces[:n]), " ".join(pieces[n:])


# Keeping the speech server warm while Claude thinks. Measured 2026-11-25 from JERRY (57-character sentence): 0.25 s
# when TOM was busy a moment ago, 0.6-0.8 s after 4-8 s idle (TOM's power saving; the network stays at ~25 ms), and
# another 0.15 s on a new connection (TOM's server drops idle ones after 5 s, and VoiceMode makes a new client, so a
# new connection, for every reply). So after the user's turn a one-word request every 0.8 s keeps one connection
# open and the server warm, and the first piece of the reply is asked for on that connection (prefetch).
KEEP_WARM_S = 25.0
_warm = {"hx": None, "url": None, "headers": None, "payload": None, "gen": 0}
_shared = {}                     # http module -> one transport for speech requests that aren't prefetched
_sync_lock = threading.Lock()    # one request at a time on the warm connection


def _transport(hx):
    t = _shared.get(hx.__name__)
    if t is None:
        t = _shared[hx.__name__] = hx.AsyncHTTPTransport(limits=hx.Limits(max_connections=4,
                                                                           max_keepalive_connections=2))
    return t


def _keep_warm(gen, url, headers, payload):
    t_end = time.monotonic() + KEEP_WARM_S
    body = json.dumps(dict(payload, input="Hm.", response_format="pcm")).encode()
    try:
        while time.monotonic() < t_end and _warm["gen"] == gen:
            with _sync_lock:
                if _warm["gen"] != gen:
                    break
                _sync().post(url, headers=headers, content=body)
            time.sleep(0.8)
    except Exception as exc:
        log.debug(f"voxeno_fluid: keep-warm stopped: {exc!r}")


def start_keep_warm():
    """After the user's turn: Claude is thinking, and its reply will want a warm server and an open connection."""
    if not _on("VOXENO_KEEP_WARM") or not _warm["payload"] or _warm["url"] is None:
        return
    _warm["gen"] += 1
    threading.Thread(target=_keep_warm, args=(_warm["gen"], str(_warm["url"]), _sync_headers(_warm["headers"]),
                     _warm["payload"]), name="voxeno-warm", daemon=True).start()


_sync_client = None
_prefetch = None                 # the first piece of the next reply, asked for before VoiceMode's own request


def _sync():
    global _sync_client
    import httpx
    if _sync_client is None:
        _sync_client = httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0))
    return _sync_client


def _sync_headers(raw):
    keep = {"authorization", "content-type", "accept", "user-agent"}
    return {k.decode(): v.decode() for k, v in raw if k.decode().lower() in keep}


def _key(payload):
    return json.dumps(payload, sort_keys=True)


def start_prefetch(text):
    """VoiceMode is about to speak `text`: ask for its first piece now, while VoiceMode still sets up and opens the
    speakers (~0.25 s). Used only if VoiceMode's request then matches the previous one in all but the text."""
    global _prefetch
    tpl = _warm.get("payload")
    if not _on("VOXENO_PREFETCH") or not tpl or _warm.get("url") is None:
        return
    if str(tpl.get("response_format", "")).lower() != "pcm":
        return
    first = split_for_tts(text)[0][0] if _on("VOXENO_TTS_SPLIT") else text.strip()
    payload = dict(tpl, input=first)
    slot = {"key": _key(payload), "done": threading.Event(), "data": None, "status": None, "ms": 0.0}
    _prefetch = slot
    _warm["gen"] += 1                                # stop keeping warm: the real request is coming
    url, headers = str(_warm["url"]), _sync_headers(_warm["headers"])

    def run():
        t0 = time.perf_counter()
        try:
            with _sync_lock:                         # a keep-warm ping in flight: wait, then reuse its connection
                r = _sync().post(url, headers=headers, content=json.dumps(payload).encode())
            slot["status"], slot["data"] = r.status_code, r.content
        except Exception as exc:
            log.debug(f"voxeno_fluid: prefetch failed: {exc!r}")
        slot["ms"] = (time.perf_counter() - t0) * 1000
        slot["done"].set()
    threading.Thread(target=run, name="voxeno-prefetch", daemon=True).start()


async def _take_prefetch(payload_first):
    global _prefetch
    slot, _prefetch = _prefetch, None
    if slot is None or slot["key"] != _key(payload_first):
        return None
    if not slot["done"].is_set():
        await asyncio.get_running_loop().run_in_executor(None, slot["done"].wait, 15.0)
    return slot["data"] if slot["status"] == 200 and slot["data"] else None


def _install_tts_split():
    split = _on("VOXENO_TTS_SPLIT")
    import importlib
    for name in ("httpx", "httpx2"):                 # VoiceMode's own clients use httpx, the OpenAI SDK httpx2
        try:
            hx = importlib.import_module(name)
        except ImportError:
            continue
        orig = hx.AsyncHTTPTransport.handle_async_request
        if getattr(orig, "_voxeno", False):
            continue
        hx.AsyncHTTPTransport._voxeno_orig = orig

        def make(hx, orig):
            async def handle(self, request):
                try:
                    if request.method == "POST" and request.url.path.endswith("/audio/speech"):
                        payload = json.loads(request.content)
                        _warm.update(hx=hx, url=request.url, payload=dict(payload),
                                     headers=[(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"])
                        _warm["gen"] += 1                # a keep-warm loop ends after its current ping
                        shared = _transport(hx)
                        pcm = str(payload.get("response_format", "")).lower() == "pcm"
                        text = str(payload.get("input", ""))
                        pieces = split_for_tts(text) if (split and pcm) else [(text.strip(), 0.0)]
                        _spoken.update(pieces=[p for p, _ in pieces], sizes=[])
                        first_data = await _take_prefetch(dict(payload, input=pieces[0][0])) if pcm else None
                        if len(pieces) > 1 or first_data is not None:
                            return await _split_response(hx, orig, shared, request, payload, pieces, first_data)
                        return await orig(shared, request)
                except Exception as exc:             # anything odd: send the request as it was
                    log.warning(f"voxeno_fluid: speech request passed through unchanged: {exc!r}")
                return await orig(self, request)
            handle._voxeno = True
            return handle

        hx.AsyncHTTPTransport.handle_async_request = make(hx, orig)


def _fetch_rest(url, headers, payload, pieces, q, cancel, sizes):
    """Pieces 2.. in a thread of their own: VoiceMode writes audio with blocking calls on its event loop, so a task
    on that loop would only run once piece 1 had played out, and the speakers would run dry (an underrun, which
    also shifts the echo against the barge-in add-on's reference by that much)."""
    try:
        for text, gap in pieces:
            if cancel.is_set():
                break
            with _sync_lock:
                r = _sync().post(url, headers=headers, content=json.dumps(dict(payload, input=text)).encode())
            if r.status_code != 200:
                log.warning(f"voxeno_fluid: TTS piece failed ({r.status_code}); the reply is cut short")
                break
            q.put(r.content)
            if gap:
                q.put(bytes(2 * int(gap * SR)))
            sizes.append(len(r.content) // 2 + int(gap * SR))
    except Exception as exc:
        log.warning(f"voxeno_fluid: TTS piece failed: {exc!r}")
    finally:
        q.put(None)


async def _split_response(hx, orig, transport, request, payload, pieces, first_data=None):
    q, cancel = queue.Queue(), threading.Event()
    sizes = _spoken["sizes"]
    if len(pieces) > 1:                              # piece 2 is synthesized while piece 1 plays
        threading.Thread(target=_fetch_rest, args=(str(request.url), _sync_headers(request.headers.raw), payload,
                         pieces[1:], q, cancel, sizes), name="voxeno-tts", daemon=True).start()
    else:
        q.put(None)
    t0 = time.perf_counter()
    first = None
    if first_data is None:
        body = json.dumps(dict(payload, input=pieces[0][0])).encode()
        headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
        req = hx.Request(request.method, request.url, content=body, extensions=request.extensions,
                         headers=headers + [(b"content-length", str(len(body)).encode())])
        first = await orig(transport, req)
        if first.status_code != 200:
            cancel.set()
            return first
        headers = [(k, v) for k, v in first.headers.raw if k.lower() not in (b"content-length", b"transfer-encoding")]
        ext = {k: v for k, v in first.extensions.items() if k in ("http_version", "reason_phrase")}
    else:
        headers, ext = [(b"content-type", b"audio/pcm")], {"http_version": b"HTTP/1.1"}
    t_first = time.perf_counter() - t0
    gap0 = bytes(2 * int(pieces[0][1] * SR)) if len(pieces) > 1 else b""

    class Body(hx.AsyncByteStream):
        async def __aiter__(self):
            n = 0
            if first is not None:
                async for c in first.stream:
                    n += len(c)
                    yield c
                await first.aclose()
            else:
                n = len(first_data)
                yield first_data
            sizes.insert(0, (n + len(gap0)) // 2)
            if gap0:
                yield gap0
            loop = asyncio.get_running_loop()
            while True:
                data = q.get_nowait() if not q.empty() else await loop.run_in_executor(None, q.get)
                if data is None:
                    break
                yield data

        async def aclose(self):
            cancel.set()
            if first is not None:
                try:
                    await first.aclose()
                except Exception:
                    pass

    log.info(f"voxeno_fluid: reply in {len(pieces)} piece(s), first "
             + ("prefetched" if first is None else f"after {t_first * 1000:.0f} ms"))
    return hx.Response(200, headers=headers, stream=Body(), extensions=ext, request=request)


# ---------------------------------------------------------------------------------------------------------------------
# End of the user's turn: speculative transcription + "does it read as finished?"
# ---------------------------------------------------------------------------------------------------------------------
# words a finished utterance almost never ends on (a question mark overrides this)
_OPEN_WORDS = set("""a an the and or but nor because cause cuz if than whether which whose whom while whereas
    to of for with from by into onto upon about like as at via my your our their its very um uh uhm er erm ah hmm mm
    i we they he she i'm i'd i'll we're you're they're it's that's there's
    should would could can will must might may shall need want have has had is are was were am be been being
    do does did get got going gonna wanna gotta think guess mean""".split())
# (Whisper puts a period after "I think we should" + a pause too, so the last word has to carry the decision.
#  A finished answer taken for an unfinished one only waits the full silence threshold, as before; the other way
#  round cuts the user off, so the list errs on the side of waiting.)
_HOLD_PHRASES = ("let me think", "let me see", "hold on", "wait a second", "wait a sec", "one second",
                 "give me a second", "give me a sec", "how do i put it", "what's it called", "what was it")
_HALLUCINATIONS = {"thank you.", "thanks for watching!", "thank you for watching.", "thanks for watching.", "you",
                   "bye.", ".", "thank you very much.", "subtitles by the amara.org community"}


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def is_own_echo(text, spoken):
    """A short transcript that is exactly the last words of what Claude said (in order, ending within its last two
    words): its echo. Only asked about speech that started right as listening began (see Endpointer)."""
    heard, said = _words(text), _words(spoken or "")
    if not heard or not said or len(heard) > 6:
        return False
    n = len(heard)
    return any(said[i:i + n] == heard for i in range(max(0, len(said) - n - 1), len(said) - n + 1))


def repeats_message(text, message):
    """What cut Claude's reply is the reply itself, picked up by the mic: at least three words in a row of it, and
    nearly nothing else (2026-12-04: "To get it onto Tom, I..." while Claude said "To get it onto Tom, I'd push")."""
    import difflib
    heard, said = _words(text), _words(message or "")
    if len(heard) < 3:
        return False
    blocks = [b.size for b in difflib.SequenceMatcher(None, heard, said, autojunk=False).get_matching_blocks()]
    return max(blocks) >= 3 and sum(b for b in blocks if b >= 2) >= 0.8 * len(heard)


# A lone opener ("Hey.", "So.", "Okay.") is usually followed by more: the user's live "Hey, ... what's the time?"
# had a ~1 s pause after "Hey" (2026-11-25 23:03) and was cut in two at 600 ms. Such turns, and short ones that
# start with a barge-in ("Wait, stop." ... "I have a question"), wait OPENER_MS instead.
_OPENERS = set("""hey hi hello so well look listen actually wait hmm hm um uh oh okay ok alright right now stop
    and but also then""".split())
OPENER_MS = 1500.0
NOISE_PRIOR = 15.0               # band-limited room noise on JERRY's mic: 10-14 in every recorded session


def end_after_ms(text, end_ms, barged_in=False):
    """Silence (ms) after which this transcript ends the turn, or None if it doesn't read as finished."""
    if not looks_finished(text):
        return None
    words = _words(text)
    if (len(words) == 1 and words[0] in _OPENERS) or (barged_in and len(words) <= 2):
        return max(end_ms, OPENER_MS)
    return end_ms


def open_ended(text):
    """The words themselves say more is coming: "...", a last word like "and" or "should", "let me think"."""
    t = text.strip()
    if not t:
        return True
    if t.endswith("?"):
        return False
    if t.endswith(("...", "…", ",", "-", "—", ":", ";")):
        return True
    words = re.findall(r"[a-z']+", t.lower())
    if not words or words[-1] in _OPEN_WORDS:
        return True
    low = t.lower().rstrip(".!? ")
    return any(low.endswith(p) for p in _HOLD_PHRASES)


def looks_finished(text):
    t = text.strip()
    if open_ended(t):
        return False
    if t.endswith("?"):
        return True
    words = re.findall(r"[a-z']+", t.lower())
    return t[-1] in ".!" or len(words) <= 2          # Whisper punctuates what sounds finished


# Smart Turn (voxeno_turn.SmartTurn) hears whether a turn sounds finished; the transcript rules read whether it is.
# On the recordings of 2026-11-25/26 (turn_compare.py) each caught what the other missed. The model called
# "I think we should move the speech server to the desktop" finished where Whisper left out the period (rules: wait
# 2 s), and "Hey, uh..." unfinished. But it also called "Hey." finished (the user went on 1.4 s later), gave a
# synthetic "I think we should." 0.45-0.52, and a finished "Ready? Yes." 0.07. So they decide together.
SMART_MIN = 0.5                  # Smart Turn's probability from which a turn sounds finished
DISAGREE_MS = 1200.0             # the words read as finished, the sound doesn't: wait this long


def turn_end_ms(text, p, end_ms, barged_in=False, mode="1"):
    """Silence (ms) after which the turn ends, or None to wait for the full silence threshold. p is Smart Turn's
    probability that the turn sounds finished, or None when the model isn't in use (then the rules decide)."""
    rules = end_after_ms(text, end_ms, barged_in)
    if p is None or mode == "0":
        return rules
    if mode == "only":
        return end_ms if p >= SMART_MIN else None
    if open_ended(text):
        return None
    words = _words(text)
    if p >= SMART_MIN or (rules is not None and len(words) <= 2):
        need = end_ms                                # (one or two words give the model little to hear: a synthetic
    elif rules is not None:                          #  "Yes." scored 0.19 and 0.80, so there the words decide)
        need = max(end_ms, DISAGREE_MS)
    else:
        return None
    if (len(words) == 1 and words[0] in _OPENERS) or (barged_in and len(words) <= 2):
        need = max(need, OPENER_MS)
    return need


_models_cache = None


def models():
    """{'vad': 'silero'|'webrtc', 'smart': SmartTurn|None, 'mode': '1'|'0'|'only', 'vt': voxeno_turn|None}, decided
    once: the neural models are used when they are switched on (the default) and voxeno_turn can load them."""
    global _models_cache, DISAGREE_MS
    if _models_cache is None:
        m = {"vad": "webrtc", "smart": None, "mode": _env("VOXENO_SMART_TURN", "1"), "vt": None, "spk": None}
        if m["mode"] in ("false", "no", "off", ""):
            m["mode"] = "0"
        want_silero = _env("VOXENO_VAD", "silero") == "silero"
        DISAGREE_MS = _num("VOXENO_DISAGREE_MS", str(DISAGREE_MS))
        if want_silero or m["mode"] != "0":
            try:
                import voxeno_turn as vt
                m["vt"] = vt
                if want_silero and vt.available("silero"):
                    m["vad"] = "silero"
                if m["mode"] != "0" and vt.available("smart_turn"):
                    m["smart"] = vt.SmartTurn()
            except Exception as exc:
                log.warning(f"voxeno_fluid: voxeno_turn not loaded: {exc!r}")
        if m["smart"] is None:
            m["mode"] = "0"
        if _on("VOXENO_SPEAKER"):                    # only the user's voice counts, once voxeno_enroll.py has learned it
            try:
                import voxeno_speaker as vs
                if vs.available():
                    m["spk"] = vs.Speaker()
            except Exception as exc:
                log.warning(f"voxeno_fluid: voxeno_speaker not loaded: {exc!r}")
        _models_cache = m
    return _models_cache


# An interruption that turns out to be nothing (a cough, "mm-hm", "yeah"): the reply goes on from the sentence that
# was cut (LiveKit resumes after 2 s without words; Pipecat wants 3 words while the bot speaks).
_BACKCHANNEL = set("""mm hmm hm mhm mmhmm mmm uh huh yeah yep yup right okay ok sure i see got it ah oh aha wow
    nice cool good thank thanks you""".split())


def is_backchannel(text):
    """Nothing was said, or only a listener's noise of up to three words."""
    words = _words(text or "")
    return len(words) <= 3 and all(w in _BACKCHANNEL for w in words)


def voice_response(res):
    """The user's words in a converse result, or None ("No speech detected", an error)."""
    m = re.match(r"Voice response: (.*?)(?: \| (?:Timing|STT)\b.*)?$", res or "", re.S)
    return m.group(1).strip() if m else None


ALONE_FILE = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "voxeno", "alone")


def alone():
    """The user said nobody else is around: no voice check and no language check. Claude asks when voice mode starts
    and creates or deletes the file; it counts from the next check on, without a restart."""
    return os.path.exists(ALONE_FILE)


class _Stt:
    """Speculative transcription on the STT server VoiceMode uses (TOM), through one kept-alive connection."""

    def __init__(self):
        import httpx
        from voice_mode import config
        self.url = (config.STT_BASE_URLS[0] if config.STT_BASE_URLS else "").rstrip("/")
        self.language = (getattr(config, "WHISPER_LANGUAGE", "") or "").strip()
        if self.language in ("auto",):
            self.language = ""
        self.client = httpx.Client(timeout=httpx.Timeout(15.0, connect=3.0))
        self.can_tell_language = _on("VOXENO_ENGLISH")       # until TOM's server turns out to be too old for it

    @staticmethod
    def _wav16k(audio):
        from scipy.signal import resample_poly
        x = np.clip(resample_poly(audio.astype(np.float32), 2, 3), -32768, 32767).astype(np.int16)   # 16 kHz
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())
        return b.getvalue()

    def english(self, audio):
        """How likely this speech is English (0-1), or None when TOM's server can't tell."""
        r = self.client.post(self.url + "/audio/language", files={"file": ("speech.wav", self._wav16k(audio), "audio/wav")})
        if r.status_code in (404, 405):
            self.can_tell_language = False
            log.info("voxeno_fluid: TOM's server has no /audio/language yet; every language is taken for English")
            return None
        r.raise_for_status()
        return float(r.json()["english"])

    def transcribe(self, audio):
        wav = self._wav16k(audio)
        data = {"model": "whisper-1", "response_format": "text"}
        if self.language:
            data["language"] = self.language
        r = self.client.post(self.url + "/audio/transcriptions", files={"file": ("speech.wav", wav, "audio/wav")}, data=data)
        r.raise_for_status()
        return r.text.strip(), len(wav)


class _Job(threading.Thread):
    def __init__(self, stt, audio, n_frames, final=True, smart=None, spk=None, ask_english=False):
        super().__init__(name="voxeno-stt", daemon=True)
        self.stt, self.audio, self.n_frames, self.final = stt, audio, n_frames, final
        self.smart = smart                           # Smart Turn, asked alongside the transcription
        self.spk = spk                               # the user's voice profile, compared alongside it too
        self.en = None                               # how likely it is English (asked while the user talks, or
        self.ask_english = ask_english               # with the transcription of a turn too short for that)
        self.voice = None                            # similarity to the user's voice (None: can't tell)
        self.short = None                            # the same for speech too short for that: a rough guess (-1: none)
        self.stale = False
        self.text = None; self.size = 0; self.ms = 0.0
        self.p = None                                # Smart Turn: probability that the turn sounds finished
        self.done = threading.Event()
        self.start()

    def _ask_smart(self):
        try:
            self.p = self.smart.probability(models()["vt"].to16k(self.audio))
        except Exception as exc:
            log.warning(f"voxeno_fluid: Smart Turn failed: {exc!r}")

    def _ask_speaker(self):
        try:
            x = models()["vt"].to16k(self.audio)
            self.voice = self.spk.score(x)[0]
            if self.voice is None:
                s = self.spk.score(x, SHORT_S)[0]
                self.short = -1.0 if s is None else s
        except Exception as exc:
            log.warning(f"voxeno_fluid: voice check failed: {exc!r}")

    def _ask_english(self):
        try:
            self.en = self.stt.english(self.audio[-4 * SR:])
        except Exception as exc:
            log.warning(f"voxeno_fluid: language check failed: {exc!r}")

    def other_voice(self):
        """Someone else is talking (a video, another person). In doubt it is the user."""
        return self.voice is not None and self.voice < SPEAKER_MIN

    def doubtful(self):
        """Too short to be sure whose voice it is, and nothing says it is the user's. Enough to ignore an
        interruption (the reply goes on), not an answer. "Stop" and "wait" always count."""
        return (self.short is not None and self.short < SHORT_MIN and self.text is not None
                and not STOP_WORDS & set(_words(self.text)))

    def run(self):
        t0 = time.perf_counter()
        side = []                                    # on JERRY's CPU, while the request to TOM is under way
        for model, ask in ((self.smart, self._ask_smart), (self.spk, self._ask_speaker),
                           (self.ask_english or None, self._ask_english)):
            if model is not None:                    # Smart Turn ~60 ms, the voice check ~100-250 ms
                side.append(threading.Thread(target=ask, name="voxeno-side", daemon=True))
                side[-1].start()
        try:
            if not self.final and self.stt.can_tell_language and not alone() and len(self.audio) >= LANG_MIN_S * SR:
                self.en = self.stt.english(self.audio[-4 * SR:])
            else:
                self.text, self.size = self.stt.transcribe(self.audio)
        except Exception as exc:
            log.warning(f"voxeno_fluid: speculative transcription failed: {exc!r}")
        for th in side:
            th.join(2.0)
        self.ms = (time.perf_counter() - t0) * 1000
        self.done.set()


ENGLISH_MIN = 0.5                # a turn whose English probability never reached this is in another language (live on
                                 # 2026-12-04: the user's English 0.97 or more, other speech in the room mostly < 0.3)
LANG_MIN_S = 1.2                 # with less speech than this (0.3 s before its start included) Whisper can't tell
LANG_FINAL_S = 1.35              # a turn this long (0.75 s of speech, and 0.6 s of pause around it) is checked at its
                                 # end if no check ran before; with less, English "Stop." scored 0.01
SPEAKER_MIN = 0.3                # similarity to the user's voice below which a turn is someone else's
SHORT_S, SHORT_MIN = 0.5, 0.2    # an interruption with under 1 s of speech needs this much speech and similarity
STOP_WORDS = {"stop", "wait"}     # ... unless it has one of these words

ROLL_S = 1.0                     # while the user talks, transcribe what there is this often (results unused): the
                                 # speech server answers in ~0.5 s when busy but ~0.85 s after 2 s idle, so this
                                 # keeps it warm for the transcription that counts
MIN_FINISHED = 0.5               # s of recording before a finished sentence may end the turn (VoiceMode's
                                 # listen_duration_min, 2 s by default, only applies to the silence threshold)


SILERO_START, SILERO_HOLD = 0.5, 0.35     # a voice starts at this probability; it lasts while above the second
SILERO_LAG_MS = 90               # its probability falls below SILERO_HOLD about this long after a voice stops
                                 # (recordings: ~100 ms; simulated turns ended ~0.1 s later than with webrtcvad)


class Endpointer:
    """Listens on a frame source until the user's turn is over. Returns (audio, speech_detected, transcript|None)."""

    def __init__(self, stt, vad_level, spec_ms, end_ms, long_ms, min_duration=0.0, spoken=""):
        from scipy.signal import butter, sosfilt_zi
        self.stt, self.vad_level = stt, vad_level
        self.sos = butter(4, [250, 3800], btype="band", fs=SR, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0
        self.levels = []                             # band-limited frame levels, last ~5 s (noise floor)
        self.spoken = spoken                         # what Claude said just before: its echo is not an answer
        self.spec_ms, self.end_ms, self.long_ms, self.min_duration = spec_ms, end_ms, long_ms, min_duration
        self.trace = []                              # (t, event, detail) for tests and logs
        self.t0 = None
        self.speaking_now = False                    # the user is talking (read by the tail listener's control)
        self.last_voice = None                       # time (s into the run) of the last frame that sounded like speech
        self.finished = False                        # the turn ended on a finished sentence, not on silence
        m = models()
        self.smart, self.mode, self.spk = m["smart"], m["mode"], m["spk"]
        self.silero = self.rs = None
        self.lag_ms = 0                              # silence already over when the detector first reports it
        if m["vad"] == "silero":
            try:
                self.silero, self.rs = m["vt"].SileroVad(), m["vt"].Resampler()
                self.lag_ms = SILERO_LAG_MS
            except Exception as exc:
                log.warning(f"voxeno_fluid: Silero VAD not started, using webrtcvad: {exc!r}")

    def _doubtful(self, el, job, frames):
        """A short interruption that may not be the user's: report no speech, and Claude's reply goes on."""
        self.trace.append((el, "ignored", f"short, voice {job.short:.2f}: {job.text!r}"))
        log.info(f"voxeno_fluid: ignored, short interruption (voice {job.short:.2f})")
        return np.concatenate(frames), False, None

    def _classify(self, f):
        """(strong, speechy) for one frame. A webrtcvad instance kept for a whole turn adapts to the room and then
        missed quieter speech entirely (JERRY, 2026-11-26: a voice at ~250 band RMS over a noise floor of ~11 was
        never speech; VoiceMode's own recorder works the same way). So: a fresh VAD per frame, plus the level against
        the noise floor. Speech starts on 'strong' frames (VAD and twice the floor); a turn stays open on 'speechy'
        ones (VAD or three times the floor), so a soft syllable doesn't count as a pause."""
        if self.silero is not None:
            # Silero VAD instead (2026-11-27). On the recorded sessions it found the user's real voice where the
            # rule above did, and ignored what that rule took for speech: Claude's echo tail, the "finished" chime,
            # a click. A voice no louder than the echo (the acoustic tests' simulated user) scores only 0.3-0.5,
            # though, so its first word can be missed. Thresholds are Silero's usual ones.
            self.silero.feed(self.rs(f))
            return self.silero.prob >= SILERO_START, self.silero.prob >= SILERO_HOLD
        import webrtcvad
        from scipy.signal import resample_poly, sosfilt
        x = f.astype(np.float32)
        xb, self.zi = sosfilt(self.sos, x, zi=self.zi)
        r = float(np.sqrt(np.mean(xb ** 2)))
        self.levels = (self.levels + [r])[-166:]
        floor = float(np.percentile(self.levels, 10))
        if len(self.levels) < 33:                    # first second: the user may already be talking, so these
            floor = min(floor, NOISE_PRIOR)          # levels can be speech; cap at a typical room floor
        floor = max(floor, 8.0)
        f16 = np.clip(resample_poly(x, 2, 3), -32768, 32767).astype(np.int16)
        v = webrtcvad.Vad(self.vad_level).is_speech(f16.tobytes(), 16000)
        return v and r > 2.0 * floor, v or r > 3.0 * floor

    def run(self, src, max_duration, stop_event=None, control=None, start_timeout=None, ignore_s=0.0,
            on_speech=None):
        t0 = self.t0 = time.perf_counter()
        frames = []
        speaking = bool(getattr(src, "speaking", False))     # a barge-in hands over mid-speech
        start = 0
        run = 0; prev = False; t_speech = None
        silence = 0.0; job = None; result = None; last_roll = None
        english = None                               # highest English probability heard during this turn
        preroll = int(0.3 * 1000 / 30)
        while True:
            el = time.perf_counter() - t0
            if el >= max_duration or (stop_event is not None and stop_event.is_set()):
                self.trace.append((el, "stop", "max/cancel")); break
            if control is not None and control():
                self.trace.append((el, "stop", "control")); break
            f = src.read(0.1)
            if f is None:
                if getattr(src, "dead", False):
                    self.trace.append((el, "stop", "source ended")); break
                continue
            frames.append(f)
            n = len(frames)
            strong, v = self._classify(f)
            if n * 0.03 <= ignore_s or time.perf_counter() < _ack["until"]:
                strong = v = False                            # the chime or the spoken "Okay.", not the user
            if v and speaking:
                self.last_voice = el
            self.speaking_now = speaking
            if not speaking:
                if start_timeout is not None and el >= start_timeout:
                    self.trace.append((el, "stop", "no speech")); break
                run = run + 1 if strong else 0
                if run >= 3:                                  # 90 ms of speech: a voice, not a click
                    speaking = True; start = max(0, n - 3 - preroll); silence = 0.0; t_speech = (n - 3) * 0.03
                    english = None; last_roll = None
                    self.trace.append((el, "speech", ""))
                    if on_speech is not None:
                        on_speech()
                continue
            if v and prev:                                    # speech (2 frames in a row: a lone click doesn't count)
                if silence >= 90 + self.lag_ms:
                    self.trace.append((el, "resume", f"after {silence:.0f} ms"))
                silence = 0.0
                if job is not None and n > job.n_frames + 1:  # said more than the transcription covers
                    job.stale = True
            elif not v:
                silence += 30 + (self.lag_ms if silence == 0 else 0)
            prev = v
            if job is not None and job.en is not None and job.done.is_set():
                english = max(english or 0.0, job.en)
            if job is not None and (job.stale or not job.final) and job.done.is_set():
                job = None
            # one transcription in flight at a time: TOM runs them one after another anyway
            if job is None and silence >= self.spec_ms:
                by_self = alone()
                short = (english is None and (n - start) * 0.03 >= LANG_FINAL_S and self.stt.can_tell_language
                         and not by_self)
                job = _Job(self.stt, np.concatenate(frames[start:]), n, smart=self.smart,
                           spk=None if by_self else self.spk, ask_english=short)
                self.trace.append((el, "spec", f"{(n - start) * 0.03:.1f}s"))
            elif job is None and silence == 0 and (last_roll is None or el - last_roll >= ROLL_S):
                job = _Job(self.stt, np.concatenate(frames[start:]), n, final=False); last_roll = el
            if (job is not None and job.final and not job.stale and silence >= self.long_ms and el >= self.min_duration):
                job.done.wait(2.0)                   # the turn is about to end on silence: whose voice was it?
            foreign = english is not None and english < ENGLISH_MIN and not alone()
            echo = (job is not None and job.final and job.done.is_set() and getattr(src, "speaking", False)
                    and repeats_message(job.text or "", " ".join(_spoken["pieces"])))
            if (job is not None and job.final and not job.stale and job.done.is_set()
                    and (job.other_voice() or foreign or echo)):
                why = (f"other voice ({job.voice:.2f})" if job.other_voice() else
                       f"not English ({english:.2f})" if foreign else "Claude's own words")
                self.trace.append((el, "ignored", f"{why}: {job.text!r}"))
                log.info(f"voxeno_fluid: ignored, {why}")
                if getattr(src, "speaking", False):  # it cut Claude's reply: report no speech, and the reply goes on
                    return np.concatenate(frames[start:]), False, None
                speaking = False; run = 0; silence = 0.0; job = None
                continue
            if job is not None and job.final and not job.stale and job.done.is_set() and job.text is not None:
                text = job.text
                if not getattr(job, "seen", False):
                    job.seen = True
                    self.trace.append((el, "text", f"{text!r} in {job.ms:.0f} ms"
                                       + (f", sounds finished {job.p:.2f}" if job.p is not None else "")
                                       + (f", voice {job.voice:.2f}" if job.voice is not None else "")))
                if (not text or text.strip(" .!?").lower() in ("you", "")
                        or (text.lower() in _HALLUCINATIONS and (job.n_frames - start) < 40)
                        or (t_speech is not None and t_speech < 0.4 and is_own_echo(text, self.spoken))):
                    # nothing real was said (noise, a cough, the echo of Claude's last words): keep waiting
                    self.trace.append((el, "noise", text)); speaking = False; run = 0; job = None
                    continue
                need = turn_end_ms(text, job.p, self.end_ms, bool(getattr(src, "speaking", False)), self.mode)
                if need is not None and silence >= need and el >= MIN_FINISHED:
                    if getattr(src, "speaking", False) and job.doubtful():
                        return self._doubtful(el, job, frames[start:])
                    self.trace.append((el, "end", f"finished: {text!r}")); result = job; self.finished = True; break
            if silence >= self.long_ms and el >= self.min_duration:
                if job is not None and job.final and not job.stale:
                    job.done.wait(2.0)
                    if getattr(src, "speaking", False) and job.doubtful():
                        return self._doubtful(el, job, frames[start:])
                    if job.text is not None:
                        result = job
                self.trace.append((el, "end", f"silence: {(result.text if result else None)!r}")); break
        audio = np.concatenate(frames[start:]) if frames else np.zeros(0, np.int16)
        if not speaking:
            return audio, False, None
        text = result.text if (result is not None and not result.stale) else None
        return audio, True, (text, result.size, result.ms) if text is not None else None


# ---------------------------------------------------------------------------------------------------------------------
# A spoken "Okay." when the user's turn ends
# ---------------------------------------------------------------------------------------------------------------------
# The speech side of a turn takes about a second, Claude's thinking several. A short word in Claude's voice right
# when the turn ends, in place of the "finished" chime, tells the user they were heard (VOXENO_ACK=0: the chime).
ACKS = {"statement": ["Okay.", "Got it.", "Alright."], "question": ["Let me see.", "One moment."]}
ACK_GAIN = 0.8
_ack = {"clips": {}, "loading": False, "last": None, "pending": None,
        "play_end": 0.0,         # when the clip that is playing ends: speech waits until then
        "until": 0.0}            # ... and when its echo is gone: until then no listener takes the mic for a voice


def _trim(pcm):
    """A TTS clip without its leading and trailing silence, with 20 ms fades."""
    x = pcm.astype(np.float32)
    loud = np.where(np.abs(x) > 0.02 * max(1.0, float(np.abs(x).max())))[0]
    if len(loud) == 0:
        return None
    x = x[max(0, loud[0] - int(0.02 * SR)):loud[-1] + int(0.06 * SR)] * ACK_GAIN
    n = min(int(0.02 * SR), len(x) // 2)
    x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
    return x.astype(np.int16)


def load_acks():
    """Fetch the clips once, in Claude's voice, from the speech server: called while Claude thinks after the first
    turn, when the server is awake and no reply is being synthesized."""
    tpl = _warm.get("payload")
    if not _on("VOXENO_ACK") or _ack["loading"] or _ack["clips"] or not tpl or _warm.get("url") is None:
        return
    _ack["loading"] = True
    url, headers = str(_warm["url"]), _sync_headers(_warm["headers"])

    def run():
        import httpx
        clips = {}
        try:
            with httpx.Client(timeout=httpx.Timeout(20.0, connect=3.0)) as c:
                for phrase in [p for ps in ACKS.values() for p in ps]:
                    r = c.post(url, headers=headers,
                               content=json.dumps(dict(tpl, input=phrase, response_format="pcm")).encode())
                    clip = _trim(np.frombuffer(r.content, np.int16)) if r.status_code == 200 else None
                    if clip is not None and len(clip) < 2 * SR:
                        clips[phrase] = clip
            _ack["clips"] = clips
            log.info(f"voxeno_fluid: {len(clips)} acknowledgement clips ready")
        except Exception as exc:
            log.debug(f"voxeno_fluid: acknowledgement clips not loaded: {exc!r}")
        _ack["loading"] = False
    threading.Thread(target=run, name="voxeno-acks", daemon=True).start()


def pick_ack(text):
    """The clip to say after this transcript (not the one said last time), or None when there is none yet."""
    names = [p for p in ACKS["question" if text.strip().endswith("?") else "statement"] if p in _ack["clips"]]
    if not names or not _on("VOXENO_ACK"):
        return None
    import random
    name = random.choice([p for p in names if p != _ack["last"]] or names)
    _ack["last"] = name
    return _ack["clips"][name]


def play_clip(clip):
    """On a callback stream, like VoiceMode's chimes: the barge-in add-on only taps written streams."""
    import sounddevice as sd
    pos = [0]
    done = threading.Event()
    _ack["play_end"] = time.perf_counter() + len(clip) / SR + 0.1
    _ack["until"] = _ack["play_end"] + 0.45

    def cb(out, frames, t, status):
        chunk = clip[pos[0]:pos[0] + frames]
        out[:len(chunk), 0] = chunk if out.dtype == np.int16 else chunk / 32768.0
        out[len(chunk):, 0] = 0
        pos[0] += frames
        if pos[0] >= len(clip):
            raise sd.CallbackStop

    def run():
        try:
            with sd.OutputStream(samplerate=SR, channels=1, dtype="int16", callback=cb,
                                 finished_callback=done.set):
                done.wait(len(clip) / SR + 1.0)
        except Exception as exc:
            log.debug(f"voxeno_fluid: acknowledgement not played: {exc!r}")
    threading.Thread(target=run, name="voxeno-ack", daemon=True).start()


# Spoken by JERRY's Claude Code hooks through the same speakers ("All done" at the end of every task): not the user.
IGNORED_PHRASES = {" ".join(_words(p)) for p in
                   os.environ.get("VOXENO_IGNORE_PHRASES", "All done;Permission needed").split(";") if p.strip()}
LATE_S = 900.0                   # after the user's turn or a spoken update, keep listening this long: what the
                                 # user says while Claude works goes to Claude with its next converse call
                                 # (6 s until 2026-11-27, and only after a turn that ended on a finished sentence)


class TailListener(threading.Thread):
    """Ending a turn at a pause after a finished sentence is fast but can be wrong ("Sounds good. ... Can you also
    check the logs?"). So the mic stays open for LATE_S: if the user goes on talking, Claude's next message is not
    spoken; converse returns the added words instead (see install(), converse_core)."""

    def __init__(self, src, make_endpointer, ignore_s=0.4):
        super().__init__(name="voxeno-tail", daemon=True)
        self.src, self.make, self.ep = src, make_endpointer, make_endpointer()
        self.ignore_s = ignore_s                     # the chime or the spoken "Okay." plays then: not the user
        self.speech = threading.Event()              # the user started talking again
        self.waiting = threading.Event()             # Claude's next converse call is waiting for the result
        self.stop_ev = threading.Event()
        self.done = threading.Event()
        self.text = None; self.t_done = None
        self.start()

    def run(self):
        try:
            # one turn after another until Claude's next converse call or LATE_S; each is acknowledged like a turn
            # (the first 0.4 s, or while the "Okay." plays, are only recorded)
            try:
                self.src.speaking = False            # a source handed over by a barge-in: that turn is over
            except Exception:
                pass
            texts, ignore, t_end = [], self.ignore_s, time.perf_counter() + LATE_S
            while not self.stop_ev.is_set():
                left = t_end - time.perf_counter()
                if left <= 0:
                    break
                ep = self.ep
                audio, detected, spec = ep.run(
                    self.src, left + 60.0, self.stop_ev,
                    control=lambda ep=ep: self.waiting.is_set() and not ep.speaking_now,
                    start_timeout=left, ignore_s=ignore, on_speech=self.speech.set)
                if not detected:
                    break
                text = spec[0] if spec else None
                if text is None and len(audio) > SR // 2:
                    text, _ = ep.stt.transcribe(audio)
                words = _words(text or "")
                ignore = 0.0
                if (len(words) >= 2 and (text or "").strip().lower() not in _HALLUCINATIONS
                        and " ".join(words) not in IGNORED_PHRASES):
                    texts.append(text.strip())
                    clip = pick_ack(text)
                    if clip is not None:
                        play_clip(clip); ignore = len(clip) / SR + 0.3
                if self.waiting.is_set():
                    break
                self.ep = self.make()
            if texts:
                self.text = " ".join(texts)
        except Exception as exc:
            log.warning(f"voxeno_fluid: listening on after the turn failed: {exc!r}")
        finally:
            self.src.close()
            self.t_done = time.perf_counter()
            self.done.set()


_tail = None


def _take_tail():
    global _tail
    t, _tail = _tail, None
    return t


def _stop_tail():
    """Whatever is spoken next would reach an open listener as if the user had said it (VoiceMode's own "say that
    again", a resumed reply): close it. converse_core has taken it before, when its words still matter."""
    t = _take_tail()
    if t is not None:
        t.stop_ev.set()


class MicSource:
    """Its own mic stream, when the barge-in add-on has none to hand over."""

    def __init__(self):
        import sounddevice as sd
        self.q = queue.Queue()
        self.speaking = False
        self.dead = False
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=FRAME, callback=self._cb)
        self.stream.start()

    def _cb(self, indata, frames, t, status):
        self.q.put(indata[:, 0].copy())

    def read(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        try:
            self.stream.stop(); self.stream.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------------------------------------------------
_cache = None                    # (audio array, (text, size, ms)): the transcript of the audio record() returned
last = None                      # the last turn's Endpointer (trace), for tests
bargein = None


def install():
    global bargein
    from voice_mode import config  # noqa: F401      # loads ~/.voicemode/voicemode.env into the environment
    if not _on("VOXENO_FLUID"):
        log.info("voxeno_fluid: disabled (VOXENO_FLUID=0)")
        try:
            import voxeno_bargein as bargein         # barge-in on its own, with its own listening
        except Exception as exc:
            log.warning(f"voxeno_fluid: barge-in not loaded: {exc!r}")
        return False
    os.environ.setdefault("VOXENO_BARGEIN_LISTEN", "0")   # listening after a barge-in is done here
    try:
        import voxeno_bargein as bargein
    except Exception as exc:
        bargein = None
        log.warning(f"voxeno_fluid: barge-in not loaded: {exc!r}")
    from voice_mode.tools import converse as cv

    _install_tts_split()                             # sentence split (VOXENO_TTS_SPLIT) and keep-warm
    import voice_mode.simple_failover as sf
    orig_tts = sf.simple_tts_failover

    async def simple_tts_failover(text, voice, model=None, **kw):
        try:
            _stop_tail()
            if _on("VOXENO_CLEAN"):
                text = clean_for_speech(text)
            start_prefetch(text)
            wait = _ack["play_end"] - time.perf_counter()
            if 0 < wait < 2.0:                       # the spoken "Okay." is still playing: don't talk over it
                await asyncio.sleep(wait)
        except Exception as exc:
            log.debug(f"voxeno_fluid: no prefetch: {exc!r}")
        return await orig_tts(text, voice, model, **kw)

    sf.simple_tts_failover = simple_tts_failover

    pre_listen = _num("VOXENO_PRE_LISTEN", "0")
    orig_listen = cv.listen_and_transcribe

    async def listen(*a, **k):
        if "pre_listen_pause" in k:
            k["pre_listen_pause"] = min(k["pre_listen_pause"], pre_listen)
        try:
            return await orig_listen(*a, **k)
        finally:
            try:
                start_keep_warm()
                load_acks()
            except Exception as exc:
                log.debug(f"voxeno_fluid: keep-warm not started: {exc!r}")

    cv.listen_and_transcribe = listen

    start_chime = _on("VOXENO_START_CHIME", "0")
    end_chime = _env("VOXENO_END_CHIME", "async")
    orig_feedback = cv.play_audio_feedback

    async def feedback(text, *a, **k):
        if text == "listening" and (not start_chime or (bargein is not None and bargein.barged_in())):
            return None
        if text == "finished":
            clip, _ack["pending"] = _ack["pending"], None
            if clip is not None:
                play_clip(clip)
                return None
        if text == "finished" and end_chime != "sync":
            if end_chime != "off":                   # the chime blocks its event loop: give it its own thread
                threading.Thread(target=lambda: asyncio.run(orig_feedback(text, *a, **k)), name="voxeno-chime",
                                 daemon=True).start()
            return None
        return await orig_feedback(text, *a, **k)

    cv.play_audio_feedback = feedback

    stt = _Stt()
    global LATE_S
    late_s = LATE_S = _num("VOXENO_LATE_S", str(LATE_S))
    global SPEAKER_MIN, ENGLISH_MIN
    ENGLISH_MIN = _num("VOXENO_ENGLISH_MIN", str(ENGLISH_MIN))
    SPEAKER_MIN = _num("VOXENO_SPEAKER_MIN", str(SPEAKER_MIN))
    spec_ms = _num("VOXENO_SPEC_MS", "300")
    end_ms = _num("VOXENO_END_MS", "600")
    orig_record = cv.record_audio_with_silence_detection

    def control_says_stop():
        try:
            from voice_mode.control_channel import get_control_state
            snap = get_control_state().snapshot()
            return bool(snap.is_stopped or snap.is_skip_forward
                        or (getattr(cv, "COMMAND_SKIP_BACK", None) and snap.pending_transport == cv.COMMAND_SKIP_BACK))
        except Exception:
            return False

    def record(max_duration, disable_silence_detection=False, min_duration=0.0, vad_aggressiveness=None,
               stop_event=None):
        global _cache
        if disable_silence_detection or getattr(cv, "DISABLE_SILENCE_DETECTION", False):
            return orig_record(max_duration, disable_silence_detection, min_duration, vad_aggressiveness, stop_event)
        src = None
        try:
            src = bargein.claim_source() if bargein is not None else None
        except Exception as exc:
            log.warning(f"voxeno_fluid: no hand-over from barge-in: {exc!r}")
        if src is None:
            try:
                src = MicSource()
            except Exception as exc:
                log.warning(f"voxeno_fluid: own mic failed, using VoiceMode's recorder: {exc!r}")
                return orig_record(max_duration, disable_silence_detection, min_duration, vad_aggressiveness,
                                   stop_event)
        keep = False
        vad_level = vad_aggressiveness if vad_aggressiveness is not None else getattr(cv, "VAD_AGGRESSIVENESS", 3)
        long_ms = float(getattr(cv, "SILENCE_THRESHOLD_MS", 2000))
        try:
            ep = Endpointer(stt, vad_level, spec_ms, end_ms, long_ms,
                            max(float(getattr(cv, "MIN_RECORDING_DURATION", 0.5)), min_duration),
                            spoken=str((_warm.get("payload") or {}).get("input", "")))
            audio, detected, spec = ep.run(src, max_duration, stop_event, control_says_stop)
            clip = None
            if detected and spec is not None and spec[0]:
                text = spec[0]
                again = any(f(text) for f in (getattr(cv, "should_repeat", None), getattr(cv, "should_wait", None))
                            if f is not None)        # VoiceMode answers these itself, at once
                nothing = (bargein is not None and bargein.last.get("triggered") and is_backchannel(text))
                if not again and not nothing:
                    clip = pick_ack(text)
            _ack["pending"] = clip                   # said in place of the "finished" chime (feedback, below)
            if detected and late_s > 0:              # keep listening: the user may go on, now or while Claude works
                global _tail
                old = _take_tail()
                if old is not None:
                    old.stop_ev.set()
                _tail = TailListener(src, lambda: Endpointer(stt, vad_level, spec_ms, end_ms, long_ms, 0.0),
                                     ignore_s=0.4 if clip is None else len(clip) / SR + 0.3)
                keep = True
        except Exception as exc:                     # never lose the user's turn to a bug here
            log.warning(f"voxeno_fluid: listening failed ({exc!r}); using VoiceMode's recorder")
            src.close()
            return orig_record(max_duration, disable_silence_detection, min_duration, vad_aggressiveness, stop_event)
        finally:
            if not keep:
                src.close()
        ep.t_end = time.perf_counter() - (ep.t0 or time.perf_counter())
        _cache = (audio, spec) if (detected and spec is not None) else None
        global last
        last = ep
        ends = [d for (_, e, d) in ep.trace if e == "end"]
        log.info(f"voxeno_fluid: turn ended ({ends[-1] if ends else 'no end decision'}), "
                 f"{len(audio) / SR:.1f}s of audio, {'from ' + type(src).__name__}")
        return audio, detected

    cv.record_audio_with_silence_detection = record

    orig_stt = cv.speech_to_text

    async def speech_to_text(audio_data, *a, **k):
        global _cache
        c = _cache
        if c is not None and c[0] is audio_data:
            _cache = None
            text, size, ms = c[1]
            try:
                from voice_mode.simple_failover import detect_provider_type
                provider = detect_provider_type(stt.url)
            except Exception:
                provider = "whisper"
            metrics = {"file_size_bytes": size, "request_time_ms": round(ms, 1), "is_local": False,
                       "speculative": True}
            if not text:
                return {"error_type": "no_speech", "provider": provider, "metrics": metrics, "audio_path": None}
            return {"text": text, "provider": provider, "endpoint": stt.url, "metrics": metrics, "audio_path": None}
        return await orig_stt(audio_data, *a, **k)

    cv.speech_to_text = speech_to_text

    # Talking over a speak-only message (Claude's progress updates) cuts it, and VoiceMode would then return without
    # listening, so the words were lost. Listen once more and hand them to Claude with the result.
    orig_core = cv._converse_core

    async def converse_core(*a, **k):
        wfr = k.get("wait_for_response", True)
        speak_only = (not wfr) if isinstance(wfr, bool) else str(wfr).strip().lower() in ("false", "0", "no", "off")
        tail = _take_tail()
        if tail is not None:
            if tail.speech.is_set() or not tail.done.is_set():
                tail.waiting.set()                   # stops it at once unless the user is talking right now
                await asyncio.get_running_loop().run_in_executor(None, tail.done.wait, 90.0)
            else:
                tail.stop_ev.set()
            if tail.text and tail.t_done is not None and time.perf_counter() - tail.t_done < LATE_S:
                log.info(f"voxeno_fluid: the user went on talking: {tail.text!r}; this message is not spoken")
                start_keep_warm()
                note = ("Not spoken: the user went on talking after their last words, so this message was dropped. "
                        "Reply to everything they said.")
                return (f"{note} The user added: {tail.text}" if speak_only
                        else f"{note} | Voice response: {tail.text}")
        plain = not a and not k.get("turns") and isinstance(k.get("message"), str)
        heard_before = ""                            # of this message, spoken in earlier rounds (see resume)
        resumed = 0
        note = ""
        while True:
            if bargein is not None:
                bargein.last.update(triggered=False, played=None)
            res = await orig_core(*a, **k)
            cut = bargein is not None and bool(bargein.last.get("triggered"))
            said = None if speak_only else voice_response(res)
            if (cut and speak_only and plain and bargein.barged_in() and _on("VOXENO_LISTEN_AFTER_BARGEIN")):
                # VoiceMode returns from a cut speak-only message without listening: listen once
                try:
                    from voice_mode.control_channel import get_control_state
                    lr = await cv.listen_and_transcribe(
                        get_control_state(),
                        listen_duration_max=float(getattr(cv, "DEFAULT_LISTEN_DURATION", 30) or 30),
                        listen_duration_min=0.0, disable_silence_detection=False, vad_aggressiveness=None,
                        chime_enabled=k.get("chime_enabled"), chime_leading_silence=None,
                        chime_trailing_silence=None, transport="local", event_logger=None)
                    if lr.outcome == "answered" and lr.text:
                        said = lr.text
                except Exception as exc:
                    log.warning(f"voxeno_fluid: listening after an interrupted speak-only message failed: {exc!r}")
            if not plain:
                break
            if cut:
                heard, rest = heard_and_rest(bargein.last.get("played"))
                if rest and is_backchannel(said) and resumed < 2 and _on("VOXENO_RESUME"):
                    # nothing was said, or just "mm-hm": not an interruption after all. Go on from the cut sentence.
                    resumed += 1
                    heard_before = f"{heard_before} {heard}".strip()
                    log.info(f"voxeno_fluid: interrupted by {said!r}: going on with the rest of the message")
                    k = dict(k, message=rest)
                    continue
                heard = f"{heard_before} {heard}".strip()
                log.info(f"voxeno_fluid: message interrupted, the user said {said!r}")
                note = "The user interrupted this message."
                if speak_only and said:
                    note = (f"The user interrupted this message and said: {said.strip()}"
                            + ("" if said.strip()[-1:] in ".!?" else "."))
                note += f' They heard: "{heard}"' if heard else " They heard little or none of it."
                if rest:
                    note += f' They did not hear: "{rest[:400]}"'
            break
        if note:
            res = f"{res} | {note}"
        if speak_only and plain and late_s > 0:
            # after a spoken update the mic stays open too: what the user says while Claude works reaches Claude
            # with its next converse call
            try:
                global _tail
                src = bargein.claim_source() if bargein is not None else None
                if src is None:
                    src = MicSource()
                old = _take_tail()
                if old is not None:
                    old.stop_ev.set()
                vad_level = getattr(cv, "VAD_AGGRESSIVENESS", 3)
                long_ms = float(getattr(cv, "SILENCE_THRESHOLD_MS", 2000))
                _tail = TailListener(src, lambda: Endpointer(stt, vad_level, spec_ms, end_ms, long_ms, 0.0),
                                     ignore_s=0.2)
            except Exception as exc:
                log.debug(f"voxeno_fluid: not listening on after the spoken update: {exc!r}")
        return res

    cv._converse_core = converse_core
    log.info(f"voxeno_fluid: installed (sentence split {_on('VOXENO_TTS_SPLIT')}, start chime {start_chime}, "
             f"end chime {end_chime}, speculative STT after {spec_ms:.0f} ms, end after {end_ms:.0f} ms "
             f"when finished, voice detection {models()['vad']}, Smart Turn "
             f"{'on' if models()['smart'] is not None else 'off'}, voice check "
             f"{'on' if models()['spk'] is not None else 'off'}, barge-in {'on' if bargein is not None and bargein.installed else 'off'})")
    return True


try:
    install()
except Exception as _exc:                            # never break VoiceMode because of this add-on
    log.warning(f"voxeno_fluid: not installed: {_exc!r}")
