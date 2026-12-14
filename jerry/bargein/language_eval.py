"""How sure is TOM's server that speech is English, by length of speech? English and foreign synthetic voices.

    uvx --with onnxruntime --from voice-mode==9.1.0 python -I -u language_eval.py

Kokoro has no Czech voice, so Spanish, French and Italian stand in for "not English".
"""
import os, pathlib, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["VOXENO_SPEAKER"] = "0"
import httpx
import numpy as np

import voxeno_fluid as vf

SR = 24000
EN = "Can you also check the logs on the desktop, and tell me what you find there?"
SPEECH = {
    "English af_heart": ("af_heart", EN), "English am_adam": ("am_adam", EN), "English bm_george": ("bm_george", EN),
    "Spanish": ("ef_dora", "Ven aquí, por favor, la comida ya está en la mesa y se está enfriando."),
    "French": ("ff_siwis", "Viens ici, s'il te plaît, le repas est sur la table et il refroidit."),
    "Italian": ("if_sara", "Vieni qui, per favore, il pranzo è sulla tavola e si sta raffreddando."),
}
stt = vf._Stt()
stt.can_tell_language = True
print("English probability after 1.2, 2, 3, 4 s of speech")
ms = []
for name, (voice, text) in SPEECH.items():
    r = httpx.post("http://tom:8000/v1/audio/speech", timeout=60,
                   json={"model": "tts-1", "voice": voice, "input": text, "response_format": "pcm"})
    r.raise_for_status()
    x = np.frombuffer(r.content, np.int16)
    x = x[np.argmax(np.abs(x) > 500):]                 # without the silence at the start
    out = []
    for s in (1.2, 2, 3, 4):
        t0 = time.perf_counter()
        out.append(stt.english(x[:int(s * SR)]))
        ms.append((time.perf_counter() - t0) * 1000)
    print(f"{name:18s}", "  ".join("none" if p is None else f"{p:.3f}" for p in out), flush=True)
print(f"time per check, network included: median {np.median(ms):.0f} ms, longest {max(ms):.0f} ms")
os._exit(0)
