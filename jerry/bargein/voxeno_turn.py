"""voxeno_turn: two small neural models for voxeno_fluid's listening, both on JERRY's CPU through onnxruntime.

- SileroVad: is there a voice in this audio? (Silero VAD v5, MIT, 2.2 MB). Replaces webrtcvad plus the noise-floor
  rules in the Endpointer when VOXENO_VAD=silero.
- SmartTurn: has the speaker finished their turn? (Pipecat's Smart Turn v3.2, BSD 2-clause, 8.7 MB). It listens to
  the audio itself (intonation, pace), not to a transcript. Replaces the "reads as finished" rules when
  VOXENO_SMART_TURN=1.

The model files live in %LOCALAPPDATA%\\voxeno\\models (VOXENO_MODELS overrides):
  silero_vad.onnx            github.com/snakers4/silero-vad, src/silero_vad/data/silero_vad.onnx
  smart-turn-v3.2-cpu.onnx   huggingface.co/pipecat-ai/smart-turn-v3
onnxruntime is not part of VoiceMode's environment: its start command needs `--with onnxruntime`. Without it, or
without the files, available() is False and voxeno_fluid keeps its own rules.

Smart Turn wants Whisper's log-mel features (transformers.WhisperFeatureExtractor(chunk_length=8), do_normalize).
They are computed here in numpy, so transformers is not needed; `voxeno_turn_check.py` compares the two.
"""
import os
import threading

import numpy as np

SR16 = 16000
MODELS = os.environ.get("VOXENO_MODELS") or os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "voxeno", "models")
SILERO_FILE = os.path.join(MODELS, "silero_vad.onnx")
SMART_TURN_FILE = os.path.join(MODELS, "smart-turn-v3.2-cpu.onnx")

_sessions = {}
_lock = threading.Lock()


def _session(path):
    with _lock:
        s = _sessions.get(path)
        if s is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.inter_op_num_threads = 1
            so.intra_op_num_threads = 1 if path == SILERO_FILE else 2
            so.log_severity_level = 3
            s = _sessions[path] = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        return s


def available(which):
    """which: 'silero' or 'smart_turn'. True if onnxruntime and the model file are there and the model loads."""
    path = SILERO_FILE if which == "silero" else SMART_TURN_FILE
    try:
        if not os.path.exists(path):
            return False
        _session(path)
        return True
    except Exception:
        return False


class Resampler:
    """24 kHz int16 frames -> 16 kHz float32 in [-1, 1], frame by frame, without an artifact at each frame edge:
    each call resamples the frame together with the 240 samples before it and returns the middle (5 ms late)."""

    def __init__(self):
        self.tail = np.zeros(240, np.float32)

    def __call__(self, frame):
        from scipy.signal import resample_poly
        x = np.concatenate([self.tail, np.asarray(frame, np.float32)])
        self.tail = x[-240:]
        y = resample_poly(x, 2, 3)                   # 240 in -> 160 out
        n = len(frame) * 2 // 3
        return (y[80:80 + n] / 32768.0).astype(np.float32)


def to16k(audio24):
    """A whole 24 kHz int16 recording -> 16 kHz float32 in [-1, 1]."""
    from scipy.signal import resample_poly
    return (resample_poly(np.asarray(audio24, np.float32), 2, 3) / 32768.0).astype(np.float32)


class SileroVad:
    """Streaming voice probability. feed() takes 16 kHz float32 audio of any length and returns the probabilities
    of the 32 ms windows it completed (often one, sometimes none or two); `prob` is the latest."""
    WIN, CTX = 512, 64

    def __init__(self):
        self.sess = _session(SILERO_FILE)
        self.sr = np.array(SR16, np.int64)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(self.CTX, np.float32)
        self.buf = np.zeros(0, np.float32)
        self.prob = 0.0

    def feed(self, x16):
        self.buf = np.concatenate([self.buf, x16])
        out = []
        while len(self.buf) >= self.WIN:
            win, self.buf = self.buf[:self.WIN], self.buf[self.WIN:]
            x = np.concatenate([self.ctx, win])[None, :]
            p, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
            self.ctx = x[0, -self.CTX:]
            self.prob = float(p.reshape(-1)[0])
            out.append(self.prob)
        return out


# --- Whisper log-mel features, as transformers.WhisperFeatureExtractor(chunk_length=8) computes them ---------------
N_FFT, HOP, N_MELS, SECONDS = 400, 160, 80, 8


def _mel_filters():
    def hz_to_mel(f):
        f = np.asarray(f, np.float64)
        return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0),
                        f / (200.0 / 3))

    def mel_to_hz(m):
        m = np.asarray(m, np.float64)
        return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), m * (200.0 / 3))

    fft = np.linspace(0, SR16 / 2, N_FFT // 2 + 1)
    pts = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(SR16 / 2), N_MELS + 2))
    diff = np.diff(pts)
    ramps = pts[:, None] - fft[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / diff[:-1, None], ramps[2:] / diff[1:, None]))
    w *= (2.0 / (pts[2:] - pts[:-2]))[:, None]
    return w                                         # (80, 201)


_MEL = _mel_filters()
_WINDOW = np.hanning(N_FFT + 1)[:-1]                 # periodic Hann


def whisper_features(x16):
    """16 kHz float audio -> (1, 80, 800) float32: the last 8 s, zero-padded at the start when shorter."""
    n = SECONDS * SR16
    x = np.asarray(x16, np.float64)[-n:]
    if len(x) < n:
        x = np.concatenate([np.zeros(n - len(x)), x])
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)     # do_normalize
    x = np.pad(x, N_FFT // 2, mode="reflect")
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(1 + (len(x) - N_FFT) // HOP)[:, None]
    power = np.abs(np.fft.rfft(x[idx] * _WINDOW, axis=1)) ** 2          # (801, 201)
    logmel = np.log10(np.maximum(power @ _MEL.T, 1e-10)).T[:, :-1]      # (80, 800)
    logmel = np.maximum(logmel, logmel.max() - 8.0)
    return ((logmel + 4.0) / 4.0)[None].astype(np.float32)


class SmartTurn:
    """probability(x16): how likely the speaker has finished, from the audio of their turn so far (16 kHz float32,
    the pause at its end included). Above 0.5 counts as finished."""

    def __init__(self):
        self.sess = _session(SMART_TURN_FILE)

    def probability(self, x16):
        out = self.sess.run(None, {"input_features": whisper_features(x16)})
        return float(np.asarray(out[0]).reshape(-1)[0])
