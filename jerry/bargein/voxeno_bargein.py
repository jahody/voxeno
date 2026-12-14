"""voxeno_bargein: interrupt VoiceMode by talking over it (JERRY: laptop speakers + built-in mic).

Loaded inside the VoiceMode MCP server before it starts (see the `voicemode` start command in ~/.claude.json).
VoiceMode 9.1 already supports barge-in through its control channel: a skip_forward during speech cuts playback and
goes straight to listening (streaming.py / converse.py, VM-1739). On Windows that channel's socket is unavailable, so
this add-on triggers the same in-process control state itself when it hears the user.

How it hears the user over its own voice:
- Every TTS chunk VoiceMode writes to its output stream is kept as the echo reference.
- A mic stream runs while VoiceMode speaks. A partitioned-block frequency-domain NLMS echo canceller (450-4500 Hz,
  160 ms filter) removes the speech coming back from the speakers; a detector looks for speech-like energy in what is
  left. Tested on recordings: 14-16 dB echo removal, no false triggers, a voice at 0.2-0.5x the TTS level caught in
  0.25-0.6 s.
- It only arms after 1.2 s of speech and only while the canceller removes at least 6 dB, so a broken echo path
  leads to no interruption rather than a false one.
- On a trigger: request skip_forward, skip the "listening" chime, and record the user itself from 0.4 s before the
  trigger (echo-cancelled while the speech was still playing, raw mic after), ending on VoiceMode's silence threshold.

Switch off with VOXENO_BARGEIN=0 in the environment (e.g. in ~/.voicemode/voicemode.env).
Log lines go to the VoiceMode server's stderr with the prefix "voxeno_bargein".
"""
import json
import logging
import os
import queue
import threading
import time

import numpy as np

log = logging.getLogger("voicemode.voxeno_bargein")


def _env_on(name, default="1"):
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off", "")


SR = 24000
BLOCK = 384            # 16 ms echo-canceller block
PARTS = 10             # 160 ms filter
MU = 0.3
FRAME = 720            # 30 ms detector frame
LAT_DEFAULT = 0.300    # write-to-mic latency on JERRY (measured 2026-11-25: 0.295-0.300 s)
MARGIN = 0.020         # causality margin for the filter
ARM_AFTER = 0.7        # seconds of reference before a trigger is allowed (was 1.2 until the alignment came earlier)
MEASURE_FIRST = 0.6    # s of reference written before the first alignment try (~0.3 s of it has reached the mic)
# (2026-11-26, 18 recorded sessions: GCC-PHAT from 0.3 s of echo gave the same offset as from 0.7 s in all of them,
#  +-3 samples in two with a weak peak, which the 0.15 threshold below defers; replayed with the warm filter, arming
#  at 0.7 s caught a voice starting 0.8-1.5 s in, 0.2-0.6 s after it began, with no false trigger in 7 quiet sessions)
MIN_ERLE = 6.0         # dB of echo removal required before a trigger is allowed
K_ECHO, K_NOISE, NEED, WINDOW, VAD_LEVEL = 1.0, 4.0, 9, 11, 2   # 9 of 11 frames: a 0.25 s knock or "hm" is not enough
FRESH_VAD = False      # True: a new webrtcvad per frame (one kept for a session adapts to the room and misses quiet voices)
CLIP = 2.5             # a block whose residual is > CLIP x its usual level is a burst (a voice, a knock): don't learn it
HOLD = 12              # blocks (~190 ms) adaptation stays frozen after a double-talk hint
PREROLL = 0.4
TAIL = 0.35            # s after the speech's last echo still echo-cancelled for the listen step (reverb, filter)
HANDOVER_AGE = 3.0     # s after playback ends that the listen step may still take over the mic session
STATE_FILE = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "voxeno", "bargein.json")
DEBUG_DIR = os.environ.get("VOXENO_BARGEIN_DEBUG", "").strip()   # folder: save each session's audio + frame log
# A saved filter belongs to one pair of speakers and mic. JERRY, 2026-11-27: the sound went to the external monitor
# instead of the laptop speakers, the laptop's filter then added echo (removal -13 dB, still -1 dB after 18 s), and
# barge-in never armed. So each device pair keeps its own filter and latency, and a warm-started filter that makes
# things worse is dropped for a cold one, which learns a new path in a few seconds.
WRONG_ERLE = -2.0      # dB: a warm-started filter this bad ...
WRONG_AFTER = 1.5      # ... this many seconds into the speech is for another echo path: start cold


class EchoCanceller:
    """Partitioned-block frequency-domain NLMS (overlap-save)."""

    def __init__(self, block=BLOCK, partitions=PARTS, mu=MU, eps=1e-3):
        self.N, self.P, self.mu, self.eps = block, partitions, mu, eps
        self.W = np.zeros((partitions, block + 1), complex)
        self.Xh = np.zeros((partitions, block + 1), complex)
        self.xprev = np.zeros(block)
        self.pow = np.ones(block + 1)
        self.ref_rms = 0.0
        self.blocks = 0

    @property
    def settled(self):
        """The reference history fills all partitions. Before that, the echo estimate is incomplete and the step
        normalisation far too small: learning then wrecked a warm-started filter (it fell from ~20 dB to ~4 dB)."""
        return self.blocks > self.P

    def filter(self, mic, ref):
        """Echo estimate and residual for one block (call adapt() afterwards to learn from it)."""
        N = self.N
        self.blocks += 1
        X = np.fft.rfft(np.concatenate([self.xprev, ref])); self.xprev = ref.copy()
        self.Xh = np.roll(self.Xh, 1, axis=0); self.Xh[0] = X
        y = np.fft.irfft(np.sum(self.W * self.Xh, axis=0))[N:]
        self.pow = 0.7 * self.pow + 0.3 * np.sum(np.abs(self.Xh) ** 2, axis=0)
        self.ref_rms = float(np.sqrt(np.mean(ref ** 2)))
        return mic - y, y

    def adapt(self, e):
        if self.ref_rms <= 60 or not self.settled:         # nothing playing, or history not filled yet
            return
        N = self.N
        E = np.fft.rfft(np.concatenate([np.zeros(N), e]))
        G = self.mu * E / (self.pow + self.eps * np.mean(self.pow) + 2 * N * 40.0 ** 2)
        for p in range(self.P):
            g = np.fft.irfft(np.conj(self.Xh[p]) * G)[:N]
            self.W[p] += np.fft.rfft(np.concatenate([g, np.zeros(N)]))


class Detector:
    def __init__(self, need=NEED, window=WINDOW, fresh_vad=FRESH_VAD):
        import webrtcvad
        self.vad = webrtcvad.Vad(VAD_LEVEL)
        self.fresh_vad = fresh_vad                    # a new VAD per frame (see FRESH_VAD)
        self.need, self.window = need, window
        self.noise = None
        self.hist = []
        self.last = (0.0, 0.0, False, False)

    def frame(self, resid, echo):
        from scipy.signal import resample_poly
        er = float(np.sqrt(np.mean(resid ** 2)) + 1e-6)
        yr = float(np.sqrt(np.mean(echo ** 2)) + 1e-6)
        if self.noise is None:
            self.noise = 10.0                              # band-limited room noise on JERRY is ~5-15 (int16 units)
        if yr < 30 and er > 0.5:                          # no echo now: track the noise floor (ignore digital silence)
            self.noise = 0.98 * self.noise + 0.02 * er if er < 3 * self.noise else self.noise * 1.002
        self.noise = min(max(self.noise, 5.0), 200.0)
        r16 = np.clip(resample_poly(resid, 2, 3), -32768, 32767).astype(np.int16)
        if self.fresh_vad:
            import webrtcvad
            v = webrtcvad.Vad(VAD_LEVEL).is_speech(r16.tobytes(), 16000)
        else:
            v = self.vad.is_speech(r16.tobytes(), 16000)
        speech = v and er > K_NOISE * self.noise and er > K_ECHO * yr
        self.last = (er, yr, v, speech)
        self.hist = (self.hist + [speech])[-self.window:]
        return sum(self.hist) >= self.need


class Pipeline:
    """Everything between raw mic/reference blocks and a trigger decision: band-pass, echo canceller with a
    double-talk guard, echo-removal (ERLE) tracking and the detector. No audio I/O, so replay.py runs recorded
    sessions through exactly this code.

    Double talk (robust=True): a residual far above its usual level is not echo. Such a block is not learned from at
    full strength (clipped while the filter is still untrained, skipped once it works) and does not count in the
    ERLE estimate. Without this, one knock or "hm" wrecked a trained filter for ~6 s, and the user's own voice
    pulled the ERLE estimate below MIN_ERLE, which blocked the very trigger it was meant to allow."""

    def __init__(self, W=None, robust=True, need=NEED, window=WINDOW, fresh_vad=None):
        from scipy.signal import butter, sosfilt_zi
        self.sos = butter(4, [450, 4500], btype="band", fs=SR, output="sos")
        zi = sosfilt_zi(self.sos)
        self.zi_m, self.zi_r = zi * 0.0, zi * 0.0
        self.robust = robust
        self.det = Detector(need, window, FRESH_VAD if fresh_vad is None else fresh_vad)
        self.fr_res, self.fr_echo = [], []
        self.reset(W)

    def reset(self, W=None):
        """New echo canceller (keeping filter W if given) and fresh statistics: after the alignment changes."""
        self.aec = EchoCanceller()
        if W is not None and W.shape == self.aec.W.shape:
            self.aec.W = W.copy()
        self.e_mic = self.e_res = 1e-9
        self.det.hist = []           # detector flags from before the reset came from the old alignment
        self.scale = None            # usual residual level while something plays (grows at most 5 % per block)
        self.hold = 0                # blocks to keep adaptation frozen (possible double talk)

    def erle(self):
        return 10 * np.log10(self.e_mic / self.e_res)

    def block(self, m, r, adapt=True):
        """One BLOCK of mic and aligned reference. Returns (residual, hit); hit is None until a FRAME completes."""
        from scipy.signal import sosfilt
        mf, self.zi_m = sosfilt(self.sos, m, zi=self.zi_m)
        rf, self.zi_r = sosfilt(self.sos, r, zi=self.zi_r)
        working = self.erle() >= MIN_ERLE
        e, y = self.aec.filter(mf, rf)
        er = float(np.sqrt(np.mean(e ** 2))) + 1e-6
        burst = False
        if self.robust and self.aec.ref_rms > 60:
            if self.scale is None:
                self.scale = max(er, 20.0)
            lim = CLIP * self.scale
            burst = er > lim
            self.scale = 0.95 * self.scale + 0.05 * min(er, lim)
        # freeze ~200 ms after a hint of a voice that isn't in the reference, but only once the filter works:
        # while it is untrained, its own leftover echo looks like a voice
        hint = self.det.last[3] or burst
        self.hold = HOLD if (hint and working) else max(0, self.hold - 1)
        if adapt and self.hold == 0:
            self.aec.adapt(e * (lim / er) if burst else e)
        if (np.sqrt(np.mean(y ** 2)) > 60 and self.aec.settled                    # echo-dominated
                and not (self.robust and (burst or self.hold))):
            self.e_mic = 0.97 * self.e_mic + 0.03 * float(np.mean(mf ** 2))
            self.e_res = 0.97 * self.e_res + 0.03 * float(np.mean(e ** 2))
        self.fr_res.append(e); self.fr_echo.append(y)
        if sum(len(x) for x in self.fr_res) < FRAME:
            return e, None
        er_f = np.concatenate(self.fr_res); ey_f = np.concatenate(self.fr_echo)
        self.fr_res, self.fr_echo = [er_f[FRAME:]], [ey_f[FRAME:]]
        return e, self.det.frame(er_f[:FRAME], ey_f[:FRAME])


def _load_latency():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return float(json.load(f).get("latency_s", LAT_DEFAULT))
    except Exception:
        return LAT_DEFAULT


def _save_latency(lat):
    try:
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump({"latency_s": round(lat, 4), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    except Exception:
        pass


class Session:
    """One TTS utterance: mic capture, echo cancelling and detection while VoiceMode speaks."""

    def __init__(self, sd, latency=None):
        self.sd = sd
        self.dev = _device(sd)       # the speakers and mic in use now: their own filter and latency
        self.lat = _dev[self.dev]["latency"] if latency is None else latency
        self.warm = _dev[self.dev]["filter"] is not None
        self.ref = np.zeros(SR * 120, np.float32); self.nref = 0      # reference, up to 2 min
        self.t_write0 = None
        self.mic_q = queue.Queue()
        self.mic_raw = []            # raw mic blocks (int16), in order
        self.nmic = 0                # mic samples processed by the worker
        self.t_mic0 = None
        self.resid = np.zeros(SR * 150, np.float32)   # echo-cancelled mic, aligned with mic sample index
        self.pipe = Pipeline(_dev[self.dev]["filter"])     # warm start: a device pair's echo path doesn't change
        self.triggered = False; self.trigger_index = None
        self.collected = False       # VoiceMode's listen step took over the recording after a trigger
        self.underflows = 0
        self.vhist = []              # (mic index, the detector's speech flag) for the last ~3 s of frames
        self.onset_index = None      # where the voice that triggered began
        self.measured_offset = None; self.next_measure = MEASURE_FIRST   # s of reference before measuring alignment
        self.frames = []
        self.playback_end_index = None
        self.end_index = None        # mic samples captured when playback ended
        self.t_end = None
        self.process_until = None    # after playback: echo-cancel up to this mic index, then only capture
        self.ended = threading.Event()   # playback ended
        self.closed = threading.Event()
        self.lock = threading.Lock()
        last.update(triggered=False, played=None)
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=FRAME, callback=self._cb)
        self.stream.start()
        self.worker = threading.Thread(target=self._run, name="voxeno-bargein", daemon=True)
        self.worker.start()

    # --- capture -------------------------------------------------------------------------------------------------
    def _cb(self, indata, frames, t, status):
        if self.t_mic0 is None:
            self.t_mic0 = time.perf_counter() - frames / SR
        self.mic_q.put(indata[:, 0].copy())

    def add_ref(self, data):
        a = np.asarray(data).reshape(-1).astype(np.float32)
        with self.lock:
            if self.t_write0 is None:
                self.t_write0 = time.perf_counter()
            n = min(len(a), len(self.ref) - self.nref)
            self.ref[self.nref:self.nref + n] = a[:n]; self.nref += n

    def playback_ended(self):
        if self.ended.is_set():
            return
        self.playback_end_index = self.nmic
        self.end_index = sum(len(b) for b in self.mic_raw) + self.mic_q.qsize() * FRAME
        self.t_end = time.perf_counter()
        last["played"] = (max(0, self.end_index - self.measured_offset)
                          if (self.triggered and self.measured_offset is not None) else self.nref)
        if self.measured_offset is not None:
            if self.triggered:
                # VoiceMode aborted the stream: what it had written but not yet played never reached the speakers
                with self.lock:
                    cut = max(0, self.end_index - self.measured_offset + int(0.05 * SR))
                    if cut < self.nref:
                        self.ref[cut:self.nref] = 0.0
                self.process_until = self.end_index + int(TAIL * SR)
            else:
                self.process_until = max(self.end_index, self.measured_offset + self.nref) + int(TAIL * SR)
        else:
            self.process_until = self.nmic
        self.ended.set()

    def source(self):
        """Mic frames for VoiceMode's listen step. After a barge-in from just before it; otherwise from where the
        speech's last echo reached the mic. Echo-cancelled while echo may still be in the room, raw after that."""
        if self.triggered:
            start = max(0, min(self.trigger_index - int(PREROLL * SR), (self.onset_index or self.trigger_index)
                                - int(0.15 * SR)))
        elif self.measured_offset is not None:
            start = max(self.measured_offset + self.nref, (self.end_index or 0) - int(0.25 * SR)) + int(0.05 * SR)
        else:                                            # short reply, never aligned: raw mic, past its echo
            start = (self.end_index or self.nmic) + int(0.12 * SR)
            if self.t_write0 is not None and self.t_mic0 is not None:
                start = max(start, self._offset() + int(MARGIN * SR) + self.nref + int(0.15 * SR))
        return _Source(self, start, self.process_until or start)

    # --- processing ----------------------------------------------------------------------------------------------
    def _offset(self):
        """mic index = ref index + offset (samples). From timestamps until measured from the audio itself."""
        if self.measured_offset is not None:
            return self.measured_offset
        return int(round(((self.t_write0 - self.t_mic0) + self.lat - MARGIN) * SR))

    def _measure_offset(self):
        """GCC-PHAT between everything the mic heard and everything played so far (~1 s in). Resets the filter."""
        mic = np.concatenate(self.mic_raw).astype(np.float32)
        with self.lock:
            ref = self.ref[:self.nref].copy()
        n = 1 << int(np.ceil(np.log2(len(mic) + len(ref))))
        R = np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref, n))
        cc = np.fft.irfft(R / (np.abs(R) + 1e-9), n)[:SR * 2]
        k = int(np.argmax(cc))
        if cc[k] < (0.15 if self.nref < SR else 0.1):     # early tries need a clearer peak
            return False                                  # no clear echo yet (or speakers muted): try again later
        self.measured_offset = k - int(MARGIN * SR)
        self.pipe.reset(self.pipe.aec.W if self.warm else None)   # keep a warm-started filter, reset a cold one
        log.info(f"voxeno_bargein: echo found {k / SR * 1000:.0f} ms after the mic started (peak {cc[k]:.2f})")
        return True

    def _run(self):
        pending = np.zeros(0, np.float32)
        try:
            while not self.closed.is_set():
                try:
                    blk = self.mic_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                self.mic_raw.append(blk)
                if self.t_write0 is None or (self.ended.is_set() and self.nmic >= (self.process_until or 0)):
                    self.nmic += len(blk)        # keep capturing (hand-over to the listen step), no processing
                    continue
                if self.measured_offset is None and self.nref >= self.next_measure * SR:
                    if not self._measure_offset():
                        self.next_measure += 0.2
                pending = np.concatenate([pending, blk.astype(np.float32)])
                while len(pending) >= BLOCK:
                    m = pending[:BLOCK]; pending = pending[BLOCK:]
                    i0 = self.nmic; self.nmic += BLOCK
                    r0 = i0 - self._offset()
                    with self.lock:
                        r = np.zeros(BLOCK, np.float32)
                        a, b = max(r0, 0), min(r0 + BLOCK, self.nref)
                        if b > a:
                            r[a - r0:b - r0] = self.ref[a:b]
                    e, hit = self.pipe.block(m, r, adapt=self.measured_offset is not None and not self.triggered)
                    if i0 + BLOCK <= len(self.resid):
                        self.resid[i0:i0 + BLOCK] = e
                    if hit is not None:
                        played = max(0, r0) / SR
                        erle = self.pipe.erle()
                        self.vhist = (self.vhist + [(i0, self.pipe.det.last[3])])[-100:]
                        if DEBUG_DIR:
                            d = self.pipe.det
                            self.frames.append((played, erle, d.last[0], d.last[1], d.noise, d.last[2], d.last[3], hit,
                                                self.measured_offset is not None))
                        if (self.warm and self.measured_offset is not None and played >= WRONG_AFTER
                                and erle < WRONG_ERLE):
                            self.warm = False
                            self.pipe.reset(None)
                            log.info(f"voxeno_bargein: the saved echo filter doesn't fit these speakers "
                                     f"(removal {erle:.1f} dB): learning a new one")
                            continue
                        tail = played > self.nref / SR - 0.3          # last 0.3 s of the speech: echo tail, no triggers
                        if (hit and not tail and not self.triggered and not self.ended.is_set()
                                and self.measured_offset is not None and played >= ARM_AFTER and erle >= MIN_ERLE):
                            self._trigger(i0, erle, played)
        except Exception as exc:
            log.warning(f"voxeno_bargein worker stopped: {exc!r}")

    def _trigger(self, index, erle, played):
        self.triggered = True
        last["triggered"] = True
        self.trigger_index = index
        # the voice began before the trigger (9 of 11 frames take a while, longer when it is barely above the
        # echo): go back over the frames where it dominated, across gaps of up to 0.45 s, at most 2 s
        onset, gap = index, 0
        for i, sp in reversed(self.vhist):
            if index - i > 2 * SR:
                break
            if sp:
                onset, gap = i, 0
            else:
                gap += FRAME
                if gap > int(0.45 * SR):
                    break
        self.onset_index = onset
        try:
            from voice_mode.control_channel import get_control_state
            get_control_state().request_skip_forward()
        except Exception as exc:
            log.warning(f"voxeno_bargein: could not request skip_forward: {exc!r}")
        log.info(f"voxeno_bargein: user speech over playback -> interrupting (echo removal {erle:.1f} dB, "
                 f"{played:.1f}s into the speech)")

    def close(self):
        if not self.closed.is_set():
            self.closed.set()
            if self.underflows:
                log.info(f"voxeno_bargein: {self.underflows} output underflows during this reply")
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
            if DEBUG_DIR:
                try:
                    os.makedirs(DEBUG_DIR, exist_ok=True)
                    np.savez(os.path.join(DEBUG_DIR, time.strftime("bargein_%H%M%S.npz")),
                             mic=np.concatenate(self.mic_raw) if self.mic_raw else np.zeros(0, np.int16),
                             ref=self.ref[:self.nref], offset=-1 if self.measured_offset is None else self.measured_offset,
                             frames=np.array(self.frames, float), trigger=-1 if self.trigger_index is None else self.trigger_index)
                except Exception as exc:
                    log.warning(f"voxeno_bargein: debug save failed: {exc!r}")
            # keep a well-trained filter for the next utterance (and the next VoiceMode start)
            try:
                erle = self.pipe.erle()
                if self.measured_offset is not None and erle >= 8.0:
                    _set_filter(self.pipe.aec.W, erle, self.dev)
            except Exception:
                pass
            # learn the real latency for next time (GCC-PHAT on what was played vs what the mic heard)
            try:
                if self.nref > SR * 2 and self.t_write0 is not None and self.t_mic0 is not None and not self.triggered:
                    mic = np.concatenate(self.mic_raw).astype(np.float32)
                    n = 1 << int(np.ceil(np.log2(len(mic) + self.nref)))
                    R = np.fft.rfft(mic, n) * np.conj(np.fft.rfft(self.ref[:self.nref], n))
                    cc = np.fft.irfft(R / (np.abs(R) + 1e-9), n)[:SR * 2]
                    k = int(np.argmax(cc))
                    if cc[k] > 0.15:
                        lat = k / SR - (self.t_write0 - self.t_mic0)
                        if 0.05 < lat < 1.0 and abs(lat - self.lat) > 0.003:
                            _set_latency(lat, self.dev)
            except Exception:
                pass


class _Source:
    """Frames (FRAME samples, int16) of a session's mic from index `start`, for the listen step. read() blocks until
    the next frame is there; `speaking` tells the listener the user is already talking (barge-in)."""

    def __init__(self, s, start, clean_until):
        self.s, self.i, self.clean_until = s, start, clean_until
        self.speaking = s.triggered
        self.dead = False

    def read(self, timeout):
        s, need = self.s, self.i + FRAME
        deadline = time.perf_counter() + timeout
        while True:
            if s.closed.is_set():
                self.dead = True
                return None
            captured = len(s.mic_raw) * FRAME             # the worker appends whole callback blocks of FRAME
            if self.i < self.clean_until:
                ready = s.nmic >= min(need, self.clean_until) and captured >= need
            else:
                ready = captured >= need
            if ready:
                break
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.005)
        k, off = divmod(self.i, FRAME)
        raw = s.mic_raw[k] if off == 0 else np.concatenate(s.mic_raw[k:k + 2])[off:off + FRAME]
        f = raw.astype(np.float32)
        a, b = self.i, min(need, self.clean_until)
        if b > a:                                         # echo may still be in the room: the cancelled signal
            f[:b - a] = s.resid[a:b] * 2.0                # (band-limited, so slightly boosted)
        self.i = need
        return np.clip(f, -32768, 32767).astype(np.int16)

    def close(self):
        self.s.close()


last = {"triggered": False, "played": None}   # the latest reply: was it interrupted, and how many samples of it
                                              # reached the speakers (voxeno_fluid: what the user heard)
_handover = None         # the last session whose playback ended or that barged in, until the listen step takes it
_active = None           # session of the utterance being played
_latency = None
_filter = None           # trained echo filter (warm start), also saved next to STATE_FILE
_lock = threading.Lock()
FILTER_FILE = os.path.join(os.path.dirname(STATE_FILE), "bargein_filter.npy")


def _load_filter(path=None):
    global _filter
    try:
        W = np.load(path or FILTER_FILE)
        if W.shape == (PARTS, BLOCK + 1):
            if path is None:
                _filter = W
            return W
    except Exception:
        if path is None:
            _filter = None
    return None


_dev = {}                # device key -> {"filter": W or None, "latency": s, "label": "speakers | mic"}


def _dev_files(key):
    d = os.path.dirname(STATE_FILE)
    return os.path.join(d, f"bargein-{key}.json"), os.path.join(d, f"bargein_filter-{key}.npy")


def _device(sd):
    """Key of the speakers and mic in use now; loads that pair's saved filter and latency on first use. A pair seen
    for the first time starts from the filter and latency saved before 2026-11-27 (the laptop's own speakers)."""
    try:
        i, o = sd.default.device
        label = f"{sd.query_devices(o)['name']} | {sd.query_devices(i)['name']}"
    except Exception:
        label = "default"
    import hashlib
    key = hashlib.sha1(label.encode("utf-8", "replace")).hexdigest()[:10]
    if key not in _dev:
        state_file, filter_file = _dev_files(key)
        lat, W = None, _load_filter(filter_file)
        try:
            with open(state_file, encoding="utf-8") as f:
                lat = float(json.load(f).get("latency_s"))
        except Exception:
            pass
        _dev[key] = {"filter": W if W is not None else _filter, "latency": lat if lat is not None else _latency,
                     "label": label}
        log.info(f"voxeno_bargein: audio devices: {label} ({'own' if W is not None else 'earlier' if _filter is not None else 'no'}"
                 f" saved echo filter, latency {_dev[key]['latency'] * 1000:.0f} ms)")
    return key


def _set_filter(W, erle, key):
    _dev[key]["filter"] = W.copy()
    try:
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        np.save(_dev_files(key)[1], _dev[key]["filter"])
    except Exception:
        pass
    log.info(f"voxeno_bargein: echo filter saved (removal {erle:.1f} dB)")


def _set_latency(lat, key):
    _dev[key]["latency"] = lat
    try:
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        with open(_dev_files(key)[0], "w", encoding="utf-8") as f:
            json.dump({"latency_s": round(lat, 4), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "devices": _dev[key]["label"]}, f)
    except Exception:
        pass
    log.info(f"voxeno_bargein: speaker-to-mic latency updated to {lat * 1000:.1f} ms")


installed = False


def barged_in():
    """The user is talking over the speech that just ended (VoiceMode's listen step comes next)."""
    s = _handover
    return s is not None and s.triggered and not s.closed.is_set()


def claim_source():
    """For VoiceMode's listen step: the mic session that barged in or whose playback just ended, as a frame source
    (see _Source). None when there is none (no speech before this listen, or it ended too long ago)."""
    global _handover
    with _lock:
        s, _handover = _handover, None
    if s is None or s.closed.is_set():
        return None
    if not s.triggered and (s.t_end is None or time.perf_counter() - s.t_end > HANDOVER_AGE):
        s.close()
        return None
    s.collected = True
    return s.source()


def _set_handover(s):
    global _handover, _active
    with _lock:
        old, _handover = _handover, s
        if _active is s:
            _active = None
    if old is not None and old is not s and not old.collected:
        old.close()

    def give_up():                                       # nobody listened (speak-only call): free the mic
        global _handover
        if not s.collected:
            with _lock:
                if _handover is s:
                    _handover = None
            s.close()
    threading.Timer(HANDOVER_AGE + (6.0 if s.triggered else 0.5), give_up).start()


def _record_after_barge_in(orig_record):
    """Listening after a barge-in when voxeno_fluid isn't loaded: from just before the interruption until
    VoiceMode's silence threshold."""
    def record(max_duration, disable_silence_detection=False, min_duration=0.0, vad_aggressiveness=None,
               stop_event=None):
        src = claim_source() if barged_in() else None
        if src is None:
            return orig_record(max_duration, disable_silence_detection, min_duration, vad_aggressiveness, stop_event)
        import webrtcvad
        from scipy.signal import resample_poly
        try:
            from voice_mode.config import SILENCE_THRESHOLD_MS, VAD_AGGRESSIVENESS
        except Exception:
            SILENCE_THRESHOLD_MS, VAD_AGGRESSIVENESS = 2000, 3
        vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        frames, silence, t0 = [], 0, time.perf_counter()
        try:
            while time.perf_counter() - t0 < max_duration and not (stop_event is not None and stop_event.is_set()):
                f = src.read(0.1)
                if f is None:
                    if src.dead:
                        break
                    continue
                frames.append(f)
                f16 = np.clip(resample_poly(f.astype(np.float32), 2, 3), -32768, 32767).astype(np.int16)
                silence = 0 if vad.is_speech(f16.tobytes(), 16000) else silence + 30
                if silence >= SILENCE_THRESHOLD_MS:
                    break
        finally:
            src.close()
        audio = np.concatenate(frames) if frames else np.zeros(0, np.int16)
        log.info(f"voxeno_bargein: recorded {len(audio) / SR:.1f}s after the interruption")
        return audio, len(audio) > 0
    return record


def install():
    global installed
    if not _env_on("VOXENO_BARGEIN"):
        log.info("voxeno_bargein: disabled (VOXENO_BARGEIN=0)")
        return False
    global _latency
    _latency = _load_latency()
    _load_filter()
    import sounddevice as sd
    from voice_mode.tools import converse as cv

    base = sd.OutputStream

    class TappedOutputStream(base):
        """VoiceMode's TTS writes go through here; callback streams (chimes) never call write()."""

        def write(self, data):
            global _active, _handover
            s = getattr(self, "_voxeno_session", None)
            if s is None:
                try:
                    with _lock:
                        old, _handover = _handover, None      # new speech: nobody listened after the last one
                        prev = _active
                        s = _active = Session(sd)
                    for o in (old, prev):
                        if o is not None and not o.collected:
                            o.playback_ended(); o.close()
                    self._voxeno_session = s
                except Exception as exc:
                    log.warning(f"voxeno_bargein: could not start listening during playback: {exc!r}")
                    self._voxeno_session = s = False
            if s:
                s.add_ref(data)
            underflowed = super().write(data)
            if s and underflowed:
                s.underflows += 1             # the speakers ran dry: the echo shifts against the reference
            return underflowed

        def _voxeno_end(self):
            s = getattr(self, "_voxeno_session", None)
            if s:
                s.playback_ended()
                _set_handover(s)             # VoiceMode's listen step continues on this mic stream
                self._voxeno_session = None

        def stop(self, *a, **k):
            self._voxeno_end(); return super().stop(*a, **k)

        def abort(self, *a, **k):
            self._voxeno_end(); return super().abort(*a, **k)

        def close(self, *a, **k):
            self._voxeno_end(); return super().close(*a, **k)

    sd.OutputStream = TappedOutputStream

    if _env_on("VOXENO_BARGEIN_LISTEN"):             # voxeno_fluid sets this to 0 and does the listening itself
        orig_feedback = cv.play_audio_feedback

        async def feedback(text, *a, **k):
            if barged_in() and text == "listening":
                return None                 # the user is already talking: no chime over them
            return await orig_feedback(text, *a, **k)

        cv.play_audio_feedback = feedback
        cv.record_audio_with_silence_detection = _record_after_barge_in(cv.record_audio_with_silence_detection)
    installed = True
    log.info(f"voxeno_bargein: installed (latency {_latency * 1000:.0f} ms, state {STATE_FILE})")
    return True


try:
    install()
except Exception as _exc:                        # never break VoiceMode because of this add-on
    log.warning(f"voxeno_bargein: not installed: {_exc!r}")
