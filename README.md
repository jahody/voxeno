# voxeno

Voice mode for [Claude Code](https://claude.com/claude-code), with speech recognition and speech synthesis running on your own GPU instead of a paid cloud API.

```mermaid
flowchart LR
  you(["🎤 You speak"]) -- "audio" --> stt["<b>Whisper</b><br/>speech → text<br/>0.35 s"]
  stt -- "text" --> cc["<b>Claude Code</b><br/>thinks and works"]
  cc -- "reply" --> tts["<b>Kokoro</b><br/>text → speech<br/>0.15 s"]
  tts -- "audio" --> hear(["🔈 You hear it"])

  hook["<b>Hook</b><br/>before each<br/>voice turn"] -- "/start" --> gate["<b>Gate</b><br/>wakes the GPU<br/>server in ~8 s,<br/>stops it after<br/>15 min idle"]
  gate -. "start / stop" .-> stt
  gate -.-> tts

  classDef laptop fill:#eef4ff,stroke:#4a6fd1,color:#111
  classDef gpu fill:#eaf7ea,stroke:#3a8a3a,color:#111
  class you,cc,hear,hook laptop
  class stt,tts,gate gpu
```

Blue runs on the laptop, green on the desktop's GPU. Each voice turn is one pass from left to right. Before it, a hook asks the gate to wake the speech server; after 15 quiet minutes the gate stops it again.

You talk to Claude Code on a laptop through [VoiceMode](https://github.com/mbailey/voicemode). The speech work runs on a desktop with an NVIDIA GPU, reached over [Tailscale](https://tailscale.com). The desktop runs the speech server only while voice mode is in use: it starts in about 8 s when a voice turn needs it and stops after 15 minutes of quiet, so the GPU and RAM are free the rest of the day.

In this repo the desktop is called **TOM** (folder `tom/`) and the laptop **JERRY** (folder `jerry/`). Both are Windows 11; the desktop has an RTX 3060 12 GB and 16 GB RAM.

## How it works

1. On the laptop, a Claude Code `PreToolUse` hook calls `http://tom:8001/start` before each VoiceMode turn and waits until the gate answers.
2. On the desktop, the gate (`tom/speaches-gate.py`) gets that call. If the speech server is not running, it starts `native/server.py` and warms both models with one speech and one transcription request. It answers once the server is ready: about 8–9 s from stopped, or at once when it is already up.
3. VoiceMode talks to the server at `http://tom:8000/v1`, which speaks the OpenAI audio API.
4. After 15 minutes with no `/start` call and no audio request, the gate asks the server to exit. It is gone in under a second, and the GPU memory and RAM are free again.

`scheme.html` is a one-page diagram of this.

### Gate, port 8001

Listens on the desktop's Tailscale address only.

| Request       | Effect                                                                   |
|---------------|--------------------------------------------------------------------------|
| `GET /start`  | Bring the server up and answer `{"ready": true, "cold": ..., "seconds": ...}` |
| `GET /stop`   | Stop the server now (answers 202, done in under a second)                |
| `GET /status` | `server`, `busy`, `idle_minutes`, `last_cold_start_seconds`              |

### Speech server, port 8000

`native/server.py` listens on 127.0.0.1 and the Tailscale address, never on the LAN.

| Request                          | Effect                                                              |
|----------------------------------|---------------------------------------------------------------------|
| `GET /health`                    | `OK`. The server only listens once both models are loaded.          |
| `GET /v1/models`                 | The two model ids plus `whisper-1`, `tts-1`, `tts-1-hd`              |
| `GET /v1/audio/voices`           | Kokoro voice names                                                  |
| `POST /v1/audio/speech`          | Text to speech: `mp3` (default), `wav`, `opus`, `aac`, `flac`, `pcm` (24 kHz, 16-bit) |
| `POST /v1/audio/transcriptions`  | Speech to text: `json` (default), `text`, `verbose_json`, `srt`, `vtt` |
| `POST /v1/audio/language`        | How likely the speech is English; no transcription                  |
| `GET /idle`                      | Seconds since the last audio request; the gate's idle stop reads it |
| `POST /shutdown`                 | Exit; accepted from 127.0.0.1 only                                  |

- Any model name is accepted, because each task has one model.
- Voice names: Kokoro names work as they are. OpenAI names map to the Kokoro voice of the same name (`alloy` → `af_alloy`, `nova` → `af_nova`, `echo` → `am_echo`, `onyx` → `am_onyx`, `fable` → `bm_fable`). Unknown voices fall back to `af_heart`.
- Speech-to-text is always English (`--stt-language en`, the default), whatever language a request names. Skipping Whisper's language detection saves about 0.25 s per transcription. Start the server with `--stt-language ""` to use each request's language instead.

### Models

- Speech-to-text: Whisper large-v3-turbo (`deepdml/faster-whisper-large-v3-turbo-ct2`) through faster-whisper, float16 on the GPU.
- Text-to-speech: Kokoro-82M (`speaches-ai/Kokoro-82M-v1.0-ONNX`) through kokoro-onnx on onnxruntime-gpu, default voice `af_heart`.
- About 2 GB of model files, downloaded to the Hugging Face cache on first use.

### Timings on an RTX 3060

| Step                                          | Time                          |
|-----------------------------------------------|-------------------------------|
| `/start` from stopped to ready                | 8–9 s                         |
| Model load                                    | Whisper 2.5 s, Kokoro 1.2–2 s |
| Text to speech, short phrase / 8.5 s of audio | 0.13–0.16 s / 0.41–0.48 s     |
| Speech to text, 3 s sample (`test.mp3`)       | 0.34–0.35 s                   |
| Stop                                          | 0.5–0.7 s                     |
| RAM while running                             | about 1.5 GB                  |
| GPU memory while running                      | about 2.8–3.3 GB              |

## Setup

### Desktop (the GPU machine)

1. Install Tailscale and note the machine's Tailscale IPv4 address (`tailscale ip -4`).
2. Build the server's Python 3.12 environment with [uv](https://docs.astral.sh/uv/). Everything stays on CUDA 12: CTranslate2 4.9.1 needs it, and onnxruntime-gpu 1.26.0 is the last CUDA 12 build. faster-whisper and kokoro-onnx pull in the CPU-only `onnxruntime`, which has to be swapped out:

   ```powershell
   uv venv --python 3.12 native\.venv
   uv pip install --python native\.venv\Scripts\python.exe -r native\requirements.txt
   uv pip uninstall --python native\.venv\Scripts\python.exe onnxruntime
   uv pip install --python native\.venv\Scripts\python.exe "onnxruntime-gpu[cuda,cudnn]==1.26.0"
   ```

3. Tell the gate which address to listen on. Create `voxeno.local.json` in the repo root (it is gitignored):

   ```json
   { "tailscale_ip": "100.x.y.z" }
   ```

   Or set the `VOXENO_BIND` environment variable, or pass `--bind`.
4. Allow ports 8000 and 8001 from Tailscale only. The scripts in `tom/firewall/` create Windows Defender Firewall rules for the Tailscale ranges (100.64.0.0/10 and fd7a:115c:a1e0::/48); run them in an elevated PowerShell and check the program paths in them first. If Windows asks whether to let Python through the firewall, don't click Cancel (that adds a block rule).
5. Start the gate at sign-in, hidden, for example with an HKCU `Run` entry:

   ```powershell
   Set-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' -Name 'Speaches gate' -Value '"C:\Python314\pythonw.exe" "<repo>\tom\speaches-gate.py"'
   ```

   The gate needs only the standard library. It retries every 15 s until Tailscale is up, and logs to `tom/speaches-gate.log`. The desktop must be signed in (locked is fine).

### Laptop (where you talk to Claude Code)

- Point VoiceMode's speech-to-text and text-to-speech at `http://tom:8000/v1` (use your desktop's Tailscale name), with model `tts-1`, voice `af_heart` and `VOICEMODE_WHISPER_LANGUAGE=en`.
- Add `jerry/voxeno_tom_start.py` as a Claude Code `PreToolUse` hook with matcher `mcp__voicemode__converse` and a 150 s timeout. It wakes the desktop before each voice turn, and blocks the turn with a clear message when the desktop can't be reached. Set `VOXENO_HOST` if your desktop isn't called `tom`.
- Optional:
  - `jerry/voxeno_mute.cs` mutes other apps' audio during a voice turn and restores it after (build line in the file).
  - Tell Claude in `~/.claude/CLAUDE.md` to speak short progress updates while it works in voice mode (`converse` with `wait_for_response=false`), so you can follow along without looking at the screen.
  - `jerry/bargein/` holds add-ons for VoiceMode 9.1: interrupting Claude by talking over it, and replies spoken sentence by sentence. They patch VoiceMode internals, so they are pinned to that version. See `jerry/bargein/README.md`.

To free the desktop early, open `http://tom:8001/stop`.

## Testing

Run the server on a spare port, loopback only, and check every endpoint:

```powershell
native\.venv\Scripts\python.exe native\server.py --hosts 127.0.0.1 --port 8010
native\.venv\Scripts\python.exe native\test_api.py http://127.0.0.1:8010
Invoke-RestMethod -Method Post http://127.0.0.1:8010/shutdown
```

- `native/test_api.py` checks every endpoint, voice name and audio format against `test.mp3` (a short synthesized sample, "Hello from the desktop GPU").
- `native/simulate_jerry.py --gate <url> --api <url>` plays three voice turns the way VoiceMode 9.1 makes them. It needs a separate environment with `openai`, `numpy` and `av==15.1.0`.
- `native/bench.py <label>` times model loading and inference without HTTP.

## Files

| File                       | What                                                          |
|----------------------------|---------------------------------------------------------------|
| `tom/speaches-gate.py`     | The on-demand gate                                            |
| `native/server.py`         | The speech server                                             |
| `native/requirements.txt`  | Package pins and install order                                |
| `native/test_api.py`, `simulate_jerry.py`, `bench.py` | Tests and benchmark; `bench-*.json` are results |
| `tom/firewall/*.ps1`       | One-time firewall rules                                       |
| `tom/model_aliases.json`, `tom/tests/` | From an earlier setup on [Speaches](https://github.com/speaches-ai/speaches) in Docker, which the native server replaced (start 38 s → 8 s, stop 90 s → 0.6 s) |
| `jerry/`                   | Laptop side: Claude Code hooks and VoiceMode add-ons          |
| `scheme.html`              | Diagram page of the setup                                     |
| `test.mp3`                 | Sample speech for the tests                                   |

## License

MIT. Whisper is MIT-licensed and Kokoro Apache-2.0.
