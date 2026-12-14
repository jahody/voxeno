# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Voice mode for Claude Code across two machines. VoiceMode on the laptop JERRY sends speech over Tailscale to a GPU speech server on this desktop, TOM (Windows 11, RTX 3060 12 GB, 16 GB RAM). TOM runs the server only while voice mode is in use.

The folder can be the live setup on TOM, not a copy: the gate's sign-in entry points at `tom/speaches-gate.py`, and the gate starts `native/.venv`. Don't move or rename files, and don't move the venv. `native/.venv`, the live logs and scratch audio are gitignored.

**This repo is public.** Machine-specific and personal material lives in gitignored places and must never go into tracked files:
- `voxeno.local.json`: per-machine settings (`tailscale_ip`, read by the gate).
- `CLAUDE.local.md`: notes about the owner's own machines, if present. Read it when it exists.
- `private/`: backups, logs, personal docs.

No Tailscale addresses (100.x.y.z), tailnet names (`*.ts.net`), user names or home paths in tracked files: use placeholders, environment variables (`VOXENO_BIND`, `VOXENO_HOST`) or `voxeno.local.json`. A pre-commit hook (`hooks/pre-commit`, enabled with `git config core.hooksPath hooks`) blocks commits that contain them.

`README.md` is the public reference (how it works, setup, testing). Keep it in sync with any change. `scheme.html` is a simple diagram page of the setup.

## Voxeno 2.0 (separate repo)

Voxeno 2.0, a browser voice loop on Pipecat that runs Whisper and Kokoro in its own process and uses Qwen3 from Ollama, lives in its own repo, `voxeno2`, which has its own `CLAUDE.md`. 1.0 is not going to be retired (the user's decision, 2026-11-30): it stays the voice directly inside Claude Code, and 2.0 sits next to it for the other uses. The two share no code. The one rule that connects them: 1.0's speech server and 2.0 each hold about 3 GB of speech models, so only one uses the GPU at a time. Everything below describes 1.0.

## Architecture

Two processes on TOM, started in a chain:

1. **Gate**, `tom/speaches-gate.py`: system Python 3.14, standard library only, run hidden with `pythonw.exe` at sign-in. It listens on TOM's Tailscale address (`--bind`, else `VOXENO_BIND`, else `tailscale_ip` in `voxeno.local.json`), port 8001, only; with none of them set it logs an error and exits. On `GET /start` (called by a Claude Code `PreToolUse` hook on JERRY before each voice turn), it does three things:
   - If nothing listens on `127.0.0.1:8000`, it launches `native\.venv\Scripts\python.exe native\server.py --hosts 127.0.0.1,<tailnet IP>`.
   - It waits for `/health`, then warms up with one TTS request and a transcription of its audio.
   - It answers `{"ready": true, ...}`.

   A watcher thread checks every 60 s. The gate stops the server when two conditions hold: 15 min since the last `/start`, and the server's `/idle` reports 15 min since the last audio request. To stop, it sends `POST /shutdown`; the fallback is `taskkill` on the Python PID listening on `127.0.0.1:8000`.
2. **Speech server**, `native/server.py`: FastAPI + uvicorn on explicitly bound sockets, port 8000, on `127.0.0.1` plus the Tailscale address, never `0.0.0.0`.
   - **Models:** Whisper large-v3-turbo through faster-whisper (CTranslate2), and Kokoro-82M through kokoro-onnx (onnxruntime-gpu). Both run on CUDA 12.
   - **Endpoints:** the OpenAI audio API subset that VoiceMode uses, plus `/v1/audio/language` (is it English?), `/health`, `/idle` and `/shutdown`. `/shutdown` is accepted from `127.0.0.1` only.

Contract between the two files:
- **Ready means listening.** The server only binds its sockets after both models are loaded, so a listening port means ready.
- **Ports.** 8000 and 8001 are hard-coded on both sides.
- **Warm-up names.** The gate's warm-up uses the real model ids.
- **Quick probe.** The gate's `healthy()` first does a 0.3 s socket probe, because Windows takes about 2 s to refuse a connection to a closed local port.

Server behavior that clients depend on:
- **English only.** Speech-to-text is always English (`--stt-language en`, the default) and ignores the request's `language`, including the `language=auto` that VoiceMode sends to servers it considers local.
- **Lenient names.** Any model name is accepted. OpenAI voice names map by suffix to a Kokoro voice (`nova` → `af_nova`); unknown voices fall back to `af_heart`.
- **DLL paths first.** `server.py` and `bench.py` add the `nvidia/*` wheel `bin` folders to `PATH` and `os.add_dll_directory` before importing ctranslate2 or onnxruntime. Keep that ordering.

What VoiceMode 9.1 sends (read from its source):
- **TTS:** `audio.speech.with_streaming_response.create`, model `tts-1`, `response_format="pcm"`, voice `af_heart` as set on JERRY.
- **STT:** `audio.transcriptions.create`, an `mp3` file, model `whisper-1`, `response_format="text"`.

JERRY's settings are in `~/.voicemode/voicemode.env` on JERRY and can't be changed from here.

Since 2026-11-26, VoiceMode's start command on JERRY loads two add-ons. The sources are in `jerry/bargein/`, with live copies in JERRY's `~/.claude/hooks`; `jerry/bargein/README.md` describes them. They change what reaches the server:
- **TTS:** one PCM request per sentence or group of sentences, the first one possibly sent before VoiceMode's own request. After each user turn, a one-word TTS request ("Hm.") every 0.8 s for up to 25 s keeps TOM warm.
- **STT:** extra speculative requests while the user talks (16 kHz WAV, model `whisper-1`, `response_format=text`): one at speech start, then one every 1 s, and one at each 0.3 s pause. Most results are discarded.

So the server log shows many more requests than voice turns. Keep accepting this traffic unchanged.

## Dependency constraints

These are recorded in `native/requirements.txt`, which has the install order:
- **Python version.** The venv is Python 3.12, made with uv.
- **One CUDA version.** Everything must stay on CUDA 12. CTranslate2 4.9.1 loads `cublas64_12.dll`, and `onnxruntime-gpu` is pinned to 1.26.0, the last CUDA 12 build; 1.27 and later pull in CUDA 13.
- **Package swap.** faster-whisper and kokoro-onnx pull in the CPU-only `onnxruntime`. Uninstall it, then install `onnxruntime-gpu[cuda,cudnn]==1.26.0`.
- **PyAV.** `av` is pinned to 15.1.0, because faster-whisper 1.2.1 fails with PyAV 19.
- **Firewall path.** The process that listens is uv's base Python, `%APPDATA%\uv\python\cpython-3.12.11-windows-x86_64-none\python.exe`, not the venv launcher. The firewall rule "Speech server 8000 - allow Tailscale (native Python)" names that file. If the venv is rebuilt on another Python, rerun `tom/firewall/speaches-native-firewall.ps1` (elevated) with the new path.

Leftovers from the earlier Speaches-in-Docker setup:
- `tom/model_aliases.json`
- `tom/tests/`
- the stopped `speaches` container in Docker Desktop

## Commands

Run these in PowerShell from the repo root.

Rebuild the server venv:

```powershell
uv venv --python 3.12 native\.venv
uv pip install --python native\.venv\Scripts\python.exe -r native\requirements.txt
uv pip uninstall --python native\.venv\Scripts\python.exe onnxruntime
uv pip install --python native\.venv\Scripts\python.exe "onnxruntime-gpu[cuda,cudnn]==1.26.0"
```

Run the server on a test port. Loopback only, so there is no firewall prompt and the live port is untouched:

```powershell
native\.venv\Scripts\python.exe native\server.py --hosts 127.0.0.1 --port 8010
native\.venv\Scripts\python.exe native\test_api.py http://127.0.0.1:8010
Invoke-RestMethod -Method Post http://127.0.0.1:8010/shutdown
```

- **`test_api.py`:** one script of 23 checks covering every endpoint, voice name and audio format. It can't run a single check; it prints PASS or FAIL per check and exits 1 on any failure.
- **`native\bench.py <label>`:** times model loading and warm inference without HTTP, and writes `native\bench-<label>.json`.
- **Test copy of the gate:** `C:\Python314\python.exe tom\speaches-gate.py --bind 127.0.0.1 --port 8011 --idle-min 1 --log <scratch>\gate-test.log`. It still starts the server on port 8000, which the live gate also uses, so only do this while the live server is stopped.
- **JERRY simulation:** `native\simulate_jerry.py --gate http://<TOM's full Tailscale name>:8001 --api http://<TOM's full Tailscale name>:8000/v1` plays three voice turns the way VoiceMode does. It needs a separate venv with `openai`, `numpy` and `av==15.1.0`, not `native\.venv`. Use the full Tailscale name: on TOM the short name `tom` also resolves to TOM's LAN and other local addresses.
- **Live gate:** `http://<TOM's Tailscale name>:8001/status`, plus `/start` and `/stop`. Server edits take effect at the server's next start. Gate edits need a gate restart:

```powershell
Get-CimInstance Win32_Process -Filter "Name='pythonw.exe'" | Where-Object CommandLine -match 'speaches-gate' | ForEach-Object { Stop-Process -Id $_.ProcessId }
Start-Process "C:\Python314\pythonw.exe" -ArgumentList "`"$PWD\tom\speaches-gate.py`""
```

- **Logs:**
  - `tom/speaches-gate.log`
  - `native/server.log`
  - `native/server-console.log`, which holds the console output of the server's last start; look here if it crashed.
