"""Claude Code Stop hook on JERRY (voxeno project): speak a one-sentence summary when a session finishes a task.

Reads the hook input (JSON on stdin) for transcript_path, finds the turn that just ended, and takes its summary:
the first sentence of the desktop app's wrap-up recap if the turn has one, otherwise the first sentence of
Claude's last written reply. Turns that already talked through VoiceMode (mcp__voicemode__converse) are skipped,
because the voice conversation covered them.

Voice: Kokoro on TOM when TOM's speech server is already running (it never wakes TOM's GPU just for this),
otherwise Windows' built-in speech. Always exits 0, so it can never block a session from stopping.
Usage (as a hook): C:\\Python314\\python.exe -I voxeno_speak_summary.py      Test: ... --say "text"
"""
import json, os, re, socket, subprocess, sys, tempfile, urllib.request

TOM, API_PORT = os.environ.get("VOXENO_HOST", "tom"), 8000
MAX_CHARS = 220


def turn_entries(path):
    """Entries after the last real user prompt (not tool results, not meta)."""
    entries = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
    start = 0
    for i, e in enumerate(entries):
        if e.get("type") != "user" or e.get("isMeta"):
            continue
        c = (e.get("message") or {}).get("content")
        if isinstance(c, str) or (isinstance(c, list) and any(x.get("type") == "text" for x in c)):
            start = i + 1
    return entries[start:]


def summary(path):
    turn = turn_entries(path)
    recap, last_text = None, None
    for e in turn:
        if e.get("type") != "assistant":
            continue
        for x in (e.get("message") or {}).get("content") or []:
            if x.get("type") == "tool_use":
                name = x.get("name", "")
                if name == "mcp__voicemode__converse":
                    return None                      # voice mode already talked this turn
                if name.endswith("__wrap_up") and (x.get("input") or {}).get("recap"):
                    recap = x["input"]["recap"]
            elif x.get("type") == "text" and x.get("text", "").strip():
                last_text = x["text"]
    text = recap or last_text
    if not text:
        return "All done."
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)            # links -> their text
    text = re.sub(r"[`*_#>|]", "", text)
    # first real line only: a list or table after it is not read out
    line = next((l.strip() for l in text.splitlines() if l.strip() and not re.fullmatch(r"[-=:\s]+", l.strip())), "")
    line = re.sub(r"^[-+\d.)\s]+", "", line)                          # leading bullet or number
    m = re.match(r"(.+?[.!?])(\s|$)", line)
    sentence = m.group(1) if m else line.rstrip(":;, ") + "."
    if len(sentence) > MAX_CHARS:                                     # cut at a word, not mid-word
        sentence = sentence[:MAX_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return sentence if sentence.strip(". ") else "All done."


def tom_up():
    try:
        with socket.create_connection((TOM, API_PORT), timeout=0.5):
            return True
    except OSError:
        return False


def speak(text):
    if tom_up():
        try:
            req = urllib.request.Request(f"http://{TOM}:{API_PORT}/v1/audio/speech", method="POST",
                                         data=json.dumps({"model": "tts-1", "voice": "af_heart", "input": text,
                                                          "response_format": "wav"}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                wav = r.read()
            fd, path = tempfile.mkstemp(suffix=".wav"); os.write(fd, wav); os.close(fd)
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME)
            os.remove(path)
            return "kokoro"
        except Exception:
            pass
    safe = text.replace("'", "''")
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"],
                   capture_output=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return "windows"


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--say":
        print(speak(sys.argv[2])); return
    try:
        data = json.load(sys.stdin)
        path = data.get("transcript_path")
        text = summary(path) if path and os.path.exists(path) else "All done."
        if text:
            if len(sys.argv) > 1 and sys.argv[1] == "--dry-run":
                print(text); return
            speak(text)
    except Exception:
        pass


if __name__ == "__main__":
    main()
    sys.exit(0)
