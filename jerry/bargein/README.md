# Voice add-ons for VoiceMode on JERRY: fluid turns and barge-in

Goal (user request, 2026-11-25): voice mode should feel like talking to a person. You can interrupt Claude by talking over it, on the laptop speakers with no headphones. Your turn ends when you are done, not after a fixed silence. Replies start quickly. Other PC sounds stay handled by muting (the user chose muting over echo-filtering them).

**Status: enabled on 2026-11-26 (night), not yet tried in a real conversation with a person.** VoiceMode's start command loads `voxeno_fluid`, which also loads `voxeno_bargein`. Until Claude Code restarts, a running session keeps the old start command.

Tested in VoiceMode's real code three ways:
- in a silent simulation (`fluid_sim.py`);
- on the real devices with the speakers muted;
- acoustically, on the laptop's speakers and mic at 30% volume, with a simulated user played from the same speakers (`fluid_live.py`, results below).

Barge-in was also tested live with the user before the fluid changes.

Acoustic run (2026-11-26 00:30, simulated user +6 dB over Claude's voice):

| Scenario | Result |
|---|---|
| quiet, nobody talks | no speech, no self-transcription |
| answer 0.4 s after Claude stops | right words, 1.2 s after the last word |
| quick "Yes." | right, 1.3 s |
| pause mid-sentence | whole sentence, 1.1 s |
| talking over a long reply | cut 1.7 s after the voice began. "Wait, stop." was lost until the recording started at the voice's onset; with that, the whole sentence (00:41 run) |
| talking over a progress update | same, and the words went back to Claude |
| going on after "Sounds good." | Claude's next message not spoken, the added words returned |

The slow cut comes from a simulated voice that is barely above Claude's echo at the mic. The user's real voice is far louder there: live, the cut came 0.25 s after they started.

## What changes in a voice turn

Measured in `fluid_sim.py` (fake speakers and mic, the real speech server on TOM). The simulated user starts answering 0.25–0.4 s after Claude stops.

| | stock VoiceMode 9.1 | with the add-ons |
|---|---|---|
| Claude's first audio after `converse` starts | 0.6–1.2 s (real device: 1.0–1.3 s) | 0.4–0.5 s (real device: 0.4 s) |
| End of your words → text back to Claude | ~3.5 s | 0.7–1.1 s |
| Answering right after Claude stops | first ~1.7 s lost (pause + chime); a quick "Yes." missed | heard in full |
| "I think we should … [1.2 s pause] … move the server" | first part lost | whole sentence, turn not cut at the pause |
| Talking over Claude | not possible | cut 0.39 s after you start, your words transcribed |
| Talking over a speak-only progress update | not possible | cut, and your words go back to Claude with the result |
| "Sounds good." … 1 s … "Can you also check the logs?" | (2 s threshold: one turn) | turn ends after "Sounds good."; the rest comes back instead of Claude's next message |

## How it works

### `voxeno_fluid.py`: timing

- **Reply audio sentence by sentence.** TOM synthesizes a whole request before sending any of it, so first audio took 0.7–1.3 s. The add-on splits PCM speech requests into sentences, at a comma for a long first sentence. The first piece is back in ~0.25 s and plays while the rest is synthesized.
  - Pieces 2 onwards are fetched in a thread of their own. VoiceMode writes audio with blocking calls on its event loop, so an async fetch only ran after piece 1 had played out. The speakers then ran dry, and the echo shifted by ~280 ms against the barge-in reference.
  - 0.3 s of silence after each sentence keeps the natural pause: ~0.46 s inside one request, ~0.15 s between separate ones.
  - It patches both `httpx` and `httpx2`. VoiceMode's own clients use `httpx`; the OpenAI SDK 3.x it uses for TTS runs on `httpx2`.
- **A warm server and connection.** From JERRY, TOM answered a 57-character sentence in 0.25 s right after other work, but 0.6–0.8 s after 4–8 s idle. That's TOM's power saving; the network stays at ~25 ms. A new connection costs another 0.15 s, and VoiceMode opens one per reply, because TOM drops idle connections after 5 s.
  - After your turn, while Claude thinks, a one-word TTS request every 0.8 s, for up to 25 s, keeps one connection open and TOM warm.
  - The first piece of Claude's next reply is requested on that connection as soon as VoiceMode's TTS step starts (prefetch), while VoiceMode still opens the speakers (~0.25 s). The prefetch is used only if VoiceMode's request then matches the previous one in everything but the text.
- **No pause, no chime before listening.** VoiceMode waited 0.5 s and played the "listening" chime before recording (~1.7 s in all), and speech in that time was lost. Listening now continues on the mic stream the barge-in add-on already has open, from the moment Claude's last echo reaches the mic. The echo canceller covers the next 0.35 s.
- **The end of your turn.** VoiceMode waited for 2 s of silence, then played the "finished" chime (~1.2 s) before it started transcribing (~0.9 s).
  - Now, after a 300 ms pause, the add-on transcribes what it has, speculatively, on TOM. If the text reads as finished, the turn ends after 600 ms of silence and the transcript is reused, so VoiceMode makes no second STT request.
  - "Reads as finished": ends with `.`, `!` or `?`. It doesn't end on a word like "and", "the", "to", "should", "um" or "I", nor on "let me think" or "hold on". Whisper puts a period after "I think we should" plus a pause too, so the last word decides.
  - A lone opener ("Hey.", "So.", "Okay.", "Wait.") and a turn of one or two words that began with a barge-in wait 1.5 s instead (`OPENER_MS`). The user's live "Hey, … what's the time?" (23:03) had a ~1 s pause after "Hey" and was cut in two at 0.6 s; it is now one turn.
  - Otherwise it waits VoiceMode's full silence threshold (`VOICEMODE_SILENCE_THRESHOLD_MS`, 2000).
  - While you talk it also transcribes once at the start and then every 1 s, results unused. That keeps TOM warm: STT took ~0.5 s busy and ~0.85 s after 2 s idle.
  - The "finished" chime plays in the background.
- **Hearing quiet voices.** A `webrtcvad` instance kept for a whole turn adapts to the room. VoiceMode's own recorder keeps one like that.
  - In the first acoustic run, such an instance never called the simulated answer speech: band RMS ~250 against a noise floor of ~11. Two turns returned "No speech detected", and a soft syllable ended another turn early.
  - Now each 30 ms frame gets a fresh VAD, plus its level against the noise floor (10th percentile of the last 5 s).
  - Speech starts on 3 frames with VAD and twice the floor. The turn stays open on frames with VAD or three times the floor.
  - In the first second the floor is capped at 15, a typical room level here: when the user answers at once, those first frames are speech, and the floor taken from them had hidden a quick "Yes.".
  - Checked on all recordings: the quiet ones stay empty, and the user's real voice from earlier tests is detected as before.
  - The barge-in detector keeps its long-lived VAD: a fresh one was no better there, and 7 of 9 frames gave false triggers (`FRESH_VAD`, checked with `replay.py`).
- **Guards.**
  - Speech starts only after 90 ms of VAD speech, not on a click.
  - Whisper's typical noise hallucinations ("Thank you.") on under 1.2 s of audio count as noise. A lone "You" always does: it came back from a silent mic in the first live test.
  - A short transcript that is exactly Claude's last words, from speech that started within 0.4 s of listening, counts as Claude's echo.
  - In those cases it keeps listening.
- **The mic stays open while Claude works** (2026-11-27; before that only for 6 s, and only after a turn that ended on a finished sentence). After every turn with speech, and after every spoken update, the add-on keeps listening for up to 15 minutes (`VOXENO_LATE_S`; 2 minutes until 2026-12-04) or until Claude's next `converse` call. This covers "Sounds good. … [1 s] … can you also check the logs?" as well as anything you add while Claude thinks or runs tools.
  - It takes one utterance after another and joins them. Each one of two or more words gets the spoken "Okay.", so you know it was heard.
  - It does not listen while the chime or the "Okay." plays, and it closes as soon as anything is spoken or a new listening step starts. Without that it heard Claude's own repeated reply (VoiceMode's "say that again") and took it for the user.
  - It ignores "All done" and "Permission needed", which JERRY's Claude Code hooks speak through the same speakers (`VOXENO_IGNORE_PHRASES`, separated by `;`).
  - Limit: other speech in the room or from the PC (a video, a call) in those 120 s is taken for the user's words. PC sound is only muted during a voice turn. `CLAUDE.md` tells Claude to say so briefly and carry on when the words clearly weren't meant for it.
  - If you go on talking (two or more words), Claude's next `converse` call doesn't speak its message. It waits until you're done and returns "Not spoken: the user went on talking… | Voice response: <your added words>".
  - Simulated: Claude replying 5 s later got the added words back at once and spoke nothing.
  - Limit: if Claude's reply starts before you resume, the reply plays. You can then only interrupt it after its first 1.2 s, and words in that window are lost. A real reply takes several seconds of thinking, so this is rare.
- **A spoken "Okay." when your turn ends** (2026-11-27). The speech side of a turn takes about a second, but Claude then thinks for several. So in place of the "finished" chime, a short word in Claude's voice says you were heard: "Okay.", "Got it." or "Alright." after a statement, "Let me see." or "One moment." after a question, never the same one twice in a row.
  - The five clips are fetched from TOM once, while Claude thinks after the first turn, so the first turn still gets the chime. They play on a callback stream, like the chimes, so the barge-in add-on doesn't take them for a reply.
  - The listener that waits for you to go on ignores the mic while the clip plays, plus 0.3 s, so the clip's echo doesn't count as your voice.
  - A turn with no speech, or one that ended without a transcript, gets the chime as before.
  - Live with the user: "Okay." after a statement and "One moment." after a question; "it sounded well". Simulated turns gave the same words and timings as before, with no false "went on talking".
- **An interruption that is nothing** (2026-11-27). A cough or "mm-hm" over Claude used to cut the reply for good. Now, if what follows the cut is no speech or only a listener's noise of up to three words ("yeah", "okay", "I see", "thank you"), the reply goes on from the sentence that was cut, at most twice per message (`VOXENO_RESUME=0`: off). No "Okay." is spoken in that case.
  - Simulated: "Yeah." 3 s into a long reply; the rest of the reply played and listening followed as usual. The pause is about 2 s: the end of that short turn plus a new speech request. Not yet tried live.
- **Claude is told what you heard.** A reply's sentences and their lengths are noted as they are fetched, and the barge-in add-on reports how many samples reached the speakers. After an interruption the result ends with `The user interrupted this message. They heard: "…" They did not hear: "…"`. The sentence that was cut counts as not heard.
- **Text is cleaned before it is spoken** (`VOXENO_CLEAN=0`: off). Fenced code becomes "The code is on screen.", a link its text or "a link", a path its file name; markdown marks, table rules and emoji are dropped, and list items and headings become sentences.
- **A longer listening limit.** `VOICEMODE_DEFAULT_LISTEN_DURATION` in `~/.voicemode/voicemode.env` is 120 s (30 s until 2026-11-27, which cut the user off mid-sentence twice that day). Backup: `voicemode.env.bak-20261127-listen`.
- **"Say that again"** is VoiceMode's own: a reply that ends in "repeat", "say that again", "pardon", "what" or "come again" (`VOICEMODE_REPEAT_PHRASES`) makes it speak the message once more. The add-on only makes sure no "Okay." is spoken first and no open listener hears the repeat.
- **A barge-in during a speak-only message** (Claude's progress updates): VoiceMode would cut the speech and return without listening. The add-on listens once more and appends "The user interrupted this message and said: …" to the result.
- Any error in the new listening code falls back to VoiceMode's own recorder.

### `voxeno_turn.py`: Silero VAD and Smart Turn (2026-11-27)

Two small neural models can take part in listening. Both run on JERRY's CPU through onnxruntime.

**Status: switched on on 2026-11-27 (evening), tested offline and in the silent simulation, not yet in a live conversation.** A running session keeps the old start command until Claude Code restarts. Without onnxruntime or the model files, `voxeno_fluid` keeps its own rules, as before.

- **Silero VAD** (v5, MIT, 2.2 MB) replaces `webrtcvad` plus the noise-floor rules in the Endpointer. A voice starts at probability 0.5 and lasts while above 0.35. 0.1 ms per 32 ms window.
- **Smart Turn v3.2** (Pipecat, BSD 2-clause, 8.7 MB) judges from the sound of the turn so far whether the speaker has finished. It is asked at each 300 ms pause, alongside the speculative transcription. 63 ms per call, so the transcript still arrives last.
  - It needs Whisper's log-mel features. They are computed in numpy; `voxeno_turn_check.py` compares them with `transformers.WhisperFeatureExtractor` (largest difference 1.4e-06).
- **Model files:** `%LOCALAPPDATA%\voxeno\models\silero_vad.onnx` (from `github.com/snakers4/silero-vad`, `src/silero_vad/data/`) and `smart-turn-v3.2-cpu.onnx` (from `huggingface.co/pipecat-ai/smart-turn-v3`). They are not in the repo.
- **The barge-in detector is unchanged.** It still uses `webrtcvad` on the echo-cancelled residual.

How the end of a turn is decided with Smart Turn (`turn_end_ms`), after the transcript is back:

| Words (rules) | Sound (Smart Turn) | Turn ends after |
|---|---|---|
| say more is coming ("...", last word "and" / "should", "let me think") | anything | the full 2 s silence |
| anything else | finished (≥ 0.5) | 600 ms |
| read as finished, one or two words | not finished | 600 ms (too little audio for the model) |
| read as finished, longer | not finished | 1200 ms (`VOXENO_DISAGREE_MS`) |
| don't read as finished | not finished | the full 2 s silence |

A lone opener ("Hey.") and a short turn after a barge-in still wait 1.5 s.

What the comparison on the recordings of 2026-11-25/26 showed (`turn_compare.py`):

| Case | Old | New |
|---|---|---|
| The user's real voice: "Hey … uh … what's the time?", "What's the time?" | found | Silero finds the same stretches, within 0.07 s |
| Claude's echo tail right after it stops (2 sessions), a click in a quiet room | taken for the start of speech | ignored |
| The "finished" chime | kept the turn open for 0.2 s (7 sessions) | ignored in 6 of 7 |
| A simulated voice no louder than Claude's echo: "Ready?" | found | missed once (probability 0.3–0.45); the "Yes." after it was found |
| "I think we should move the speech server to the desktop", no period from Whisper | wait 2 s | Smart Turn 0.97: ends at 600 ms |
| "Hey, uh..." / "Uh..." | wait | Smart Turn 0.01: wait |
| "Hey." (the user went on 1.4 s later) | wait 1.5 s | Smart Turn 0.96, so the opener rule stays |
| Synthetic "I think we should." | wait (last word) | Smart Turn 0.45–0.52, so the last-word rule stays |
| Synthetic "Yes." / "Ready? Yes." | finished | Smart Turn 0.04–0.80, so one or two words go by the rules |

Silent simulation with both on (2026-11-27): every scenario gave the same words as before, and the turn ended 0.8–1.2 s after the user's last word, as before. Silero reports silence about 0.1 s late, which the Endpointer adds back (`SILERO_LAG_MS`).

Limits: only two short recordings hold the user's real voice after Claude stopped, so the real-voice evidence is thin. Not tried acoustically (`fluid_live.py`) or in a live conversation.

How it was switched on (2026-11-27):
1. `voxeno_fluid.py` and `voxeno_turn.py` copied to `~/.claude/hooks/`. The previous live copy is `voxeno_fluid.py.bak-20261127-turn` there.
2. `--with onnxruntime` added to the `uvx` arguments of VoiceMode's start command (after `--refresh`), with `claude mcp remove` and `claude mcp add-json`. Backup: `~/.claude.json.bak-20261127-voxeno-turn`.
3. After a restart of Claude Code, the VoiceMode log line `voxeno_fluid: installed (…)` says `voice detection silero, Smart Turn on`.

To switch it off, set `VOXENO_VAD=webrtc` and `VOXENO_SMART_TURN=0` in `~/.voicemode/voicemode.env`; the start command can stay.

### `voxeno_speaker.py`: only your voice counts (2026-12-04)

Children, other people and videos near the microphone used to reach Claude as if you had said them. Now each turn is compared with a stored profile of your voice, on JERRY's CPU while TOM transcribes. Below 0.3 the turn is ignored and the microphone keeps listening.

- **Model:** WeSpeaker ResNet34-LM (`voxceleb_resnet34_LM.onnx`, 26.5 MB, CC BY 4.0, Hugging Face `Wespeaker/wespeaker-voxceleb-resnet34-LM`) in `%LOCALAPPDATA%\voxeno\models`.
- **Your profile:** 256 numbers in `%LOCALAPPDATA%\voxeno\speaker.npy`, made by `voxeno_enroll.py` from 30 s of talking. The recording isn't kept. Without the profile, everyone is listened to. Make a new one for another microphone or if it starts missing you.
- **In doubt it is you:** an answer with under 1 s of speech ("Yes.") is never rejected, and a long one only when neither its first nor its last 4 s sound like you.
- **Claude's own voice** can cut its reply too, when the echo canceller lets it through, and a short echo isn't enough speech for the voice check. So an interruption that only repeats words of the message being spoken (three or more in a row) is ignored and the reply goes on (`repeats_message`).
- **A short interruption has to sound like you** (2026-12-04, after someone else's short phrases cut Claude off): with under 1 s of speech it counts only from 0.5 s of speech and a similarity of 0.2, or when it contains "stop" or "wait", from anyone. Otherwise the reply goes on. A very short "Yes." over Claude's voice is therefore missed; answers after Claude has finished are judged as before.
- **An interruption by someone else** still cuts Claude's reply, which then goes on from the cut sentence (`VOXENO_RESUME`, at most twice per message).

Measured with `speaker_eval.py` (26 s of the user, 10 synthetic voices):

| Speech | User, lowest | Others, highest | Time |
|---|---|---|---|
| 0.6 s | 0.20 | 0.21 | |
| 1 s | 0.42 | 0.18 | 45 ms |
| 2 s | 0.57 | 0.16 | 61 ms |
| 4 s | 0.73 | 0.17 | 125 ms |

A turn over 8 s takes about 0.25 s; TOM's transcription takes 0.4–0.7 s, so the check adds no noticeable delay.

Limits:
- The user's speech was one recording in one sitting, and the others were clean synthetic voices. Real people in the room are untested.
- Someone who starts talking within about half a second of your last word ends up in your turn.
- It knows voices, not languages: for those, see the next section.

### Only English counts (2026-12-04)

TOM transcribes everything as English, so words in another language, said to someone else, came back as made-up English. While you talk, JERRY now asks TOM's `/v1/audio/language` about the last 4 s every second, in place of the keep-warm transcriptions whose results nobody used. If the turn never reached 0.5 for English, it is ignored. The answer is there before the turn ends, so this adds no waiting.

- It needs the speech server from this date on TOM. With an older one it stays off, and the log says so.
- A short turn ("Come here, please.") is checked at its end, together with the transcription. Below about 0.75 s of speech nothing is checked, because Whisper then takes some English for something else ("Stop." 0.01, "Yes." 0.13); from 0.8 s on, English scored 0.81 or more and Spanish, French and Italian 0.08 or less. Neither is the language of a turn that has any clearly English part.
- Measured with `language_eval.py` on TOM's new server (synthetic voices, 1.2 to 4 s of speech): English 0.994 or more, Spanish, French and Italian 0.016 or less. A check takes about 0.5 s from JERRY, like the transcription it replaces. Live on 2026-12-04, the user's English scored 0.97 or more and other speech in the room mostly under 0.3. One turn reached 0.26 and got past the first limit of 0.2, so it is 0.5 now (`VOXENO_ENGLISH_MIN`).
- After TOM's server is updated, reconnect VoiceMode: once it has met a server that can't tell the language, it stops asking.

### Alone or with other people (2026-12-04)

Both checks are only needed when others are around. When voice mode starts, Claude asks whether you are alone (a rule in `~/.claude/CLAUDE.md`) and creates or deletes `%LOCALAPPDATA%oxenolone`. While that file exists, everyone is listened to, in any language; the own-echo rule stays on. It is read at each check, so a change needs no restart, and it applies to every session on JERRY.

### `voxeno_bargein.py`: talking over Claude

- VoiceMode 9.1 already supports barge-in. A control-channel `skip_forward` during speech cuts playback and goes straight to listening (`streaming.py` checks `get_control_state()` per ~85 ms chunk; converse.py VM-1739). On Windows the control *socket* is unavailable, but the in-process state works.
- It wraps `sounddevice.OutputStream.write` to capture every TTS chunk as the echo reference. Chimes use callback streams, so they are not captured.
- While VoiceMode speaks, a mic stream runs through `Pipeline`:
  - a partitioned-block frequency-domain NLMS echo canceller (24 kHz, 450–4500 Hz band, 160 ms filter);
  - a detector: webrtcvad on the residual, residual > 4× noise floor and > 1.0× echo estimate, in 9 of 11 frames of 30 ms.
- On a trigger it calls `request_skip_forward()`. Listening (in `voxeno_fluid`) starts where the voice began: the earliest frame where the residual was dominated by it, across gaps of up to 0.45 s, at most 2 s back, and at least 0.4 s before the trigger. It is echo-cancelled up to 0.35 s after the playback stopped, the raw mic after that.
- Safety: it arms only after 0.7 s of speech (1.2 s until 2026-11-26), after measuring the alignment from the audio (GCC-PHAT), and while the canceller removes ≥ 6 dB. No triggers in the last 0.3 s of speech.
  - The first alignment try is after 0.6 s of reference written, ~0.3 s of it at the mic, and needs a peak ≥ 0.15. Further tries every 0.2 s, with a peak ≥ 0.1 from 1 s on.
  - On 18 recorded sessions, 0.3 s of echo gave the same offset as 0.7 s, ±3 samples in two weak-peak ones that the 0.15 threshold defers.
  - Replays with the warm filter: a voice starting 0.8–1.5 s into a reply was caught 0.2–0.6 s after it began (before: mostly missed), with no false trigger in 7 quiet sessions.
  - Acoustically at 30% volume: no false trigger in three quiet replies.
  - An early interruption needs a well-matched filter. In that acoustic run the filter, saved at 52% volume, stayed below 6 dB in the first seconds and an interruption 1 s in was missed. After a volume change, the first replies are not interruptible early until the filter re-adapts.
- Double talk: a block whose residual is > 2.5× its usual level is a burst (a voice, a knock). The filter doesn't learn from it at full strength: the error is clipped while the filter is untrained, and adaptation freezes ~190 ms once it works. The burst doesn't count in the echo-removal estimate either.
- Warm start: a trained filter is saved (when ≥ 8 dB) and loaded at start. The canceller learns only once its reference history fills all partitions (`settled`).
- One filter and latency per pair of speakers and mic (2026-11-27): `%LOCALAPPDATA%\voxeno\bargein_filter-<key>.npy` and `bargein-<key>.json`, where the key is a hash of the two default device names. A pair seen for the first time starts from the files without a key (`bargein_filter.npy`, `bargein.json`: the laptop's own speakers, saved before that date).
  - Why: on 2026-11-27 the sound went to the external monitor (MSI MP273U) instead of the laptop speakers. The laptop's filter then added echo instead of removing it: removal −13 dB at the start and still −1 dB after 18 s, so barge-in never armed. The user talked over two replies and neither was cut.
  - A warm-started filter that is below −2 dB 1.5 s into a reply is dropped for a cold one (`WRONG_ERLE`, `WRONG_AFTER`). On the monitor the cold filter reached 9 dB after 6–8 s and 14–15 dB from 10 s on. So the first reply on new speakers can only be interrupted late; the next ones start warm.
  - Live with the user on the monitor, second reply: cut 2.9 s into the speech at 15.7 dB of echo removal, words transcribed correctly ("Hey, stop talking. I'm talking now.").

## Switches (environment, or `~/.voicemode/voicemode.env`; take effect at VoiceMode's next start)

| Setting | Default | Effect |
|---|---|---|
| `VOXENO_FLUID=0` | on | all of `voxeno_fluid` off; barge-in alone, with its own listening |
| `VOXENO_BARGEIN=0` | on | no interrupting; listening then uses its own mic stream |
| `VOXENO_TTS_SPLIT=0` | on | one TTS request per reply |
| `VOXENO_KEEP_WARM=0` / `VOXENO_PREFETCH=0` | on | no keep-warm requests / no early first piece |
| `VOXENO_START_CHIME=1` | off | the "listening" chime again |
| `VOXENO_ACK=0` | on | no spoken "Okay." when your turn ends; the "finished" chime instead |
| `VOXENO_END_CHIME=sync` or `off` | `async` | "finished" chime as before (blocking) or none |
| `VOXENO_SPEC_MS`, `VOXENO_END_MS` | 300, 600 | pause before the speculative transcription; silence before a finished sentence ends the turn |
| `VOXENO_VAD=webrtc` | `silero` | voice detection by `webrtcvad` and the noise floor, as before 2026-11-27 |
| `VOXENO_SMART_TURN=0` or `only` | `1` | end of turn by the transcript rules alone, or by Smart Turn alone |
| `VOXENO_SPEAKER=0` | on | everyone is listened to, not only your voice |
| `VOXENO_SPEAKER_MIN` | 0.3 | similarity to your voice below which a turn is ignored |
| `VOXENO_ENGLISH=0` | on | speech in any language is taken for English |
| `VOXENO_ENGLISH_MIN` | 0.5 | English probability below which a turn is ignored |
| `VOXENO_DISAGREE_MS` | 1200 | silence before a turn ends when the words read as finished and the sound doesn't |
| `VOXENO_MODELS=<folder>` | `%LOCALAPPDATA%\voxeno\models` | where the model files are |
| `VOXENO_LISTEN_AFTER_BARGEIN=0` | on | an interrupted speak-only message returns without listening |
| `VOXENO_LATE_S` | 900 | seconds the mic stays open after a turn or a spoken update, while Claude works (0 = off) |
| `VOXENO_IGNORE_PHRASES` | `All done;Permission needed` | phrases the open mic ignores (spoken by Claude Code hooks) |
| `VOXENO_RESUME=0` | on | a reply cut by a cough or "mm-hm" is not resumed |
| `VOXENO_CLEAN=0` | on | text is spoken as written, markdown and paths included |
| `VOXENO_PRE_LISTEN` | 0 | seconds of VoiceMode's pause before listening (it had 0.5) |
| `VOXENO_BARGEIN_DEBUG=<folder>` | off | save each session's mic, reference and detector frames (for `replay.py`, `bargein_frames.py`) |

Log lines go to the VoiceMode server's stderr, prefixed `voxeno_fluid` / `voxeno_bargein`.

**Undo completely:** restore `~/.claude.json` from `~/.claude.json.bak-20261125-voxeno-fluid`, or set the start command back to `uvx --refresh --from voice-mode python -c "from scipy import signal; from voice_mode.mcp_launcher import main; main()"` (`claude mcp remove voicemode -s user`, then `claude mcp add-json`). Then restart Claude Code.

## Measurements behind the barge-in design

- Echo (laptop speakers → built-in mic): stable, no drift. Level −26 dB vs reference. Coherence 0.94–0.96 at 500–4000 Hz, but only 0.59 below 500 Hz, hence the band limit.
- Three bugs found on 2026-11-25 evening, all fixed:
  1. **A noise burst wrecked the filter.** One 0.25 s knock or "hm" dropped echo removal from 14 dB to ~1 dB for 6 s. Fixed by the burst rule.
  2. **The ERLE gate blocked real interruptions.** The user's own voice entered the echo-removal estimate, pulled it below 6 dB and blocked the trigger. Replay of three quiet sessions with a simulated user mixed in at 3, 6 and 9 s (raw mic RMS 500 or 1200; echo is ~150–250): before the fix, 4 of 36 caught; after it, 32 of 36, 0.2–0.65 s after onset. The 4 misses had a cold filter at 3 s.
  3. **The warm start was undone at once.** The canceller learnt with an empty history and a far too small step normalisation. Now 8–12 dB at 1–1.5 s and 15–22 dB from 2–8 s on.
  - Also fixed: a timer closed the recording 6 s after a barge-in while VoiceMode was still listening. After a trigger, the audio between the trigger and the end of playback was zeros (not echo-cancelled); it now is.
- Live with the user (before the fluid changes): trigger 0.25 s after the user started, 3.3 s into the speech, words transcribed correctly; quiet runs had no false triggers. An earlier run interrupted on the user talking to someone in the room: it reacts to any voice and can't tell who you're talking to.

## Not done / ideas

- Not yet tried in a real conversation with the fluid changes. Try: answer right after Claude stops; pause mid-sentence; talk over a long reply; say "let me think", then go on. `fluid_talk.py` scripts exactly that; its one run so far (2026-11-26) had nobody at the laptop.
- Speech in the first 0.7 s of a reply, before barge-in arms, is lost. So is an interruption the detector misses, which then leaves the listen step waiting to its maximum. A possible lever: keep the "going on" listener running into the reply's first seconds.
- End-of-turn rule on the user's real voice: four mic recordings from the 2026-11-25 live tests went through the Endpointer turn by turn (`endpoint_turns.py`). "Hello, how are you?", "Hey, are you there?" and "Yes, I think so." each ended 0.5–0.8 s after the voice stopped. Natural talk with fillers ("There's Nog, okay. Uh, we can literally play…") stayed one turn. "Hey, how are you? … I'm quite good", with a pause, stayed one turn. Not yet tried in a live conversation.
- TOM side (not deployable from JERRY):
  - make `/v1/audio/speech` stream sentence by sentence (`kokoro.create_stream`);
  - set `beam_size=1` in faster-whisper;
  - a high-performance power plan while the server runs, so TOM doesn't need keep-warm requests.
- A voice at echo level is still missed sometimes; a possible lever is a lower `K_ECHO` once echo removal is high (≥ 15 dB).

## Files here

- `voxeno_fluid.py` and `voxeno_bargein.py`: the add-ons. The live copies are in `~/.claude/hooks/`; copy them there after a change.
- `voxeno_turn.py`: Silero VAD and Smart Turn for `voxeno_fluid` (see above). Belongs in `~/.claude/hooks/` too.
- `voxeno_speaker.py`: the voice check for `voxeno_fluid` (see above). Belongs in `~/.claude/hooks/` too.
- `voxeno_enroll.py`: records you for 30 s and stores your voice profile.
- `speaker_eval.py`: how well the voice check tells you from others, on a recording of you (`voxeno_enroll.py --keep`).
- `speaker_sim.py`: silent test of listening with the voice check, with synthetic voices.
- `language_eval.py`: how sure TOM's server is that speech is English, for English and foreign synthetic voices.
- `voxeno_turn_check.py`: checks the feature code against `transformers` and times both models. Its own environment: `uvx --with onnxruntime --with transformers --with scipy python -I -u voxeno_turn_check.py [wav]`.
- `turn_compare.py`: old and new voice detection and end-of-turn decision side by side, on wav files or debug sessions.
- `fluid_sim.py`: silent end-to-end test, with `--baseline` for stock VoiceMode and `-v` for endpointer traces.
- `fluid_live.py`: the same scenarios on the real speakers and mic, with a simulated user played from the speakers (`--user-gain=`). It makes sound, and it retrains the saved echo filter at whatever volume it runs, so back up `%LOCALAPPDATA%\voxeno` first.
- `endpoint_replay.py`: a debug session's mic audio through the Endpointer in real time, printing its trace.
- `endpoint_turns.py`: a WAV recording cut into turns by the Endpointer, one after another, with how each turn ended and its transcript.
- `fluid_talk.py`: a live 8-turn conversation with a person, in VoiceMode's real `converse` code with the add-ons. Prints what was heard, how long after your last sound each turn ended, and whether you interrupted. Stops if nobody answers the first turn.
- `vm_bargein_test.py`: real devices; `quiet`, `interrupt` with a simulated user, `live` with a person.
- `replay.py`: debug sessions through `Pipeline`, with a simulated user mixed in.
- `bargein_frames.py`: print a debug session's detector frames.
- `voxeno_aec.py`, `aec_*.py`: the 16 kHz prototype and offline evaluation.

All of them need VoiceMode's environment: `uvx --from voice-mode python -I -u <script>`. Add `--with onnxruntime` after `uvx` to run them with Silero VAD and Smart Turn; without it they use the old detectors.
