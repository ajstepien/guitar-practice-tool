# Guitar Practice Tool — Spec

## Goal

A tool to help me practice guitar along with real songs:

1. Load an MP3.
2. Split it into instrument stems with AI (vocals, drums, bass, guitar, piano, other).
3. Mute the parts I want to play myself (eventually including lead vs. rhythm guitar).
4. Add a metronome with a 4–8 beat count-in.
5. Export a WAV backing track to load into AmpliTube 5's built-in 8-track player and play along to.

I'm a Business Analytics student, comfortable with Python basics but not an audio
programmer — explain audio-specific decisions briefly when you make them.

## My machine

- OS: Windows 10 Home (build 19045)
- GPU: NVIDIA GeForce RTX 3070, 8 GB VRAM, driver 617.42
- Python: **not installed** — only the Microsoft Store alias stub is on PATH. Needs a
  real Python install (3.10 or 3.11 recommended for best PyTorch/Demucs wheel support).
- ffmpeg: **not installed**
- conda: not installed (plain venv is fine)

### Setup steps (do one at a time, ask before each install/large download)

1. Install Python (3.10 or 3.11) — confirm which, then install.
2. Create a project venv, activate it.
3. Install ffmpeg (confirm method — e.g. winget or manual zip + PATH) and verify `ffmpeg -version` runs from a fresh terminal.
4. Install PyTorch with CUDA support matching driver 617.42 (not the CPU-only build).
5. Verify and report:
   - `torch.cuda.is_available()` is `True`
   - printed GPU name (expect "NVIDIA GeForce RTX 3070")
   - `ffmpeg` runs from the terminal
6. If the CPU-only PyTorch build gets installed by accident, fix it before continuing.

Do not move on to Phase 1 build steps until both checks above pass.

## Phases

- **Phase 1 (current)**: CLI pipeline — separation, mixing, beat detection, metronome/count-in, bar-start export.
- **Phase 2**: UI. Do not start until I say so.
- **Phase 3**: Lead vs. rhythm guitar split. Do not start until I say so.
- **Phase 4**: VST3 plugin. Do not start until I say so.

## Phase 1 — build order

Verify each step (per Checkpoints below) before moving to the next.

**a. Separation**
`separate <song>` produces 6 stems (vocals, drums, bass, guitar, piano, other) as WAV,
cached by file hash so a song is never separated twice. Confirm it ran on the GPU and
report how long it took.

**b. Mixing**
`mix <song> --mute <stems>` sums the remaining stems and exports a 24-bit WAV. Check
that summing all stems gets close to the original and report the difference.

**c. Beat detection**
Detect BPM and beat positions from the drums stem. Print the detected BPM, first
downbeat time, and a confidence warning if the tempo seems to drift. Allow manual
overrides for BPM, offset, and time signature.

**d. Metronome and count-in**
Add an accented click track and a 4–8 beat count-in (my choice per export), with
"follow detected beats" and "fixed grid" modes. The song's first downbeat must land
exactly one beat after the last count-in click.

**e. Bar-start export**
`--start-bar N` option to export from a specific bar with the count-in before it.

## Testing

Build a synthetic test: generate a short audio file with clicks at a known BPM, run
beat detection and count-in on it, and verify timing is within ±10 ms. Keep these
tests so we can rerun them later.

## Checkpoints

After each of steps a–e, stop and give me:
- the exact command to try it on a 30-second clip
- what I should hear
- what's still rough

Then wait for me to confirm before continuing.

## General rules

- Use PowerShell commands and Windows paths.
- Keep modules separate: `separation/`, `beats/`, `mixer/`, and later `ui/`.
- Make a `start.bat` that activates the venv and shows usage help.
- If something in this spec turns out to be wrong, or there's a better option (a
  better model, library, or approach), say so and explain the tradeoff instead of
  silently changing course.
- Keep a short `PROGRESS.md` noting what's done, what's next, and any decisions made,
  so work can resume later in a new session.
- Don't start Phase 2 (UI), Phase 3 (lead/rhythm split), or Phase 4 (VST3) until told to.
