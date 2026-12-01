# Guitar Practice Tool

Load a song, split it into instrument stems with AI, mute the parts you want to
play yourself, add a metronome/count-in, sync it to a Guitar Pro tab, and export
a backing track WAV to play along with (e.g. in AmpliTube's 8-track player).

- Load an MP3.
- Split it into stems (vocals, drums, bass, guitar, piano, other) using Demucs.
- Mute whichever stems you want to play live.
- Metronome with a configurable beat count-in, following the detected tempo or a
  fixed grid.
- Load a Guitar Pro tab (.gp/.gp3/.gp4/.gp5/.gpx) alongside the song, synced and
  scrolling with playback, with a track picker for multi-instrument tabs and a
  choice of guitar tones (clean/overdriven/distortion, etc).
- Export a WAV backing track, optionally starting from a specific bar.

## Download (no Python required)

A standalone Windows build is available on the
[Releases page](https://github.com/ajstepien/guitar-practice-tool/releases) --
download `GuitarPracticeTool-CPU-win64.zip`, extract it anywhere, and run
`GuitarPracticeTool.exe`. This is a CPU-only build (no GPU/CUDA needed), so
stem separation is much slower than the GPU setup below -- expect a few
minutes per song rather than tens of seconds.

## Setup

Requires **Python 3.10 or 3.11**, **ffmpeg**, and (recommended) an NVIDIA GPU
with CUDA for fast stem separation — it also runs on CPU, just much slower.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install ffmpeg (if you don't have it already)
winget install --id Gyan.FFmpeg -e

# 3. Install PyTorch matching your hardware, THEN the rest of requirements.txt
#    GPU (CUDA 12.1):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
#    CPU only:
#    pip install torch torchaudio

pip install -r requirements.txt
```

Verify:

```powershell
python -c "import torch; print(torch.cuda.is_available())"   # True if GPU install worked
ffmpeg -version
```

## Usage

### GUI (recommended)

```powershell
start_ui.bat
```

Load an MP3, optionally load a matching Guitar Pro tab, mute stems, set up the
metronome/count-in, and export.

### CLI

```powershell
start.bat          # activates the venv and shows command help
```

Main commands (see `python cli.py <command> --help` for full options):

```powershell
python cli.py separate <song.mp3>
python cli.py mix <song.mp3> --mute vocals,piano
python cli.py beats <song.mp3> --bpm 120 --offset 0.5
python cli.py export <song.mp3> --mute vocals --count-in 4 --start-bar 9
```

Separated stems are cached under `cache/` by file hash, so a song is never
re-separated. Exports land in `output/`.

## Tests

```powershell
pytest -q
```

## Project layout

- `separation/` — Demucs stem separation + caching
- `beats/` — BPM/beat detection, metronome, count-in
- `mixer/` — stem muting/summing, WAV export
- `guitar_split/` — lead/rhythm guitar split (experimental)
- `ui/` — PySide6 desktop GUI, including the tab-view (alphaTab) web widget
- `cli.py` — command-line entry point

## Building the standalone .exe yourself

```powershell
pip install pyinstaller
pyinstaller --name GuitarPracticeTool --onedir --noconsole --noupx --add-data "ui/tab_view;ui/tab_view" launch_gui.py
```

The build needs a **CPU-only** torch/torchaudio install (see above) in
whichever environment runs PyInstaller, or the result will try to pull in
CUDA. Output lands in `dist/GuitarPracticeTool/`.

## Third-party assets

The tab view bundles [alphaTab](https://www.alphatab.net/) (MPL-2.0), the
GeneralUser GS soundfont, and the Bravura music font (SIL OFL) — see
[LICENSE](LICENSE) for details.

## Known rough edges

See `PROGRESS.md` for the full development history, including some
Qt/QtWebEngine quirks tied to running from a path containing a comma.
