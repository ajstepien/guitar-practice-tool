# Guitar Practice Tool

Load a song, split it into instrument stems with AI, mute the parts you want to
play yourself, add a metronome/count-in, sync it to a Guitar Pro tab, and export
a backing track WAV to play along with (e.g. in AmpliTube's 8-track player).

- Load an MP3, or paste a YouTube (or other yt-dlp supported site) link to download
  and use its audio directly.
- Split it into stems (vocals, drums, bass, guitar, piano, other) using Demucs.
- Mute whichever stems you want to play live.
- Metronome with a configurable beat count-in, following the detected tempo or a
  fixed grid.
- Load a Guitar Pro tab (.gp/.gp3/.gp4/.gp5/.gpx) alongside the song, or paste a
  Songsterr tab page link to fetch and convert it to one directly, synced and
  scrolling with playback, with a track picker for multi-instrument tabs and a
  choice of guitar tones (clean/overdriven/distortion, etc). If the tab has real
  tempo changes (e.g. a slow intro into a faster verse), loading it switches the
  metronome/count-in/export to follow the tab's own tempo map instead of one
  constant BPM -- click mode "tab" in the UI, switched to automatically.
- Export a WAV backing track, optionally starting from a specific bar.

## Download (no Python required)

Two standalone Windows builds are available on the
[Releases page](https://github.com/ajstepien/guitar-practice-tool/releases) --
pick one, extract it anywhere, and run the .exe inside:

- **CPU build** (`GuitarPracticeTool-CPU-win64.zip`) -- works on any Windows
  PC, no GPU needed. Stem separation is slow (a few minutes per song).
- **GPU build** (`GuitarPracticeTool-GPU-win64.7z`) -- for an NVIDIA GPU with
  CUDA support. Stem separation is much faster (tens of seconds per song).
  This one is a `.7z` archive (smaller download, since it bundles CUDA) --
  extract it with [7-Zip](https://www.7-zip.org/) or another tool that
  supports that format.

**The very first song you separate will be slow regardless of CPU/GPU** --
Demucs downloads its model weights (~80-300MB) from Hugging Face the first
time it's used, which can itself take a minute or two depending on your
connection. That's a one-time cost; the model is cached after that, and
every song after the first uses the real CPU/GPU speed described above.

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

### macOS

No NVIDIA GPU, so stem separation runs on CPU (slower than the Windows/CUDA
path above, but works). **This path hasn't been run on an actual Mac yet --
it's a best-effort port (cross-platform code + a Mac-specific requirements
file), not a verified one.** If something breaks, it's likely either a
missing Homebrew dependency or an environment quirk this couldn't be tested
against.

```sh
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install ffmpeg (if you don't have it already)
brew install ffmpeg

# 3. Install everything, including torch/torchaudio's plain (CPU/Apple
#    Silicon MPS) build -- no CUDA index URL needed here.
pip install -r requirements-mac.txt
```

Verify:

```sh
python -c "import torch; print(torch.__version__)"
ffmpeg -version
```

Run with `./start.sh` (CLI) or `python -m ui.app` (GUI) in place of the
`.bat` files above.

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

- `download/` — YouTube (yt-dlp) link -> MP3, and Songsterr tab link -> .gp
  (the network half; the actual conversion runs in ui/tab_view/index.html,
  which already has alphaTab loaded for tab rendering)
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

Use a CPU-only torch/torchaudio install (see above) for a CPU build, or the
CUDA one for a GPU build -- whichever is installed in the environment that
runs PyInstaller is what gets bundled. Output lands in
`dist/GuitarPracticeTool/`.

**Important:** the venv you build from can't live under a path with a comma
in it (PySide6's PyInstaller hook mis-parses the Qt plugin directory path in
that case -- `Qt plugin directory '...' does not exist!`). This repo's own
checkout path has a comma in it on the machine this was built on, so the
actual release builds were made from a venv created elsewhere, not `.venv/`
in this folder. The project source itself can still live under a comma;
only the *build tool's own* venv needs to avoid one.

## Third-party assets

The tab view bundles [alphaTab](https://www.alphatab.net/) (MPL-2.0), the
GeneralUser GS soundfont, and the Bravura music font (SIL OFL) — see
[LICENSE](LICENSE) for details.

## Known rough edges

See `PROGRESS.md` for the full development history, including some
Qt/QtWebEngine quirks tied to running from a path containing a comma.
