"""PyInstaller entry point -- lives at the project root so the bundled app's
import path includes `beats`/`mixer`/`separation`/`ui` as top-level packages,
the same way `python -m ui.app` does when run from this directory.
"""
import os
import sys

# A --noconsole/--windowed PyInstaller build has no console attached, so
# sys.stdout/stderr are None rather than a real stream -- anything that
# prints or logs (tqdm progress bars, demucs' own download/separation
# progress, warnings, etc.) then crashes with "'NoneType' object has no
# attribute 'write'" the moment it tries to. Confirmed live: this is
# exactly what broke loading an MP3 (triggers Demucs model download +
# Separator(progress=True), both of which write to stdout). Redirecting to
# a null sink before any other import avoids it everywhere at once, rather
# than hunting down each individual print/log call.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from ui.app import main

if __name__ == "__main__":
    main()
