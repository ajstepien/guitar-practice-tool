"""YouTube link -> local MP3, via yt-dlp's own Python API (no subprocess) --
lets the UI's "Load from YouTube..." button turn a pasted link straight into
a song file, instead of the user finding and downloading an MP3 by hand first.
"""

from __future__ import annotations

from pathlib import Path

import yt_dlp

DEFAULT_DOWNLOAD_DIR = Path(__file__).parent.parent / "downloads"


def download_youtube_audio(url: str, out_dir: Path = DEFAULT_DOWNLOAD_DIR) -> Path:
    """Downloads `url`'s best available audio and extracts it to an MP3 in
    `out_dir`, returning the resulting file's path.

    Needs ffmpeg on PATH for yt-dlp's own FFmpegExtractAudio postprocessor --
    already a project prerequisite (see CLAUDE.md's setup steps), so nothing
    extra to install there. Raises yt_dlp.utils.DownloadError (a plain
    Exception) on a bad/unreachable link, which the caller's Worker already
    turns into an error dialog -- no special-casing needed here.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(title)s.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
        # A link to a single video that also happens to sit inside a
        # playlist/mix/radio (common for YouTube URLs with a `list=`
        # parameter) would otherwise download the *whole* playlist --
        # restrict to just the one video the user actually pasted.
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if "entries" in info:  # some URL shapes still come back playlist-shaped
            info = info["entries"][0]
        filename = ydl.prepare_filename(info)

    mp3_path = Path(filename).with_suffix(".mp3")
    if not mp3_path.exists():
        raise RuntimeError(
            f"yt-dlp finished but {mp3_path.name} wasn't created -- the audio "
            "postprocessor may have failed (check that ffmpeg is on PATH)."
        )
    return mp3_path
