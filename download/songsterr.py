"""Songsterr tab link -> fetched tab data, via the same embedded-page-state
+ CDN endpoints a browser bookmarklet (github.com/Metaphysics0/songsterr-
downloader, MIT) uses -- no login, no Songsterr API key, same requests a
browser makes just opening the tab page. Only the network half of the
pipeline: see ui/tab_view/index.html's window.convertSongsterrToGp7 for the
other half (building an alphaTab score and exporting it as a .gp file),
which has to run in the WebEngine page where alphaTab is already loaded --
Python has no equivalent of alphaTab's model/exporter to do that itself.
"""

from __future__ import annotations

import json
import re
from typing import Any

import requests

CDN_BASE_URL = "https://dqsljvtekg760.cloudfront.net"
CDN_BASE_URL_2 = "https://d3d3l6a6rcgkaf.cloudfront.net"
REQUEST_TIMEOUT_SEC = 15
# Songsterr has been reported to reject requests from some non-browser
# clients -- a normal desktop-browser UA plus an otherwise plain GET (the
# same request opening the link in a browser makes) is the least conspicuous
# option available without an actual browser.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_STATE_SCRIPT_RE = re.compile(r'<script[^>]*\bid="state"[^>]*>(.*?)</script>', re.DOTALL)
_SONG_ID_RE = re.compile(r"-s(\d+)")


class SongsterrError(Exception):
    """Any failure fetching or parsing a Songsterr tab -- the caller's Worker
    already turns this into an error dialog, same as yt-dlp's DownloadError.
    """


def _extract_song_id(url: str) -> int:
    # Songsterr's own tab URLs end in "-s<digits>" (e.g. ".../tab-s123456");
    # the last match wins in case an earlier path segment coincidentally
    # matches too.
    matches = _SONG_ID_RE.findall(url)
    if not matches:
        raise SongsterrError(
            "That doesn't look like a Songsterr tab link -- open the specific "
            "song's tab page (not songsterr.com's home or search page) and "
            "copy that page's URL."
        )
    return int(matches[-1])


def _extract_current_meta(html: str, expected_song_id: int) -> dict[str, Any]:
    match = _STATE_SCRIPT_RE.search(html)
    if not match:
        raise SongsterrError(
            "Couldn't find Songsterr's embedded tab data on that page -- "
            "either it's not a tab page, or Songsterr changed its page format."
        )
    try:
        state = json.loads(match.group(1))
    except ValueError as exc:
        raise SongsterrError(f"Songsterr's embedded tab data wasn't valid JSON: {exc}") from exc
    current = (state.get("meta") or {}).get("current")
    if not current:
        raise SongsterrError("Songsterr's embedded tab data had no current song in it.")
    if current.get("songId") != expected_song_id:
        raise SongsterrError(
            "Songsterr's embedded tab data didn't match the song in the link. "
            "Try opening the link in a real browser once, then paste its URL again."
        )
    return current


def fetch_songsterr_meta(url: str) -> dict[str, Any]:
    """GETs the tab page itself and pulls out the same `meta.current` object
    a browser bookmarklet would read from the page's `<script id="state">` --
    songId, revisionId, image (a CDN path component), title, artist, and
    each track's partId/instrumentId/title/name/tuning/isDrums.
    """
    song_id = _extract_song_id(url)
    try:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SEC)
        if response.status_code == 429:
            # Observed even from the upstream bookmarklet project's own
            # server -- Songsterr appears to rate-limit by IP reputation
            # rather than anything in the request itself, so this is a
            # "your network, right now" problem, not a broken link.
            raise SongsterrError(
                "Songsterr is rate-limiting this connection (HTTP 429). Try "
                "opening the tab link in a browser first, wait a bit, or try "
                "again from a different network."
            )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise SongsterrError(f"Couldn't reach that Songsterr page: {exc}") from exc
    return _extract_current_meta(response.text, song_id)


def _fetch_part_revisions_from(meta: dict[str, Any], cdn_base_url: str) -> tuple[list[dict], list[dict]]:
    """Returns (revisions, failures). A failure's "status" means the CDN
    answered and rejected us (worth trying the other CDN host for); "error"
    means we never got an answer at all (a different host would likely just
    repeat that).
    """
    tracks = sorted(
        (t for t in meta.get("tracks", []) if isinstance(t.get("partId"), int)),
        key=lambda t: t["partId"],
    )
    revisions: list[dict] = []
    failures: list[dict] = []
    for track in tracks:
        part_url = f"{cdn_base_url}/{meta['songId']}/{meta['revisionId']}/{meta['image']}/{track['partId']}.json"
        try:
            response = requests.get(part_url, timeout=REQUEST_TIMEOUT_SEC)
            if not response.ok:
                failures.append({"partId": track["partId"], "kind": "status", "status": response.status_code})
                continue
            revisions.append({"trackMeta": track, "revision": response.json()})
        except requests.RequestException:
            failures.append({"partId": track["partId"], "kind": "error"})
    return revisions, failures


def fetch_all_part_revisions(meta: dict[str, Any]) -> list[dict]:
    """Fetches every track's note/rhythm data. Retries on the fallback CDN
    host only if the primary host answered (and rejected) every part --
    a part that got no answer at all would most likely just time out again.
    """
    revisions, failures = _fetch_part_revisions_from(meta, CDN_BASE_URL)
    if not revisions and failures and all(f["kind"] == "status" for f in failures):
        revisions, _ = _fetch_part_revisions_from(meta, CDN_BASE_URL_2)
    if not revisions:
        raise SongsterrError(
            "Couldn't fetch this tab's note data from Songsterr's CDN -- it "
            "may be a Songsterr Plus-only arrangement, or Songsterr changed "
            "how it serves this."
        )
    return revisions


def fetch_songsterr_tab(url: str) -> dict[str, Any]:
    """Full network-only half of the pipeline. The result is JSON-
    serializable as-is and gets handed to window.convertSongsterrToGp7 (see
    ui/tab_view/index.html) to actually build the score and export the .gp
    file.
    """
    meta = fetch_songsterr_meta(url)
    revisions = fetch_all_part_revisions(meta)
    return {"meta": meta, "revisions": revisions}
