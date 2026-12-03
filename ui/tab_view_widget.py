"""Qt widget embedding the alphaTab web view and driving its External Media
sync from our own QMediaPlayer position -- see ui/tab_view/index.html.
"""

import json
import time
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView

from ui.tab_server import TabServer
from ui.theme import current_theme_name, is_dark_theme

BEAT_TIMES_POLL_INTERVAL_MS = 200
BEAT_TIMES_POLL_TIMEOUT_MS = 8000


class TabSyncView(QWebEngineView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._server = TabServer()
        self.setUrl(QUrl(f"http://127.0.0.1:{self._server.port}/index.html"))
        # index.html defaults to dark mode on its own (matching the app's
        # own DEFAULT_THEME), but setUrl()/load() is async -- calling
        # set_dark_mode() right after construction, before this page has
        # actually finished loading, would silently do nothing (window.
        # setDarkMode doesn't exist yet). loadFinished fires once the page
        # (and its script) is ready, so this is what actually keeps a
        # non-default starting theme in sync, not just a theme switched to
        # after the app is already up.
        self.loadFinished.connect(self._on_load_finished)
        # QtWebEngine defaults to requiring a real user gesture (a click
        # Chromium itself sees) before letting a page's Web Audio actually
        # produce sound -- our Play button is a native Qt widget, not an
        # in-page element, so calling api.play() via runJavaScript never
        # counts as one. Confirmed live: tab-audio (MIDI synth) mode's
        # api.playerState stayed stuck at "playing" with timePosition frozen
        # at 0 until this was turned off (external-media mode never hit
        # this, since Python's own audio -- not this page's Web Audio --
        # does the actual playing there).
        self.settings().setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
        self._beat_times_poll_timer: QTimer | None = None
        self._beat_times_poll_elapsed_ms = 0
        self._beat_times_callback = None

    def load_tab_file(self, path: Path):
        self._server.set_gp_path(path)
        cache_bust = int(time.time() * 1000)
        self.page().runJavaScript(f"window.loadGpUrl('/gp-file?t={cache_bust}');")

    def set_sync_offset_ms(self, offset_ms: float):
        self.page().runJavaScript(f"window.setSyncOffsetMs({offset_ms});")

    def select_track(self, index: int):
        """Switches which single instrument track is rendered/played -- a GP
        file routinely transcribes every instrument as its own track (e.g.
        both guitars, bass, drums), but alphaTab only ever shows/plays
        whichever one `renderTracks` was last given, defaulting to just the
        first. See ui/tab_view/index.html::selectTrack.
        """
        self.page().runJavaScript(f"window.selectTrack({index});")

    def update_position_ms(self, position_ms: float):
        self.page().runJavaScript(f"window.updateFromAudioMs({position_ms});")

    def set_playing(self, playing: bool):
        self.page().runJavaScript(f"window.setPlaying({'true' if playing else 'false'});")

    def _on_load_finished(self, ok: bool):
        if ok:
            self.set_dark_mode(is_dark_theme(current_theme_name()))

    def set_dark_mode(self, is_dark: bool):
        """Keeps this separate web page's colors in sync with the app's own
        Theme setting -- Qt's stylesheet can't reach into it. See
        ui/tab_view/index.html::setDarkMode.
        """
        self.page().runJavaScript(f"window.setDarkMode({'true' if is_dark else 'false'});")

    def set_tab_audio_mode(self, enabled: bool):
        """Switches between the real song audio (Python drives timing, this
        view just visualizes it) and alphaTab's own built-in synthesizer
        playing the tab's notated pitches against a bundled soundfont
        (alphaTab drives its own timing; see tabAudioPlay/Pause/Stop and
        get_tab_audio_position_ms below). See index.html's
        window.setTabAudioMode for why this rebuilds the whole alphaTab
        instance rather than just flipping a setting.
        """
        self.page().runJavaScript(f"window.setTabAudioMode({'true' if enabled else 'false'});")

    def tab_audio_play(self):
        self.page().runJavaScript("window.tabAudioPlay();")

    def tab_audio_pause(self):
        self.page().runJavaScript("window.tabAudioPause();")

    def tab_audio_stop(self):
        self.page().runJavaScript("window.tabAudioStop();")

    def get_tab_audio_position_ms(self, callback):
        self.page().runJavaScript("window.getTabAudioPositionMs();", callback)

    def get_tab_audio_duration_ms(self, callback):
        self.page().runJavaScript("window.getTabAudioDurationMs();", callback)

    def convert_songsterr_to_gp7(self, payload: dict, callback):
        """Builds a Guitar Pro score from Songsterr's own revision JSON
        (fetched over the network by download/songsterr.py) and exports it
        as GP7 bytes, base64-encoded -- entirely inside this page, since the
        actual conversion needs alphaTab's own Score/Beat/Note model and its
        Gp7Exporter, both already loaded here for tab rendering, with no
        Python equivalent. See index.html's window.convertSongsterrToGp7.
        Calls back with a JSON string: `{"base64": "..."}` on success,
        `{"error": "..."}` on failure.
        """
        payload_json = json.dumps(payload)
        self.page().runJavaScript(f"window.convertSongsterrToGp7({json.dumps(payload_json)});", callback)

    def get_tab_audio_finished(self, callback):
        """One-shot: calls back with True at most once per tabAudioPlay(),
        the moment alphaTab's own playerFinished has fired -- see
        ui/tab_view/index.html's tabAudioFinished for why this, not a
        position/duration comparison, is what ui/app.py's
        _on_tab_audio_finished acts on.
        """
        self.page().runJavaScript("window.getTabAudioFinished();", callback)

    def set_tab_audio_volume(self, volume: float):
        self.page().runJavaScript(f"window.setTabAudioVolume({volume});")

    def set_playback_speed(self, speed: float):
        """`speed` is whatever was baked into the currently-playing rendered
        file via mixer.stretch.time_stretch (1.0 = unchanged) -- lets the JS
        side convert a real playback position back into the tab's own
        (unstretched) timeline. See mixer/stretch.py's module docstring.
        """
        self.page().runJavaScript(f"window.setPlaybackSpeed({speed});")

    def compute_tab_metronome_data(self, callback):
        """Calls back with `{"beats": [[ms, is_downbeat], ...], "firstTempo":
        bpm}` (tab's own timeline) once alphaTab's tick cache is ready, or
        `None` if it never becomes ready within the timeout.

        `QWebEnginePage.runJavaScript` does NOT await a returned JS Promise,
        nor does it reliably convert a returned JS array/object to Python
        (both confirmed empirically), so this polls a plain JS function
        that returns a JSON *string* on a timer, instead of relying on the
        page to resolve a Promise or hand back a structured value directly.
        """
        if self._beat_times_poll_timer is not None:
            self._beat_times_poll_timer.stop()
        self._beat_times_callback = callback
        self._beat_times_poll_elapsed_ms = 0
        self._beat_times_poll_timer = QTimer(self)
        self._beat_times_poll_timer.setInterval(BEAT_TIMES_POLL_INTERVAL_MS)
        self._beat_times_poll_timer.timeout.connect(self._poll_tab_metronome_data)
        self._beat_times_poll_timer.start()

    def _poll_tab_metronome_data(self):
        self.page().runJavaScript("window.getTabMetronomeDataIfReady();", self._on_poll_result)

    def _on_poll_result(self, result):
        if result == "NOT_READY" or not isinstance(result, str):
            pass  # keep polling
        elif result.startswith("ERROR:"):
            print(f"[tab_sync] JS error computing tab metronome data: {result}")
            self._beat_times_poll_timer.stop()
            self._beat_times_callback(None)
            return
        else:
            try:
                data = json.loads(result)
            except (ValueError, TypeError):
                data = None
            self._beat_times_poll_timer.stop()
            self._beat_times_callback(data)
            return

        self._beat_times_poll_elapsed_ms += BEAT_TIMES_POLL_INTERVAL_MS
        if self._beat_times_poll_elapsed_ms >= BEAT_TIMES_POLL_TIMEOUT_MS:
            self._beat_times_poll_timer.stop()
            self._beat_times_callback(None)

    def get_pending_seek_request_ms(self, callback):
        """Calls back with a tab-time ms float, or None, from a click on a
        note (alphaTab's built-in click-to-seek -- see index.html's
        `handler.seekTo`). One-shot: the JS side clears it after returning
        it, so this never re-delivers the same click twice.
        """
        self.page().runJavaScript(
            "window.getPendingSeekRequestGpMs();",
            lambda result: callback(json.loads(result) if isinstance(result, str) else None),
        )

    def get_pending_loop_range_ms(self, callback):
        """Calls back with `{"startGpMs": ms, "endGpMs": ms}` (tab-time), or
        None, from a click-and-drag selection on the tab (alphaTab's built-in
        `enablePlaybackRangeSelection` -- see index.html's
        `playbackRangeChanged` listener). One-shot, same reasoning as above.
        """
        self.page().runJavaScript(
            "window.getPendingLoopRangeGpMs();",
            lambda result: callback(json.loads(result) if isinstance(result, str) else None),
        )

    def shutdown(self):
        self._server.shutdown()
