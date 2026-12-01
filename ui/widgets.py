"""Small custom Qt widgets not provided by PySide6.

Currently just ToggleSwitch, a modern on/off switch used in place of
QCheckBox wherever a control represents a plain binary choice (mute a stem,
turn on splitting, turn on looping) rather than a form checkbox. It
subclasses QAbstractButton -- the same base class QCheckBox itself extends --
so it's a drop-in replacement for every QCheckBox API this project actually
uses (isChecked/setChecked/toggled/setEnabled/setToolTip/text): swapping the
constructor call is enough, no call-site logic needs to change.
"""

from PySide6.QtCore import QEasingCurve, QEvent, QPropertyAnimation, QRectF, QSize, Qt, Property
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QAbstractButton, QSizePolicy

from ui.theme import current_palette

_TRACK_W = 38
_TRACK_H = 20
_THUMB_MARGIN = 2
_TEXT_GAP = 8


class ToggleSwitch(QAbstractButton):
    """A pill-shaped switch with a sliding thumb, with an optional label."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setText(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._thumb_x = float(_THUMB_MARGIN)
        self._anim = QPropertyAnimation(self, b"thumbX", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate_to_state)

    def _get_thumb_x(self) -> float:
        return self._thumb_x

    def _set_thumb_x(self, value: float):
        self._thumb_x = value
        self.update()

    thumbX = Property(float, _get_thumb_x, _set_thumb_x)

    def changeEvent(self, event):
        super().changeEvent(event)
        # Qt sends this to every descendant whenever an ancestor's
        # setStyleSheet() changes -- even though this widget paints itself
        # by hand instead of through QSS, so it still needs telling to
        # repaint with the new theme's colors (read live via
        # ui.theme.current_palette() in paintEvent below).
        if event.type() == QEvent.Type.StyleChange:
            self.update()

    def _animate_to_state(self, checked: bool):
        end = float(_TRACK_W - _TRACK_H + _THUMB_MARGIN) if checked else float(_THUMB_MARGIN)
        self._anim.stop()
        self._anim.setStartValue(self._thumb_x)
        self._anim.setEndValue(end)
        self._anim.start()

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
        extra = (_TEXT_GAP + text_w) if self.text() else 0
        return QSize(_TRACK_W + extra, max(_TRACK_H, fm.height()) + 4)

    def paintEvent(self, _event):
        palette = current_palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        track_rect = QRectF(0, (self.height() - _TRACK_H) / 2, _TRACK_W, _TRACK_H)
        checked = self.isChecked()
        hovered = self.underMouse() and self.isEnabled()

        if not self.isEnabled():
            track_color = QColor(palette["border"])
        elif checked:
            track_color = QColor(palette["accent_hover"] if hovered else palette["accent"])
        else:
            track_color = QColor(palette["neutral"] if hovered else palette["border"])

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(track_rect, _TRACK_H / 2, _TRACK_H / 2)

        thumb_d = _TRACK_H - 2 * _THUMB_MARGIN
        thumb_rect = QRectF(self._thumb_x, track_rect.top() + _THUMB_MARGIN, thumb_d, thumb_d)
        painter.setBrush(QColor("#ffffff") if (checked or not self.isEnabled()) else QColor(palette["text"]))
        painter.drawEllipse(thumb_rect)

        if self.text():
            painter.setPen(QColor(palette["text"] if self.isEnabled() else palette["text_muted"]))
            text_rect = QRectF(_TRACK_W + _TEXT_GAP, 0, self.width() - _TRACK_W - _TEXT_GAP, self.height())
            painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
