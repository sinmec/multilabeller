"""Dock widgets: mini map, image list and detectors."""

from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import QObject, QRectF, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.annotations import Annotation, is_detector_source
from ..core.shapes import Polygon
from .canvas import AnnotationCanvas
from .items import COLOR_DETECTOR, COLOR_MANUAL, cosmetic_pen


class MiniMap(QWidget):
    """Whole image + annotations + the area shown in the main view.
    Click or drag to move the main view."""

    def __init__(self, canvas: AnnotationCanvas):
        super().__init__()
        self.canvas = canvas
        self._cache: QPixmap | None = None
        self.setMinimumSize(160, 120)
        canvas.view.viewChanged.connect(self.update)
        canvas.imageChanged.connect(self.invalidate)
        canvas.annotationsChanged.connect(self.invalidate)

    def invalidate(self, *_):
        self._cache = None
        self.update()

    def _geometry(self):
        img = self.canvas.image_rect()
        if img.isEmpty():
            return None, 1.0
        s = min(self.width() / img.width(), self.height() / img.height())
        w, h = img.width() * s, img.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), s

    def resizeEvent(self, event):
        self._cache = None
        super().resizeEvent(event)

    def _render_cache(self, target: QRectF, scale: float):
        pix = QPixmap(self.size())
        pix.fill(QColor(40, 40, 40))
        p = QPainter(pix)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawPixmap(target, self.canvas.thumbnail, QRectF(self.canvas.thumbnail.rect()))
        if self.canvas.contours_visible:
            p.setRenderHint(QPainter.Antialiasing)
            p.translate(target.topLeft())
            p.scale(scale, scale)
            for item in self.canvas.items.values():
                color = COLOR_DETECTOR if is_detector_source(item.annotation.source) else COLOR_MANUAL
                p.setPen(cosmetic_pen(color, 1))
                p.drawPath(item.path())
        p.end()
        self._cache = pix

    def paintEvent(self, event):
        painter = QPainter(self)
        target, scale = self._geometry()
        if target is None or self.canvas.thumbnail is None:
            painter.fillRect(self.rect(), QColor(40, 40, 40))
            return
        if self._cache is None or self._cache.size() != self.size():
            self._render_cache(target, scale)
        painter.drawPixmap(0, 0, self._cache)
        view = self.canvas.view
        visible = view.mapToScene(view.viewport().rect()).boundingRect()
        r = QRectF(
            target.left() + visible.left() * scale,
            target.top() + visible.top() * scale,
            visible.width() * scale,
            visible.height() * scale,
        )
        painter.setPen(cosmetic_pen(QColor(0, 255, 0), 1.5))
        painter.drawRect(r.intersected(QRectF(self.rect()).adjusted(0, 0, -1, -1)))

    def _center_on(self, pos):
        target, scale = self._geometry()
        if target is None:
            return
        x = (pos.x() - target.left()) / scale
        y = (pos.y() - target.top()) / scale
        self.canvas.view.centerOn(x, y)

    def mousePressEvent(self, event):
        self._center_on(event.position())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self._center_on(event.position())

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.canvas.view.zoom_by(1.25**steps)


class ImageList(QListWidget):
    def __init__(self, canvas: AnnotationCanvas, on_select):
        super().__init__()
        self.canvas = canvas
        self.on_select = on_select
        self._updating = False
        self.currentRowChanged.connect(self._row_changed)
        canvas.annotationsChanged.connect(self.update_key)
        canvas.imageChanged.connect(self.update_key)

    def populate(self):
        self._updating = True
        self.clear()
        session = self.canvas.session
        if session is not None:
            for key in session.keys:
                item = QListWidgetItem(key)
                item.setData(Qt.UserRole, key)
                self.addItem(item)
                self._set_text(item, key)
            self.setCurrentRow(session.index)
        self._updating = False

    def _set_text(self, item, key):
        n = self.canvas.session.count(key)
        item.setText(key if n is None else f"{key}   ({n})")

    def update_key(self, key):
        session = self.canvas.session
        if session is None or key not in session.keys:
            return
        row = session.keys.index(key)
        item = self.item(row)
        if item is not None:
            self._set_text(item, key)
        if key == session.current_key and self.currentRow() != row:
            self._updating = True
            self.setCurrentRow(row)
            self._updating = False

    def _row_changed(self, row):
        if not self._updating and row >= 0:
            self.on_select(row)


class _Signals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _DetectorTask(QRunnable):
    def __init__(self, detector, image):
        super().__init__()
        self.detector, self.image = detector, image
        self.signals = _Signals()

    def run(self):
        try:
            self.detector.ensure_loaded()
            self.signals.finished.emit(self.detector.detect(self.image))
        except Exception:
            self.signals.failed.emit(traceback.format_exc(limit=5))


class DetectorPanel(QWidget):
    def __init__(self, canvas: AnnotationCanvas, detectors, config: dict):
        super().__init__()
        self.canvas = canvas
        self.detectors = detectors
        self.task = None
        self.pool = QThreadPool.globalInstance()

        self.combo = QComboBox()
        for det in detectors:
            self.combo.addItem(det.name)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.visible_only = QCheckBox("Only the visible area")
        self.visible_only.setChecked(True)
        self.simplify = QDoubleSpinBox()
        self.simplify.setRange(0.0, 20.0)
        self.simplify.setSingleStep(0.25)
        self.simplify.setSuffix(" px")
        self.simplify.setValue(float(config.get("detectors", {}).get("simplify_tolerance", 1.0)))
        self.simplify.setToolTip("Douglas-Peucker tolerance applied to the results (0 = off)")
        self.run_button = QPushButton("Run detector")
        self.run_button.clicked.connect(self.run)
        self.status = QLabel()
        self.status.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Detector", self.combo)
        form.addRow("Simplify", self.simplify)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.info)
        layout.addWidget(self.visible_only)
        layout.addWidget(self.run_button)
        layout.addWidget(self.status)
        layout.addStretch(1)

        self.combo.currentIndexChanged.connect(self._update_info)
        self._update_info()

    @property
    def detector(self):
        i = self.combo.currentIndex()
        return self.detectors[i] if 0 <= i < len(self.detectors) else None

    def _update_info(self, *_):
        det = self.detector
        if det is None:
            self.info.setText("No detectors found.")
            self.run_button.setEnabled(False)
            return
        ok, reason = det.available()
        self.info.setText(det.description if ok else f"Unavailable: {reason}")
        self.run_button.setEnabled(ok and self.task is None)

    def run(self):
        det = self.detector
        if det is None or self.task is not None or self.canvas.session is None:
            return
        ok, reason = det.available()
        if not ok:
            self.canvas.message.emit(f"{det.name} unavailable: {reason}")
            return
        image = self.canvas.session.image()
        if self.visible_only.isChecked():
            x0, y0, x1, y1 = self.canvas.visible_image_rect()
        else:
            x0, y0, x1, y1 = 0, 0, image.shape[1], image.shape[0]
        if x1 - x0 < 2 or y1 - y0 < 2:
            self.canvas.message.emit("The visible area does not contain the image")
            return

        crop = np.ascontiguousarray(image[y0:y1, x0:x1])
        self.task = _DetectorTask(det, crop)
        key, name, tol = self.canvas.key, det.name, self.simplify.value()
        self.task.signals.finished.connect(
            lambda res: self._finished(res, key, name, (x0, y0), tol)
        )
        self.task.signals.failed.connect(self._failed)
        self.run_button.setEnabled(False)
        self.status.setText(f"Running {name} on {x1 - x0}x{y1 - y0} px...")
        self.canvas.message.emit(self.status.text())
        self.pool.start(self.task)

    def _done(self):
        self.task = None
        self._update_info()

    def _finished(self, results, key, name, offset, tolerance):
        self._done()
        if key != self.canvas.key:
            self.status.setText("Image changed while the detector ran; results discarded.")
            return
        new = []
        for cnt in results or []:
            pts = np.asarray(cnt, dtype=float).reshape(-1, 2) + offset
            if len(pts) < 3:
                continue
            new.append(Annotation(Polygon(pts).simplified(tolerance), f"detector:{name}"))
        self.canvas.add_annotations(new, f"{name}: {len(new)} contours")
        self.status.setText(f"{name}: {len(new)} contour(s) added.")
        self.canvas.message.emit(self.status.text())

    def _failed(self, tb):
        self._done()
        self.status.setText(f"Detector failed:\n{tb.strip().splitlines()[-1]}")
        self.canvas.message.emit("Detector failed (see the Detectors panel)")
        print(tb)
