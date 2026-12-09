from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from Modelo.cbir_index import MatchItem, RetrievalResult
from Modelo.dataset import load_rgb_image
from Modelo.eda import VALID_IMAGE_EXTS
from Modelo.paths import get_app_dir, resolve_asset_path


def _load_qpixmap(path: str | Path, max_w: int, max_h: int) -> QPixmap:
    """Convierte cualquier imagen soportada en QPixmap usando buffer RGBA alineado a 4 bytes."""
    pil_img = load_rgb_image(path, draft_size=max(max_w, max_h) * 2)
    pil_img.thumbnail((max_w, max_h))
    rgba = pil_img.convert("RGBA")
    raw = rgba.tobytes("raw", "RGBA")
    qimg = QImage(
        raw,
        rgba.width,
        rgba.height,
        rgba.width * 4,
        QImage.Format.Format_RGBA8888,
    ).copy()
    return QPixmap.fromImage(qimg)


class DropImageLabel(QLabel):
    """Zona de vista previa con soporte para arrastrar y soltar imágenes."""

    image_dropped = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumSize(280, 220)
        self.setMaximumHeight(260)
        self.setText("Arrastra aquí una imagen de fruta o verdura\no usa el botón «Seleccionar imagen»")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in VALID_IMAGE_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS:
                self.image_dropped.emit(str(p))
                return


class QueryTab(QWidget):
    """Sección de Consulta CBIR: clasificación, recuperación visual por similitud y detección OOD."""

    query_requested = pyqtSignal(str, int, object, object, object)
    load_model_requested = pyqtSignal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._current_image_path: str | None = None
        self._calibrated_thresholds: dict[str, float] = {
            "min_confidence": 0.60,
            "min_similarity": 0.55,
            "min_centroid_similarity": 0.45,
        }
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # ---- Barra superior: modelo activo ----
        top_bar = QFrame()
        top_bar.setObjectName("CardFrame")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 8, 12, 8)

        self.model_info_label = QLabel("Modelo: ninguno cargado (entrena uno o carga un archivo .pt)")
        self.model_info_label.setWordWrap(True)
        top_layout.addWidget(self.model_info_label, stretch=1)

        btn_load = QPushButton("Cargar modelo (.pt)")
        btn_load.setProperty("secondary", True)
        btn_load.clicked.connect(self._on_pick_checkpoint)
        top_layout.addWidget(btn_load)
        root.addWidget(top_bar)

        # ---- Contenido principal en dos columnas ----
        body = QHBoxLayout()
        body.setSpacing(14)

        # Columna izquierda: imagen de consulta y parámetros
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        img_group = QGroupBox("Imagen de consulta")
        img_layout = QVBoxLayout(img_group)

        self.preview_label = DropImageLabel()
        self.preview_label.image_dropped.connect(self._set_query_image)
        img_layout.addWidget(self.preview_label, stretch=1)

        self.image_path_label = QLabel("Sin imagen seleccionada")
        self.image_path_label.setStyleSheet("color: #64748b; font-size: 8.5pt;")
        self.image_path_label.setWordWrap(True)
        img_layout.addWidget(self.image_path_label)

        btn_row = QHBoxLayout()
        self.btn_pick_image = QPushButton("Seleccionar imagen...")
        self.btn_pick_image.setProperty("secondary", True)
        self.btn_pick_image.clicked.connect(self._on_pick_image)
        btn_row.addWidget(self.btn_pick_image)

        self.btn_query = QPushButton("Clasificar y buscar similares")
        self.btn_query.setEnabled(False)
        self.btn_query.clicked.connect(self._emit_query)
        btn_row.addWidget(self.btn_query)
        img_layout.addLayout(btn_row)
        left_col.addWidget(img_group, stretch=1)

        # Parámetros CBIR y OOD
        params_group = QGroupBox("Parámetros de recuperación y detección Fuera de Dominio (OOD)")
        params_form = QFormLayout(params_group)

        self.spin_topk = QSpinBox()
        self.spin_topk.setRange(1, 12)
        self.spin_topk.setValue(6)
        params_form.addRow("Imágenes similares (Top-K):", self.spin_topk)

        self.chk_custom_ood = QCheckBox("Ajustar umbrales OOD manualmente")
        self.chk_custom_ood.toggled.connect(self._toggle_ood_spinners)
        params_form.addRow(self.chk_custom_ood)

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.0, 1.0)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.60)
        self.spin_conf.setEnabled(False)
        params_form.addRow("Confianza mínima:", self.spin_conf)

        self.spin_sim = QDoubleSpinBox()
        self.spin_sim.setRange(0.0, 1.0)
        self.spin_sim.setSingleStep(0.05)
        self.spin_sim.setValue(0.55)
        self.spin_sim.setEnabled(False)
        params_form.addRow("Similitud mínima galería:", self.spin_sim)

        self.spin_cent = QDoubleSpinBox()
        self.spin_cent.setRange(0.0, 1.0)
        self.spin_cent.setSingleStep(0.05)
        self.spin_cent.setValue(0.45)
        self.spin_cent.setEnabled(False)
        params_form.addRow("Similitud mínima centroide:", self.spin_cent)

        left_col.addWidget(params_group)
        body.addLayout(left_col, stretch=4)

        # Columna derecha: resultado de clasificación y galería de similares
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        res_group = QGroupBox("Resultado del clasificador CNN")
        res_layout = QVBoxLayout(res_group)

        self.status_badge = QLabel("Esperando imagen de consulta...")
        self.status_badge.setObjectName("BadgeNeutral")
        self.status_badge.setWordWrap(True)
        res_layout.addWidget(self.status_badge)

        self.metrics_detail_label = QLabel("")
        self.metrics_detail_label.setWordWrap(True)
        self.metrics_detail_label.setStyleSheet("color: #334155;")
        res_layout.addWidget(self.metrics_detail_label)

        self.probs_container = QVBoxLayout()
        res_layout.addLayout(self.probs_container)
        right_col.addWidget(res_group)

        gallery_group = QGroupBox("Imágenes más similares recuperadas de la galería (CBIR)")
        gallery_outer = QVBoxLayout(gallery_group)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.gallery_widget = QWidget()
        self.gallery_grid = QGridLayout(self.gallery_widget)
        self.gallery_grid.setSpacing(10)
        self.scroll_area.setWidget(self.gallery_widget)

        gallery_outer.addWidget(self.scroll_area)
        right_col.addWidget(gallery_group, stretch=1)

        body.addLayout(right_col, stretch=6)
        root.addLayout(body, stretch=1)

    def _toggle_ood_spinners(self, enabled: bool) -> None:
        self.spin_conf.setEnabled(enabled)
        self.spin_sim.setEnabled(enabled)
        self.spin_cent.setEnabled(enabled)
        if not enabled:
            self._apply_calibrated_thresholds()

    def _apply_calibrated_thresholds(self) -> None:
        self.spin_conf.setValue(self._calibrated_thresholds.get("min_confidence", 0.60))
        self.spin_sim.setValue(self._calibrated_thresholds.get("min_similarity", 0.55))
        self.spin_cent.setValue(self._calibrated_thresholds.get("min_centroid_similarity", 0.45))

    def update_model_state(self, state: dict) -> None:
        ready = state.get("model_loaded") and state.get("index_loaded")
        classes = state.get("class_names", [])
        if state.get("model_loaded"):
            cls_preview = ", ".join(classes[:8]) + ("..." if len(classes) > 8 else "")
            idx_txt = (
                f"{state['gallery_size']} imágenes en galería"
                if state.get("index_loaded")
                else "SIN ÍNDICE CBIR (construye el índice en Preparación)"
            )
            self.model_info_label.setText(
                f"Modelo activo: {state['backbone']} | {len(classes)} clases ({cls_preview}) | {idx_txt}"
            )
        else:
            self.model_info_label.setText(
                "Modelo: ninguno cargado (entrena uno o carga un archivo .pt)"
            )

        thresholds = state.get("thresholds") or {}
        if thresholds:
            self._calibrated_thresholds = thresholds
            if not self.chk_custom_ood.isChecked():
                self._apply_calibrated_thresholds()

        self.btn_query.setEnabled(bool(ready and self._current_image_path))

    def _on_pick_checkpoint(self) -> None:
        ckpt, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar checkpoint de modelo (.pt)",
            str(get_app_dir() / "artifacts"),
            "PyTorch Checkpoint (*.pt)",
        )
        if not ckpt:
            return
        sibling_idx = Path(ckpt).parent / "gallery_index.pt"
        idx_path = str(sibling_idx) if sibling_idx.is_file() else ""
        self.load_model_requested.emit(ckpt, idx_path)

    def _on_pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar imagen de consulta",
            "",
            "Imágenes (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if path:
            self._set_query_image(path)

    def _set_query_image(self, path: str) -> None:
        self._current_image_path = path
        self.image_path_label.setText(path)
        try:
            pix = _load_qpixmap(path, 320, 230)
            self.preview_label.setPixmap(pix)
        except Exception as exc:
            self.preview_label.setText(f"No se pudo mostrar la imagen:\n{exc}")
        self.btn_query.setEnabled(True)
        self._emit_query()

    def _emit_query(self) -> None:
        if not self._current_image_path:
            return
        if self.chk_custom_ood.isChecked():
            min_conf = self.spin_conf.value()
            min_sim = self.spin_sim.value()
            min_cent = self.spin_cent.value()
        else:
            min_conf = None
            min_sim = None
            min_cent = None

        self.query_requested.emit(
            self._current_image_path,
            self.spin_topk.value(),
            min_conf,
            min_sim,
            min_cent,
        )

    def display_result(self, image_path: str, result: RetrievalResult) -> None:
        # 1. Badge de estado
        if result.status == "RECONOCIDO":
            self.status_badge.setObjectName("BadgeRecognized")
            self.status_badge.setText(
                f"RECONOCIDO: {result.predicted_class.upper()}   ({result.confidence:.1%} confianza)"
            )
            self.metrics_detail_label.setText(
                f"Similitud máxima en galería: {result.max_similarity:.3f}  |  "
                f"Similitud con centroide de '{result.predicted_class}': {result.centroid_similarity:.3f}"
            )
        else:
            self.status_badge.setObjectName("BadgeOOD")
            self.status_badge.setText("FUERA DE DOMINIO (imagen no reconocida)")
            self.metrics_detail_label.setText(
                f"Motivo: {result.ood_reason}\n"
                f"Clase más cercana (descartada): {result.top_class_raw} ({result.confidence:.1%}) | "
                f"Similitud galería: {result.max_similarity:.3f} | Centroide: {result.centroid_similarity:.3f}"
            )
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

        # 2. Top-3 probabilidades
        while self.probs_container.count():
            item = self.probs_container.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()

        for cls_name, prob in result.top_probabilities:
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 2, 0, 2)
            lbl = QLabel(f"{cls_name}")
            lbl.setFixedWidth(120)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(int(round(prob * 1000)))
            bar.setFormat(f"{prob:.1%}")
            row_l.addWidget(lbl)
            row_l.addWidget(bar, stretch=1)
            self.probs_container.addWidget(row_w)

        # 3. Galería de imágenes similares
        while self.gallery_grid.count():
            item = self.gallery_grid.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()

        cols = 3
        for idx, match in enumerate(result.top_matches):
            card = self._create_match_card(idx + 1, match)
            self.gallery_grid.addWidget(card, idx // cols, idx % cols)

    def _create_match_card(self, rank: int, match: MatchItem) -> QFrame:
        card = QFrame()
        card.setObjectName("CardFrame")
        card.setMinimumHeight(205)
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(4)

        thumb = QLabel()
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setFixedSize(155, 130)
        resolved = resolve_asset_path(match.path)
        if resolved.is_file():
            try:
                thumb.setPixmap(_load_qpixmap(resolved, 150, 125))
            except Exception:
                thumb.setText("Error al cargar")
        else:
            thumb.setText("Archivo no\nencontrado")
        vbox.addWidget(thumb, alignment=Qt.AlignmentFlag.AlignCenter)

        title = QLabel(f"#{rank}  {match.label}")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: 700; color: #0f172a;")
        vbox.addWidget(title)

        sim_lbl = QLabel(f"Similitud: {match.similarity:.1%}")
        sim_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sim_lbl.setStyleSheet("color: #0f766e; font-weight: 600; font-size: 9pt;")
        vbox.addWidget(sim_lbl)

        file_lbl = QLabel(Path(match.path).name)
        file_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        file_lbl.setStyleSheet("color: #64748b; font-size: 8pt;")
        file_lbl.setToolTip(match.path)
        vbox.addWidget(file_lbl)

        return card
