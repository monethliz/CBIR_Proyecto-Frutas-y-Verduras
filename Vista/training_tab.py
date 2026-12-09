from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from Modelo.cbir_model import SUPPORTED_BACKBONES
from Modelo.paths import get_app_dir
from Modelo.trainer import TrainingConfig


class TrainingTab(QWidget):
    """
    Sección de Preparación y Entrenamiento Guiado:
      Paso 1: Selección de dataset + EDA + selección incremental de clases.
      Paso 2: Configuración y entrenamiento de la CNN con Transfer Learning.
      Paso 3: Construcción del índice CBIR de galería + calibración OOD.
    """

    eda_requested = pyqtSignal(str, int)
    train_requested = pyqtSignal(object)  # TrainingConfig
    stop_train_requested = pyqtSignal()
    build_index_requested = pyqtSignal(str, str, bool)  # (dataset, output_dir, include_val)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._suggested_classes: list[str] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # ---- Columna izquierda: Paso 1 (Dataset y Clases) ----
        left = QVBoxLayout()
        step1 = QGroupBox("Paso 1. Dataset y Análisis Exploratorio (EDA)")
        s1_layout = QVBoxLayout(step1)

        path_row = QHBoxLayout()
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setPlaceholderText("Selecciona la carpeta raíz con train / validation / test...")
        default_ds = get_app_dir() / "data"
        try:
            if default_ds.is_dir():
                self.dataset_edit.setText(str(default_ds))
        except OSError:
            pass
        path_row.addWidget(self.dataset_edit, stretch=1)

        btn_browse = QPushButton("Explorar...")
        btn_browse.setProperty("secondary", True)
        btn_browse.clicked.connect(self._browse_dataset)
        path_row.addWidget(btn_browse)
        s1_layout.addLayout(path_row)

        eda_row = QHBoxLayout()
        eda_row.addWidget(QLabel("Sugerir K clases distintas:"))
        self.spin_k = QSpinBox()
        self.spin_k.setRange(2, 36)
        self.spin_k.setValue(6)
        eda_row.addWidget(self.spin_k)

        self.btn_eda = QPushButton("Ejecutar EDA")
        self.btn_eda.clicked.connect(self._on_run_eda)
        eda_row.addWidget(self.btn_eda, stretch=1)
        s1_layout.addLayout(eda_row)

        self.eda_info_label = QLabel("Ejecuta el EDA para listar las clases y ver cuáles convienen para iniciar.")
        self.eda_info_label.setWordWrap(True)
        self.eda_info_label.setStyleSheet("color: #475569; font-size: 9pt;")
        s1_layout.addWidget(self.eda_info_label)

        self.class_list = QListWidget()
        s1_layout.addWidget(self.class_list, stretch=1)

        sel_btns = QHBoxLayout()
        btn_sug = QPushButton("Sugeridas (EDA)")
        btn_sug.setProperty("secondary", True)
        btn_sug.clicked.connect(self._select_suggested)
        sel_btns.addWidget(btn_sug)

        btn_all = QPushButton("Todas")
        btn_all.setProperty("secondary", True)
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        sel_btns.addWidget(btn_all)

        btn_none = QPushButton("Limpiar")
        btn_none.setProperty("secondary", True)
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        sel_btns.addWidget(btn_none)
        s1_layout.addLayout(sel_btns)

        left.addWidget(step1)
        root.addLayout(left, stretch=5)

        # ---- Columna derecha: Paso 2 (Entrenamiento), Paso 3 (Índice) y Log ----
        right = QVBoxLayout()
        right.setSpacing(10)

        step2 = QGroupBox("Paso 2. Entrenamiento de la CNN (Transfer Learning + Data Augmentation)")
        s2_layout = QVBoxLayout(step2)

        form = QFormLayout()
        self.combo_backbone = QComboBox()
        self.combo_backbone.addItems(list(SUPPORTED_BACKBONES))
        form.addRow("Arquitectura base:", self.combo_backbone)

        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(1, 100)
        self.spin_epochs.setValue(8)
        form.addRow("Épocas totales:", self.spin_epochs)

        self.spin_warmup = QSpinBox()
        self.spin_warmup.setRange(0, 20)
        self.spin_warmup.setValue(3)
        form.addRow("Épocas Warmup (backbone congelado):", self.spin_warmup)

        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(4, 128)
        self.spin_batch.setSingleStep(4)
        self.spin_batch.setValue(32)
        form.addRow("Tamaño de lote (Batch size):", self.spin_batch)

        self.output_dir_edit = QLineEdit("artifacts/model_gui")
        form.addRow("Carpeta de salida:", self.output_dir_edit)
        s2_layout.addLayout(form)

        self.train_progress = QProgressBar()
        self.train_progress.setValue(0)
        self.train_progress.setFormat("Listo para entrenar")
        s2_layout.addWidget(self.train_progress)

        train_btns = QHBoxLayout()
        self.btn_train = QPushButton("Iniciar Entrenamiento")
        self.btn_train.clicked.connect(self._on_start_train)
        train_btns.addWidget(self.btn_train, stretch=2)

        self.btn_stop = QPushButton("Detener")
        self.btn_stop.setProperty("danger", True)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_train_requested.emit)
        train_btns.addWidget(self.btn_stop, stretch=1)
        s2_layout.addLayout(train_btns)

        right.addWidget(step2)

        # Paso 3: Índice CBIR
        step3 = QGroupBox("Paso 3. Índice de Galería CBIR y Calibración Fuera de Dominio")
        s3_layout = QVBoxLayout(step3)

        self.chk_include_val = QCheckBox("Incluir también imágenes de validation en la galería visual")
        s3_layout.addWidget(self.chk_include_val)

        self.btn_build_index = QPushButton("Construir Índice CBIR y Calibrar OOD")
        self.btn_build_index.clicked.connect(self._on_build_index)
        s3_layout.addWidget(self.btn_build_index)
        right.addWidget(step3)

        # Consola de progreso
        log_group = QGroupBox("Registro de actividad")
        log_layout = QVBoxLayout(log_group)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet('font-family: "Consolas", monospace; font-size: 9pt;')
        log_layout.addWidget(self.log_box)
        right.addWidget(log_group, stretch=1)

        root.addLayout(right, stretch=6)

    def _browse_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Seleccionar carpeta raíz del dataset",
            self.dataset_edit.text() or "",
        )
        if folder:
            self.dataset_edit.setText(folder)

    def _on_run_eda(self) -> None:
        ds = self.dataset_edit.text().strip()
        if not ds or not Path(ds).is_dir():
            QMessageBox.warning(self, "Dataset no válido", "Selecciona una carpeta de dataset válida.")
            return
        self.eda_requested.emit(ds, self.spin_k.value())

    def _on_start_train(self) -> None:
        ds = self.dataset_edit.text().strip()
        if not ds or not Path(ds).is_dir():
            QMessageBox.warning(self, "Dataset no válido", "Selecciona una carpeta de dataset válida.")
            return

        selected = self.get_selected_classes()
        if self.class_list.count() > 0 and len(selected) < 2:
            QMessageBox.warning(
                self,
                "Selecciona al menos 2 clases",
                "Marca al menos 2 categorías en la lista del Paso 1 para entrenar el clasificador.",
            )
            return

        cfg = TrainingConfig(
            dataset_root=ds,
            output_dir=self.output_dir_edit.text().strip() or "artifacts/model_gui",
            backbone_name=self.combo_backbone.currentText(),
            pretrained=True,
            selected_classes=selected if selected else None,
            epochs=self.spin_epochs.value(),
            warmup_epochs=min(self.spin_warmup.value(), self.spin_epochs.value()),
            batch_size=self.spin_batch.value(),
        )
        self.train_requested.emit(cfg)

    def _on_build_index(self) -> None:
        ds = self.dataset_edit.text().strip()
        if not ds or not Path(ds).is_dir():
            QMessageBox.warning(self, "Dataset no válido", "Selecciona la carpeta raíz del dataset.")
            return
        out_dir = self.output_dir_edit.text().strip() or "artifacts/model_gui"
        self.build_index_requested.emit(ds, out_dir, self.chk_include_val.isChecked())

    def get_selected_classes(self) -> list[str]:
        selected = []
        for i in range(self.class_list.count()):
            item = self.class_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.data(Qt.ItemDataRole.UserRole))
        return selected

    def populate_eda_results(self, report: dict) -> None:
        self.class_list.clear()
        train_classes = report["splits"]["train"]["classes"]
        self._suggested_classes = list(report["starter_subset"])
        suggested_set = set(self._suggested_classes)

        for cls in sorted(train_classes.keys()):
            count = train_classes[cls]["count"]
            star = " ★ sugerida" if cls in suggested_set else ""
            item = QListWidgetItem(f"{cls}  ({count} imgs){star}")
            item.setData(Qt.ItemDataRole.UserRole, cls)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if cls in suggested_set else Qt.CheckState.Unchecked
            )
            self.class_list.addItem(item)

        t_info = report["splits"]["train"]
        self.eda_info_label.setText(
            f"Encontradas {t_info['num_classes']} clases ({t_info['total_valid']} imgs en train, "
            f"{len(t_info['corrupt_files'])} corruptas). Marcadas {len(self._suggested_classes)} sugeridas."
        )

    def _select_suggested(self) -> None:
        suggested = set(self._suggested_classes)
        for i in range(self.class_list.count()):
            item = self.class_list.item(i)
            cls = item.data(Qt.ItemDataRole.UserRole)
            item.setCheckState(
                Qt.CheckState.Checked if cls in suggested else Qt.CheckState.Unchecked
            )

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.class_list.count()):
            self.class_list.item(i).setCheckState(state)

    def append_log(self, msg: str) -> None:
        self.log_box.append(msg)
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def set_busy_state(self, busy: bool, training: bool = False) -> None:
        self.btn_eda.setEnabled(not busy)
        self.btn_train.setEnabled(not busy)
        self.btn_build_index.setEnabled(not busy)
        self.btn_stop.setEnabled(busy and training)

    def reset_progress(self, total_epochs: int) -> None:
        self.train_progress.setRange(0, max(total_epochs, 1))
        self.train_progress.setValue(0)
        self.train_progress.setFormat(f"Época 0/{total_epochs}")

    def update_epoch_progress(self, ep: dict) -> None:
        cur = int(ep["epoch"])
        tot = int(ep["total_epochs"])
        self.train_progress.setRange(0, max(tot, 1))
        self.train_progress.setValue(cur)
        self.train_progress.setFormat(
            f"Época {cur}/{tot}  |  val_acc={ep['val_acc']:.1%}  val_loss={ep['val_loss']:.3f}"
        )
