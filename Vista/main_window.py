from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import (
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from Controlador.app_controller import AppController

from .charts_widget import LiveMetricsWidget
from .query_tab import QueryTab
from .styles import APP_STYLESHEET
from .training_tab import TrainingTab


class MainWindow(QMainWindow):
    """Ventana principal de escritorio (Vista MVC) del Clasificador CBIR de Frutas y Verduras."""

    def __init__(self, controller: AppController | None = None) -> None:
        super().__init__()
        self.controller = controller or AppController(self)
        self.setWindowTitle("Sistema CBIR - Clasificador de Frutas y Verduras (IPN ESCOM)")
        self.resize(1240, 800)
        self.setStyleSheet(APP_STYLESHEET)

        self._build_ui()
        self._connect_signals()

        # Cargar automáticamente el último modelo e índice entrenados si existen
        loaded = self.controller.auto_load_latest_artifacts()
        if not loaded:
            self.query_tab.update_model_state(self.controller.get_system_state())
            self.status_bar.showMessage(
                "Listo. Ve a «Preparación y Entrenamiento» para ejecutar el EDA y entrenar el modelo."
            )

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 6)
        layout.setSpacing(6)

        header = QLabel("Clasificador CBIR de Frutas y Verduras — Redes Neuronales Convolucionales")
        header.setStyleSheet("font-size: 13pt; font-weight: 700; color: #0f766e; padding: 4px 2px;")
        layout.addWidget(header)

        self.tabs = QTabWidget()
        self.query_tab = QueryTab()
        self.training_tab = TrainingTab()
        self.charts_tab = LiveMetricsWidget()

        self.tabs.addTab(self.query_tab, "Consulta CBIR")
        self.tabs.addTab(self.training_tab, "Preparación y Entrenamiento")
        self.tabs.addTab(self.charts_tab, "Retroalimentación Visual")
        layout.addWidget(self.tabs, stretch=1)

        self.setCentralWidget(central)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.device_label = QLabel(f"Dispositivo: {str(self.controller.device).upper()}")
        self.device_label.setStyleSheet("padding-right: 10px; font-weight: 600;")
        self.status_bar.addPermanentWidget(self.device_label)

    def _connect_signals(self) -> None:
        ctrl = self.controller

        # Vista -> Controlador
        self.query_tab.query_requested.connect(ctrl.query_image)
        self.query_tab.load_model_requested.connect(
            lambda ckpt, idx: ctrl.load_artifacts(ckpt, idx or None)
        )

        self.training_tab.eda_requested.connect(ctrl.run_eda)
        self.training_tab.train_requested.connect(ctrl.start_training)
        self.training_tab.stop_train_requested.connect(ctrl.stop_training)
        self.training_tab.build_index_requested.connect(self._handle_build_index)

        # Controlador -> Vista
        ctrl.status_changed.connect(self.status_bar.showMessage)
        ctrl.error_occurred.connect(self._on_error)
        ctrl.model_state_changed.connect(self._on_model_state_changed)

        # EDA
        ctrl.eda_started.connect(lambda: self.training_tab.set_busy_state(True, training=False))
        ctrl.eda_log.connect(self.training_tab.append_log)
        ctrl.eda_finished.connect(self._on_eda_finished)

        # Entrenamiento
        ctrl.training_started.connect(self._on_training_started)
        ctrl.training_log.connect(self.training_tab.append_log)
        ctrl.epoch_completed.connect(self._on_epoch_completed)
        ctrl.training_finished.connect(self._on_training_finished)

        # Índice CBIR
        ctrl.index_started.connect(lambda: self.training_tab.set_busy_state(True, training=False))
        ctrl.index_log.connect(self.training_tab.append_log)
        ctrl.index_finished.connect(self._on_index_finished)

        # Consulta
        ctrl.query_completed.connect(self.query_tab.display_result)

    def _handle_build_index(self, dataset_root: str, out_dir: str, include_val: bool) -> None:
        ckpt = self.controller.checkpoint_path
        candidate = Path(out_dir) / "best_model.pt"
        if candidate.is_file():
            ckpt = str(candidate)
        out_index = str(Path(ckpt).parent / "gallery_index.pt") if ckpt else None
        self.controller.build_index(
            dataset_root=dataset_root,
            checkpoint_path=ckpt,
            output_path=out_index,
            include_validation=include_val,
        )

    def _on_model_state_changed(self, state: dict) -> None:
        self.query_tab.update_model_state(state)
        self.charts_tab.load_from_model_state(state)

    def _on_eda_finished(self, report: dict) -> None:
        self.training_tab.set_busy_state(False)
        self.training_tab.populate_eda_results(report)
        self.charts_tab.plot_eda(report)

    def _on_training_started(self, total_epochs: int) -> None:
        self.training_tab.set_busy_state(True, training=True)
        self.training_tab.reset_progress(total_epochs)
        self.charts_tab.reset_live_curves()

    def _on_epoch_completed(self, ep: dict) -> None:
        self.training_tab.update_epoch_progress(ep)
        self.charts_tab.append_epoch(ep)

    def _on_training_finished(self, summary: dict) -> None:
        self.training_tab.set_busy_state(False)
        cm = summary["metrics"].get("confusion_matrix")
        if cm:
            self.charts_tab.plot_confusion_matrix(
                np.array(cm),
                summary["class_names"],
                summary["metrics"].get("eval_split", "test"),
            )
        QMessageBox.information(
            self,
            "Entrenamiento completado",
            f"Modelo guardado en:\n{summary['model_path']}\n\n"
            f"Mejor Val Acc: {summary['metrics'].get('best_val_acc', 0.0):.2%}\n"
            + (
                f"Test Acc: {summary['metrics']['test_acc']:.2%}\n"
                if "test_acc" in summary["metrics"]
                else ""
            )
            + "\nAhora ejecuta el Paso 3 para construir el índice CBIR.",
        )

    def _on_index_finished(self, state: dict) -> None:
        self.training_tab.set_busy_state(False)
        self.query_tab.update_model_state(state)
        QMessageBox.information(
            self,
            "Índice CBIR listo",
            f"Se indexaron {state['gallery_size']} imágenes de referencia y se calibraron "
            "los umbrales Fuera de Dominio.\n\nYa puedes usar la pestaña «Consulta CBIR».",
        )
        self.tabs.setCurrentWidget(self.query_tab)

    def _on_error(self, message: str) -> None:
        self.training_tab.set_busy_state(False)
        self.training_tab.append_log(f"[ERROR] {message}")
        QMessageBox.critical(self, "Error", message)
