from __future__ import annotations

from pathlib import Path
import threading

import torch
from PyQt6.QtCore import QThread, pyqtSignal

from Modelo.cbir_index import CBIRIndex
from Modelo.cbir_model import load_checkpoint
from Modelo.eda import export_eda_report_json, inspect_dataset, save_eda_plots
from Modelo.trainer import CBIRTrainer, TrainingConfig


class EDAWorker(QThread):
    """Hilo en segundo plano para ejecutar el Análisis Exploratorio (EDA) sin congelar la UI."""

    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        dataset_root: str,
        k_distinct: int = 6,
        output_dir: str = "artifacts/eda",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.dataset_root = dataset_root
        self.k_distinct = k_distinct
        self.output_dir = output_dir

    def run(self) -> None:
        try:
            self.log_signal.emit(f"Iniciando EDA en: {self.dataset_root}")
            report = inspect_dataset(
                self.dataset_root,
                k_distinct=self.k_distinct,
                progress_callback=lambda msg: self.log_signal.emit(msg),
            )
            out_dir = Path(self.output_dir)
            json_path = export_eda_report_json(report, out_dir / "eda_report.json")
            save_eda_plots(report, out_dir)
            self.log_signal.emit(f"EDA completado. Reporte guardado en: {json_path}")
            self.finished_signal.emit(report)
        except Exception as exc:
            self.error_signal.emit(f"Error en EDA: {exc}")


class TrainWorker(QThread):
    """Hilo en segundo plano para entrenar la CNN y emitir métricas por época en vivo."""

    log_signal = pyqtSignal(str)
    epoch_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, config: TrainingConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self.log_signal.emit("Solicitando detención al finalizar el paso actual...")

    def run(self) -> None:
        try:
            trainer = CBIRTrainer(
                config=self.config,
                on_log=lambda msg: self.log_signal.emit(msg),
                on_epoch_end=lambda ep: self.epoch_signal.emit(ep),
                should_stop=lambda: self._stop_event.is_set(),
            )
            summary = trainer.run()
            self.finished_signal.emit(summary)
        except Exception as exc:
            self.error_signal.emit(f"Error durante el entrenamiento: {exc}")


class IndexWorker(QThread):
    """Hilo en segundo plano para construir el índice CBIR de la galería y calibrar OOD."""

    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(object, str, str)  # (CBIRIndex, index_path, checkpoint_path)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        checkpoint_path: str,
        dataset_root: str,
        output_path: str,
        include_validation: bool = False,
        batch_size: int = 32,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.checkpoint_path = checkpoint_path
        self.dataset_root = dataset_root
        self.output_path = output_path
        self.include_validation = include_validation
        self.batch_size = batch_size

    def run(self) -> None:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.log_signal.emit(f"Cargando modelo desde {self.checkpoint_path} ({device})...")
            model, meta = load_checkpoint(self.checkpoint_path, device=device)

            index = CBIRIndex.build_from_dataset(
                model=model,
                dataset_root=self.dataset_root,
                class_names=meta["class_names"],
                image_size=meta.get("image_size", 224),
                batch_size=self.batch_size,
                include_validation_in_gallery=self.include_validation,
                calibrate_ood=True,
                device=device,
                on_log=lambda msg: self.log_signal.emit(msg),
            )
            saved = index.save(self.output_path)
            self.log_signal.emit(
                f"Índice CBIR guardado en {saved} ({len(index.paths)} imágenes indexadas)."
            )
            self.finished_signal.emit(index, str(saved), self.checkpoint_path)
        except Exception as exc:
            self.error_signal.emit(f"Error al construir índice CBIR: {exc}")
