from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PyQt6.QtCore import QObject, pyqtSignal

from Modelo.cbir_index import CBIRIndex
from Modelo.cbir_model import FruitVegCBIRModel, load_checkpoint
from Modelo.paths import get_app_dir
from Modelo.trainer import TrainingConfig

from .workers import EDAWorker, IndexWorker, TrainWorker


class AppController(QObject):
    """
    Controlador principal (MVC): coordina el flujo entre la Vista (PyQt6)
    y la capa Modelo (EDA, CNN, entrenamiento, índice CBIR y consultas).
    """

    status_changed = pyqtSignal(str)
    model_state_changed = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    # Señales EDA
    eda_started = pyqtSignal()
    eda_log = pyqtSignal(str)
    eda_finished = pyqtSignal(dict)

    # Señales Entrenamiento
    training_started = pyqtSignal(int)
    training_log = pyqtSignal(str)
    epoch_completed = pyqtSignal(dict)
    training_finished = pyqtSignal(dict)

    # Señales Índice CBIR
    index_started = pyqtSignal()
    index_log = pyqtSignal(str)
    index_finished = pyqtSignal(dict)

    # Señales Consulta
    query_completed = pyqtSignal(str, object)  # (image_path, RetrievalResult)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.dataset_root: str | None = None
        self.eda_report: dict[str, Any] | None = None

        self.model: FruitVegCBIRModel | None = None
        self.model_metadata: dict[str, Any] = {}
        self.checkpoint_path: str | None = None

        self.cbir_index: CBIRIndex | None = None
        self.index_path: str | None = None

        self._eda_worker: EDAWorker | None = None
        self._train_worker: TrainWorker | None = None
        self._index_worker: IndexWorker | None = None

    def get_system_state(self) -> dict[str, Any]:
        return {
            "device": str(self.device).upper(),
            "model_loaded": self.model is not None,
            "index_loaded": self.cbir_index is not None,
            "checkpoint_path": self.checkpoint_path,
            "index_path": self.index_path,
            "backbone": self.model_metadata.get("backbone_name", "-"),
            "class_names": self.model_metadata.get("class_names", []),
            "gallery_size": len(self.cbir_index.paths) if self.cbir_index else 0,
            "thresholds": self.cbir_index.get_thresholds() if self.cbir_index else {},
            "history": self.model_metadata.get("history", {}),
            "metrics": self.model_metadata.get("metrics", {}),
        }

    def auto_load_latest_artifacts(self, artifacts_root: str | Path | None = None) -> bool:
        """Busca y carga automáticamente el checkpoint e índice CBIR más recientes si existen."""
        root = Path(artifacts_root) if artifacts_root is not None else (get_app_dir() / "artifacts")
        if not root.is_dir():
            return False

        candidates = sorted(
            root.rglob("best_model.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for ckpt in candidates:
            idx = ckpt.parent / "gallery_index.pt"
            if idx.is_file():
                self.load_artifacts(str(ckpt), str(idx))
                return True
        if candidates:
            self.load_artifacts(str(candidates[0]), None)
            return True
        return False

    def load_artifacts(self, checkpoint_path: str, index_path: str | None = None) -> None:
        try:
            model, meta = load_checkpoint(checkpoint_path, device=self.device)
            self.model = model
            self.model_metadata = meta
            self.checkpoint_path = str(Path(checkpoint_path).resolve())

            if index_path and Path(index_path).is_file():
                self.cbir_index = CBIRIndex.load(index_path)
                self.index_path = str(Path(index_path).resolve())
            else:
                # Si existe gallery_index.pt junto al checkpoint, cargarlo también
                sibling = Path(checkpoint_path).parent / "gallery_index.pt"
                if sibling.is_file():
                    self.cbir_index = CBIRIndex.load(sibling)
                    self.index_path = str(sibling.resolve())
                else:
                    self.cbir_index = None
                    self.index_path = None

            state = self.get_system_state()
            self.model_state_changed.emit(state)
            self.status_changed.emit(
                f"Modelo cargado ({state['backbone']}, {len(state['class_names'])} clases, "
                f"galería: {state['gallery_size']} imágenes)."
            )
        except Exception as exc:
            self.error_occurred.emit(f"No se pudieron cargar los artefactos: {exc}")

    # -------------------- EDA --------------------
    def run_eda(self, dataset_root: str, k_distinct: int = 6) -> None:
        if self._eda_worker and self._eda_worker.isRunning():
            self.error_occurred.emit("Ya hay un análisis EDA en ejecución.")
            return

        self.dataset_root = dataset_root
        self.eda_started.emit()
        self.status_changed.emit("Ejecutando Análisis Exploratorio (EDA)...")

        self._eda_worker = EDAWorker(dataset_root=dataset_root, k_distinct=k_distinct)
        self._eda_worker.log_signal.connect(self.eda_log.emit)
        self._eda_worker.finished_signal.connect(self._on_eda_done)
        self._eda_worker.error_signal.connect(self._on_worker_error)
        self._eda_worker.start()

    def _on_eda_done(self, report: dict) -> None:
        self.eda_report = report
        self.eda_finished.emit(report)
        train_info = report["splits"]["train"]
        self.status_changed.emit(
            f"EDA finalizado: {train_info['num_classes']} clases, "
            f"{train_info['total_valid']} imágenes en train."
        )

    # -------------------- Entrenamiento --------------------
    def start_training(self, config: TrainingConfig) -> None:
        if self._train_worker and self._train_worker.isRunning():
            self.error_occurred.emit("Ya hay un entrenamiento en ejecución.")
            return

        self.dataset_root = config.dataset_root
        self.training_started.emit(config.epochs)
        self.status_changed.emit(
            f"Entrenando {config.backbone_name} ({config.epochs} épocas) en {str(self.device).upper()}..."
        )

        self._train_worker = TrainWorker(config=config)
        self._train_worker.log_signal.connect(self.training_log.emit)
        self._train_worker.epoch_signal.connect(self.epoch_completed.emit)
        self._train_worker.finished_signal.connect(self._on_training_done)
        self._train_worker.error_signal.connect(self._on_worker_error)
        self._train_worker.start()

    def stop_training(self) -> None:
        if self._train_worker and self._train_worker.isRunning():
            self._train_worker.request_stop()
            self.status_changed.emit("Deteniendo entrenamiento...")

    def _on_training_done(self, summary: dict) -> None:
        ckpt_path = summary["model_path"]
        self.load_artifacts(ckpt_path, None)
        self.training_finished.emit(summary)
        best_val = summary["metrics"].get("best_val_acc", 0.0)
        self.status_changed.emit(
            f"Entrenamiento completado (val_acc={best_val:.2%}). "
            "Siguiente paso: construir el índice CBIR."
        )

    # -------------------- Índice CBIR --------------------
    def build_index(
        self,
        dataset_root: str,
        checkpoint_path: str | None = None,
        output_path: str | None = None,
        include_validation: bool = False,
    ) -> None:
        if self._index_worker and self._index_worker.isRunning():
            self.error_occurred.emit("Ya se está construyendo el índice CBIR.")
            return

        ckpt = checkpoint_path or self.checkpoint_path
        if not ckpt or not Path(ckpt).is_file():
            self.error_occurred.emit("Primero entrena o carga un modelo válido (.pt).")
            return

        out = output_path or str(Path(ckpt).parent / "gallery_index.pt")
        self.index_started.emit()
        self.status_changed.emit("Construyendo índice de embeddings CBIR y calibrando OOD...")

        self._index_worker = IndexWorker(
            checkpoint_path=ckpt,
            dataset_root=dataset_root,
            output_path=out,
            include_validation=include_validation,
        )
        self._index_worker.log_signal.connect(self.index_log.emit)
        self._index_worker.finished_signal.connect(self._on_index_done)
        self._index_worker.error_signal.connect(self._on_worker_error)
        self._index_worker.start()

    def _on_index_done(self, index: CBIRIndex, index_path: str, checkpoint_path: str) -> None:
        self.cbir_index = index
        self.index_path = str(Path(index_path).resolve())
        if self.model is None or self.checkpoint_path != str(Path(checkpoint_path).resolve()):
            self.load_artifacts(checkpoint_path, index_path)
        else:
            state = self.get_system_state()
            self.model_state_changed.emit(state)
        self.index_finished.emit(self.get_system_state())
        self.status_changed.emit(
            f"Índice CBIR listo ({len(index.paths)} imágenes). Ya puedes realizar consultas."
        )

    # -------------------- Consulta CBIR --------------------
    def query_image(
        self,
        image_path: str,
        top_k: int = 5,
        min_confidence: float | None = None,
        min_similarity: float | None = None,
        min_centroid_similarity: float | None = None,
    ) -> None:
        if self.model is None or self.cbir_index is None:
            self.error_occurred.emit(
                "Debes cargar o entrenar un modelo y construir su índice CBIR antes de consultar."
            )
            return

        try:
            result = self.cbir_index.query(
                model=self.model,
                image_path=image_path,
                top_k=top_k,
                min_confidence=min_confidence,
                min_similarity=min_similarity,
                min_centroid_similarity=min_centroid_similarity,
                device=self.device,
            )
            self.query_completed.emit(image_path, result)
            if result.status == "RECONOCIDO":
                self.status_changed.emit(
                    f"Consulta completada: {result.predicted_class} ({result.confidence:.1%})"
                )
            else:
                self.status_changed.emit("Consulta completada: Imagen fuera de dominio.")
        except Exception as exc:
            self.error_occurred.emit(f"Error al procesar la consulta: {exc}")

    def _on_worker_error(self, message: str) -> None:
        self.status_changed.emit("Ocurrió un error. Revisa el detalle.")
        self.error_occurred.emit(message)
