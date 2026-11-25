from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget


class LiveMetricsWidget(QWidget):
    """
    Módulo de Retroalimentación Visual (Matplotlib embebido en PyQt6):
      1. Curvas de aprendizaje en vivo (pérdida y exactitud por época).
      2. Matriz de confusión y resumen de desempeño del modelo.
      3. Gráficas del Análisis Exploratorio (distribución de clases y similitud HSV).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._epochs: list[int] = []
        self._train_loss: list[float] = []
        self._val_loss: list[float] = []
        self._train_acc: list[float] = []
        self._val_acc: list[float] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        self.summary_label = QLabel(
            "Aquí verás las curvas de entrenamiento en vivo, la matriz de confusión y los resultados visuales del EDA."
        )
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)

        # ---- Pestaña 1: Curvas en vivo ----
        curves_page = QWidget()
        curves_layout = QVBoxLayout(curves_page)
        self.curves_fig = Figure(figsize=(10, 4.5), dpi=100)
        self.curves_canvas = FigureCanvasQTAgg(self.curves_fig)
        curves_layout.addWidget(self.curves_canvas)
        self.tabs.addTab(curves_page, "Curvas de Entrenamiento")

        # ---- Pestaña 2: Matriz de confusión ----
        cm_page = QWidget()
        cm_layout = QVBoxLayout(cm_page)
        self.cm_fig = Figure(figsize=(7.5, 6.0), dpi=100)
        self.cm_canvas = FigureCanvasQTAgg(self.cm_fig)
        cm_layout.addWidget(self.cm_canvas)
        self.tabs.addTab(cm_page, "Matriz de Confusión")

        # ---- Pestaña 3: Gráficas EDA ----
        eda_page = QWidget()
        eda_layout = QVBoxLayout(eda_page)
        self.eda_fig = Figure(figsize=(11, 5.2), dpi=100)
        self.eda_canvas = FigureCanvasQTAgg(self.eda_fig)
        eda_layout.addWidget(self.eda_canvas)
        self.tabs.addTab(eda_page, "Análisis Exploratorio (EDA)")

        self._draw_empty_curves()
        self._draw_empty_cm()
        self._draw_empty_eda()

    def _draw_empty_curves(self) -> None:
        self.curves_fig.clear()
        ax = self.curves_fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "Sin historial de entrenamiento todavía.\nInicia un entrenamiento o carga un modelo.",
            ha="center",
            va="center",
            color="#64748b",
            fontsize=11,
        )
        ax.axis("off")
        self.curves_canvas.draw()

    def _draw_empty_cm(self) -> None:
        self.cm_fig.clear()
        ax = self.cm_fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "La matriz de confusión aparecerá al finalizar un entrenamiento\no al cargar un checkpoint entrenado.",
            ha="center",
            va="center",
            color="#64748b",
            fontsize=11,
        )
        ax.axis("off")
        self.cm_canvas.draw()

    def _draw_empty_eda(self) -> None:
        self.eda_fig.clear()
        ax = self.eda_fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "Ejecuta el Análisis Exploratorio (EDA) en la pestaña de Preparación\npara visualizar la distribución y similitud visual de tus clases.",
            ha="center",
            va="center",
            color="#64748b",
            fontsize=11,
        )
        ax.axis("off")
        self.eda_canvas.draw()

    def reset_live_curves(self) -> None:
        self._epochs.clear()
        self._train_loss.clear()
        self._val_loss.clear()
        self._train_acc.clear()
        self._val_acc.clear()
        self.summary_label.setText("Entrenamiento iniciado... esperando métricas de la época 1.")
        self._draw_empty_curves()

    def append_epoch(self, ep_data: dict) -> None:
        self._epochs.append(int(ep_data["epoch"]))
        self._train_loss.append(float(ep_data["train_loss"]))
        self._val_loss.append(float(ep_data["val_loss"]))
        self._train_acc.append(float(ep_data["train_acc"]))
        self._val_acc.append(float(ep_data["val_acc"]))

        self.summary_label.setText(
            f"Época {ep_data['epoch']}/{ep_data['total_epochs']} | "
            f"Train Acc: {ep_data['train_acc']:.2%} | Val Acc: {ep_data['val_acc']:.2%} | "
            f"Val Loss: {ep_data['val_loss']:.4f}"
        )
        self._render_curves()

    def load_from_model_state(self, state: dict) -> None:
        history = state.get("history") or {}
        metrics = state.get("metrics") or {}
        class_names = state.get("class_names") or []

        if history and history.get("train_loss"):
            n = len(history["train_loss"])
            self._epochs = list(range(1, n + 1))
            self._train_loss = list(history["train_loss"])
            self._val_loss = list(history["val_loss"])
            self._train_acc = list(history["train_acc"])
            self._val_acc = list(history["val_acc"])
            self._render_curves()

        parts = []
        if "best_val_acc" in metrics:
            parts.append(f"Mejor Val Acc: {metrics['best_val_acc']:.2%}")
        if "test_acc" in metrics:
            parts.append(f"Test Acc: {metrics['test_acc']:.2%}")
        if "macro_f1" in metrics:
            parts.append(f"Macro F1: {metrics['macro_f1']:.4f}")
        if parts:
            self.summary_label.setText("Desempeño del modelo cargado -> " + " | ".join(parts))

        cm_data = metrics.get("confusion_matrix")
        if cm_data and class_names:
            split_name = metrics.get("eval_split", "validation")
            self.plot_confusion_matrix(np.array(cm_data), class_names, split_name)

    def _render_curves(self) -> None:
        self.curves_fig.clear()
        ax1 = self.curves_fig.add_subplot(121)
        ax2 = self.curves_fig.add_subplot(122)

        ax1.plot(self._epochs, self._train_loss, marker="o", color="#0f766e", label="Train Loss")
        ax1.plot(self._epochs, self._val_loss, marker="s", color="#ea580c", label="Val Loss")
        ax1.set_title("Pérdida (Cross-Entropy)")
        ax1.set_xlabel("Época")
        ax1.set_ylabel("Loss")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend()

        ax2.plot(self._epochs, self._train_acc, marker="o", color="#0f766e", label="Train Acc")
        ax2.plot(self._epochs, self._val_acc, marker="s", color="#2563eb", label="Val Acc")
        ax2.set_title("Exactitud (Accuracy)")
        ax2.set_xlabel("Época")
        ax2.set_ylabel("Accuracy")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend()

        self.curves_fig.tight_layout()
        self.curves_canvas.draw()

    def plot_confusion_matrix(
        self, cm: np.ndarray, class_names: list[str], split_name: str = "test"
    ) -> None:
        self.cm_fig.clear()
        ax = self.cm_fig.add_subplot(111)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        fs = 9 if len(class_names) <= 12 else 6
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=fs)
        ax.set_yticklabels(class_names, fontsize=fs)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Clase real")
        ax.set_title(f"Matriz de Confusión ({split_name})")

        if len(class_names) <= 15:
            thresh = cm.max() / 2.0 if cm.size else 0.0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    color = "white" if cm[i, j] > thresh else "black"
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=fs)

        self.cm_fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        self.cm_fig.tight_layout()
        self.cm_canvas.draw()

    def plot_eda(self, report: dict) -> None:
        self.eda_fig.clear()
        ax1 = self.eda_fig.add_subplot(121)
        ax2 = self.eda_fig.add_subplot(122)

        train_classes = report["splits"]["train"]["classes"]
        sorted_items = sorted(train_classes.items(), key=lambda x: x[1]["count"], reverse=True)
        labels = [c for c, _ in sorted_items]
        counts = [info["count"] for _, info in sorted_items]
        starter_set = set(report["starter_subset"])
        colors = ["#0f766e" if lbl in starter_set else "#94a3b8" for lbl in labels]

        ax1.barh(labels[::-1], counts[::-1], color=colors[::-1])
        ax1.set_title("Imágenes en train (verde = sugeridas)")
        ax1.set_xlabel("Cantidad")
        ax1.tick_params(axis="y", labelsize=7 if len(labels) > 15 else 9)
        ax1.grid(axis="x", linestyle="--", alpha=0.4)

        names = report.get("similarity_names", [])
        sim_matrix = report.get("similarity_matrix")
        if names and sim_matrix is not None and len(names) >= 2:
            im = ax2.imshow(sim_matrix, cmap="YlOrRd", vmin=0.0, vmax=1.0)
            ax2.set_title("Similitud visual HSV entre clases")
            fs = 6 if len(names) > 15 else 8
            ax2.set_xticks(range(len(names)))
            ax2.set_yticks(range(len(names)))
            ax2.set_xticklabels(names, rotation=90, fontsize=fs)
            ax2.set_yticklabels(names, fontsize=fs)
            self.eda_fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        else:
            ax2.axis("off")

        self.eda_fig.tight_layout()
        self.eda_canvas.draw()
