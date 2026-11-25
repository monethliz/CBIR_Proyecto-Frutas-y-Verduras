from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .cbir_model import SUPPORTED_BACKBONES, FruitVegCBIRModel, save_checkpoint
from .dataset import FruitVegDataset, get_eval_transform, get_train_transform, resolve_split_dirs
from .eda import inspect_split, suggest_distinct_subset


@dataclass
class TrainingConfig:
    dataset_root: str
    output_dir: str = "artifacts/model"
    backbone_name: str = "resnet18"
    pretrained: bool = True
    selected_classes: list[str] | None = None
    auto_distinct_k: int | None = None
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 10
    warmup_epochs: int = 3
    lr_head: float = 1e-3
    lr_finetune: float = 2e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    dropout: float = 0.25
    early_stopping_patience: int = 4
    partial_unfreeze: bool = True
    seed: int = 42


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CBIRTrainer:
    """
    Entrenador modular con Transfer Learning (warmup + fine-tuning), aumento de datos,
    evaluación en validation/test y callbacks compatibles con consola o GUI (PyQt6).
    """

    def __init__(
        self,
        config: TrainingConfig,
        on_log: Callable[[str], None] | None = None,
        on_epoch_end: Callable[[dict], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.on_log = on_log or (lambda msg: print(msg, flush=True))
        self.on_epoch_end = on_epoch_end
        self.should_stop = should_stop or (lambda: False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _log(self, msg: str) -> None:
        self.on_log(msg)

    def _evaluate(
        self,
        model: FruitVegCBIRModel,
        loader: DataLoader,
        criterion: nn.Module,
    ) -> tuple[float, float, list[int], list[int]]:
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        y_true: list[int] = []
        y_pred: list[int] = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                logits, _ = model(images)
                loss = criterion(logits, labels)

                total_loss += float(loss.item()) * images.size(0)
                preds = logits.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(images.size(0))
                y_true.extend(labels.cpu().tolist())
                y_pred.extend(preds.cpu().tolist())

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy, y_true, y_pred

    def run(self) -> dict:
        cfg = self.config
        _set_seed(cfg.seed)

        splits = resolve_split_dirs(cfg.dataset_root)
        if "train" not in splits:
            raise FileNotFoundError(f"No se encontró carpeta 'train' en {cfg.dataset_root}")

        selected_classes = cfg.selected_classes
        if selected_classes is None and cfg.auto_distinct_k is not None:
            self._log(
                f"Seleccionando automáticamente {cfg.auto_distinct_k} clases visualmente distintas..."
            )
            train_eda = inspect_split(splits["train"], compute_histograms=True)
            selected_classes = suggest_distinct_subset(train_eda["classes"], k=cfg.auto_distinct_k)
            self._log(f"Clases seleccionadas: {', '.join(selected_classes)}")

        train_ds = FruitVegDataset(
            splits["train"],
            transform=get_train_transform(cfg.image_size),
            selected_classes=selected_classes,
            validate_images=False,
        )
        class_names = train_ds.classes

        val_split_path = splits.get("validation") or splits.get("test")
        if val_split_path is None:
            raise FileNotFoundError(
                f"No se encontró carpeta 'validation' ni 'test' en {cfg.dataset_root}"
            )

        val_ds = FruitVegDataset(
            val_split_path,
            transform=get_eval_transform(cfg.image_size),
            selected_classes=class_names,
            validate_images=False,
        )

        test_ds = None
        if "test" in splits and splits["test"] != val_split_path:
            test_ds = FruitVegDataset(
                splits["test"],
                transform=get_eval_transform(cfg.image_size),
                selected_classes=class_names,
                validate_images=False,
            )

        self._log(
            f"Dispositivo: {self.device} | Backbone: {cfg.backbone_name} "
            f"(pretrained={cfg.pretrained})"
        )
        self._log(
            f"Clases ({len(class_names)}): {', '.join(class_names)}"
        )
        self._log(
            f"Muestras -> train: {len(train_ds)} | val: {len(val_ds)}"
            + (f" | test: {len(test_ds)}" if test_ds is not None else "")
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        model = FruitVegCBIRModel(
            num_classes=len(class_names),
            backbone_name=cfg.backbone_name,
            pretrained=cfg.pretrained,
            dropout=cfg.dropout,
        ).to(self.device)

        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

        warmup_epochs = min(cfg.warmup_epochs, cfg.epochs)
        if cfg.pretrained and warmup_epochs > 0:
            model.freeze_backbone()
            self._log(
                f"Fase 1 (Warmup): backbone congelado durante {warmup_epochs} épocas (lr={cfg.lr_head})."
            )
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=cfg.lr_head,
                weight_decay=cfg.weight_decay,
            )
        else:
            model.unfreeze_backbone(partial=False)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=cfg.lr_head,
                weight_decay=cfg.weight_decay,
            )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
        }

        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        best_model_path = output_dir / "best_model.pt"

        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_state_dict = None
        epochs_without_improvement = 0
        start_time = time.time()

        for epoch in range(1, cfg.epochs + 1):
            if self.should_stop():
                self._log("Entrenamiento detenido por solicitud del usuario.")
                break

            # Transición a Fase 2 (Fine-Tuning)
            if cfg.pretrained and warmup_epochs > 0 and epoch == warmup_epochs + 1:
                model.unfreeze_backbone(partial=cfg.partial_unfreeze)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=cfg.lr_finetune,
                    weight_decay=cfg.weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=2
                )
                mode_txt = "parcial (capas profundas)" if cfg.partial_unfreeze else "completo"
                self._log(
                    f"Fase 2 (Fine-Tuning {mode_txt}): descongelando backbone (lr={cfg.lr_finetune})."
                )

            ep_start = time.time()
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for images, labels in train_loader:
                if self.should_stop():
                    break
                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                logits, _ = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item()) * images.size(0)
                preds = logits.argmax(dim=1)
                running_correct += int((preds == labels).sum().item())
                running_total += int(images.size(0))

            train_loss = running_loss / max(running_total, 1)
            train_acc = running_correct / max(running_total, 1)
            val_loss, val_acc, _, _ = self._evaluate(model, val_loader, criterion)
            scheduler.step(val_loss)

            current_lr = float(optimizer.param_groups[0]["lr"])
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)

            improved = (val_acc > best_val_acc) or (
                np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss
            )
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            elapsed = time.time() - ep_start
            marker = " *mejor*" if improved else ""
            self._log(
                f"Época {epoch:02d}/{cfg.epochs:02d} ({elapsed:.1f}s) | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={current_lr:.2e}{marker}"
            )

            if self.on_epoch_end:
                self.on_epoch_end(
                    {
                        "epoch": epoch,
                        "total_epochs": cfg.epochs,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "lr": current_lr,
                        "improved": improved,
                    }
                )

            if epochs_without_improvement >= cfg.early_stopping_patience and epoch > warmup_epochs:
                self._log(
                    f"Early stopping activado tras {cfg.early_stopping_patience} épocas sin mejora."
                )
                break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        # Evaluación final en validation y (si existe) en test
        val_loss, val_acc, val_true, val_pred = self._evaluate(model, val_loader, criterion)
        eval_split_name = "validation"
        eval_true, eval_pred = val_true, val_pred

        metrics: dict = {
            "best_val_acc": round(float(val_acc), 4),
            "best_val_loss": round(float(val_loss), 4),
            "total_time_sec": round(time.time() - start_time, 1),
            "device": str(self.device),
        }

        if test_ds is not None and len(test_ds) > 0:
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
            test_loss, test_acc, test_true, test_pred = self._evaluate(model, test_loader, criterion)
            metrics["test_acc"] = round(float(test_acc), 4)
            metrics["test_loss"] = round(float(test_loss), 4)
            eval_split_name = "test"
            eval_true, eval_pred = test_true, test_pred
            self._log(f"\nEvaluación en TEST -> loss={test_loss:.4f} | acc={test_acc:.4f}")

        cm = confusion_matrix(eval_true, eval_pred, labels=list(range(len(class_names))))
        report_dict = classification_report(
            eval_true,
            eval_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        metrics["eval_split"] = eval_split_name
        metrics["macro_f1"] = round(float(report_dict["macro avg"]["f1-score"]), 4)
        metrics["classification_report"] = report_dict
        metrics["confusion_matrix"] = cm.tolist()

        save_checkpoint(
            model=model,
            class_names=class_names,
            output_path=best_model_path,
            image_size=cfg.image_size,
            history=history,
            metrics=metrics,
        )
        self._log(f"Modelo guardado en: {best_model_path}")

        curves_path = self._save_training_curves(history, output_dir / "training_curves.png")
        cm_path = self._save_confusion_matrix(
            cm, class_names, eval_split_name, output_dir / "confusion_matrix.png"
        )

        summary = {
            "config": asdict(cfg),
            "class_names": class_names,
            "model_path": str(best_model_path),
            "curves_path": str(curves_path),
            "confusion_matrix_path": str(cm_path),
            "history": history,
            "metrics": metrics,
        }
        summary_path = output_dir / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        self._log(f"Resumen de entrenamiento guardado en: {summary_path}")
        return summary

    @staticmethod
    def _save_training_curves(history: dict[str, list[float]], output_path: Path) -> Path:
        epochs = list(range(1, len(history["train_loss"]) + 1))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

        ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
        ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
        ax1.set_title("Pérdida por época")
        ax1.set_xlabel("Época")
        ax1.set_ylabel("Cross-Entropy Loss")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend()

        ax2.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
        ax2.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy")
        ax2.set_title("Exactitud por época")
        ax2.set_xlabel("Época")
        ax2.set_ylabel("Accuracy")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend()

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    @staticmethod
    def _save_confusion_matrix(
        cm: np.ndarray,
        class_names: list[str],
        split_name: str,
        output_path: Path,
    ) -> Path:
        side = max(5.5, min(13.0, len(class_names) * 0.55))
        fig, ax = plt.subplots(figsize=(side, side))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Clase real")
        ax.set_title(f"Matriz de confusión ({split_name})")

        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrenamiento de CNN (Transfer Learning) para el sistema CBIR de frutas y verduras."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Ruta raíz del dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/model"),
        help="Carpeta de salida para pesos y métricas.",
    )
    parser.add_argument(
        "--backbone",
        choices=SUPPORTED_BACKBONES,
        default="resnet18",
        help="Arquitectura base preentrenada.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Lista opcional de clases específicas para entrenar (desarrollo incremental).",
    )
    parser.add_argument(
        "--auto-k",
        type=int,
        default=None,
        help="Elegir automáticamente las k clases visualmente más distintas mediante EDA.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Número total de épocas.")
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=3,
        help="Épocas iniciales con backbone congelado.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Tamaño de lote.")
    parser.add_argument("--image-size", type=int, default=224, help="Resolución de entrada.")
    parser.add_argument("--lr-head", type=float, default=1e-3, help="Learning rate inicial.")
    parser.add_argument("--lr-finetune", type=float, default=2e-4, help="Learning rate fine-tuning.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Inicializar pesos aleatorios (útil para pruebas offline).",
    )
    args = parser.parse_args()

    cfg = TrainingConfig(
        dataset_root=str(args.dataset),
        output_dir=str(args.output_dir),
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
        selected_classes=args.classes,
        auto_distinct_k=args.auto_k,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr_head=args.lr_head,
        lr_finetune=args.lr_finetune,
    )
    trainer = CBIRTrainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
