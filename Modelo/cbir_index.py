from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .cbir_model import FruitVegCBIRModel, load_checkpoint
from .dataset import FruitVegDataset, get_eval_transform, load_rgb_image, resolve_split_dirs


@dataclass
class MatchItem:
    path: str
    label: str
    similarity: float


@dataclass
class RetrievalResult:
    status: str  # "RECONOCIDO" o "FUERA_DE_DOMINIO"
    predicted_class: str | None
    top_class_raw: str
    confidence: float
    max_similarity: float
    centroid_similarity: float
    top_probabilities: list[tuple[str, float]]
    top_matches: list[MatchItem]
    ood_reason: str | None = None


class CBIRIndex:
    """
    Índice de recuperación por similitud visual (CBIR) + detección de imágenes Fuera de Dominio (OOD).
    Almacena embeddings normalizados de la galería de referencia y centroides por clase.
    """

    def __init__(
        self,
        embeddings: torch.Tensor,
        paths: list[str],
        labels: list[str],
        class_names: list[str],
        class_centroids: torch.Tensor,
        image_size: int = 224,
        min_confidence: float = 0.60,
        min_similarity: float = 0.55,
        min_centroid_similarity: float = 0.45,
    ) -> None:
        self.embeddings = F.normalize(embeddings.float().cpu(), p=2, dim=1)
        self.paths = list(paths)
        self.labels = list(labels)
        self.class_names = list(class_names)
        self.class_centroids = F.normalize(class_centroids.float().cpu(), p=2, dim=1)
        self.image_size = int(image_size)
        self.min_confidence = float(min_confidence)
        self.min_similarity = float(min_similarity)
        self.min_centroid_similarity = float(min_centroid_similarity)

    @classmethod
    @torch.no_grad()
    def build_from_dataset(
        cls,
        model: FruitVegCBIRModel,
        dataset_root: str | Path,
        class_names: list[str],
        image_size: int = 224,
        batch_size: int = 32,
        include_validation_in_gallery: bool = False,
        calibrate_ood: bool = True,
        device: torch.device | str | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> "CBIRIndex":
        log = on_log or (lambda msg: print(msg, flush=True))
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = model.to(device)
        model.eval()

        splits = resolve_split_dirs(dataset_root)
        if "train" not in splits:
            raise FileNotFoundError(f"No se encontró carpeta 'train' en {dataset_root}")

        gallery_dirs = [splits["train"]]
        if include_validation_in_gallery and "validation" in splits:
            gallery_dirs.append(splits["validation"])

        all_embeddings: list[torch.Tensor] = []
        all_paths: list[str] = []
        all_labels: list[str] = []
        all_label_idxs: list[int] = []

        transform = get_eval_transform(image_size)
        for gdir in gallery_dirs:
            ds = FruitVegDataset(
                gdir,
                transform=transform,
                selected_classes=class_names,
                validate_images=False,
                return_path=True,
            )
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
            log(f"Extrayendo embeddings de galería ({gdir.name}: {len(ds)} imágenes)...")
            for images, labels, paths in loader:
                images = images.to(device)
                _, embs = model(images)
                all_embeddings.append(embs.cpu())
                all_paths.extend(list(paths))
                for lbl_idx in labels.tolist():
                    all_label_idxs.append(lbl_idx)
                    all_labels.append(class_names[lbl_idx])

        embeddings = torch.cat(all_embeddings, dim=0)
        embeddings = F.normalize(embeddings, p=2, dim=1)

        # Calcular centroides L2-normalizados por clase
        feat_dim = embeddings.shape[1]
        centroids = torch.zeros((len(class_names), feat_dim), dtype=torch.float32)
        label_idx_tensor = torch.tensor(all_label_idxs, dtype=torch.long)
        for c_idx in range(len(class_names)):
            mask = label_idx_tensor == c_idx
            if mask.any():
                c_vec = embeddings[mask].mean(dim=0)
                centroids[c_idx] = F.normalize(c_vec.unsqueeze(0), p=2, dim=1).squeeze(0)

        index = cls(
            embeddings=embeddings,
            paths=all_paths,
            labels=all_labels,
            class_names=class_names,
            class_centroids=centroids,
            image_size=image_size,
        )

        # Calibración automática de umbrales OOD usando validation (si existe)
        if calibrate_ood and "validation" in splits:
            index.calibrate_ood_thresholds(
                model=model,
                val_dir=splits["validation"],
                batch_size=batch_size,
                device=device,
                on_log=log,
            )

        return index

    @torch.no_grad()
    def calibrate_ood_thresholds(
        self,
        model: FruitVegCBIRModel,
        val_dir: str | Path,
        batch_size: int = 32,
        percentile: float = 5.0,
        device: torch.device | str | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> dict[str, float]:
        """
        Estima umbrales OOD a partir del percentil inferior de muestras correctamente clasificadas
        en validación, aplicando márgenes de seguridad razonables.
        """
        log = on_log or (lambda msg: print(msg, flush=True))
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = model.to(device)
        model.eval()

        ds = FruitVegDataset(
            val_dir,
            transform=get_eval_transform(self.image_size),
            selected_classes=self.class_names,
            validate_images=False,
        )
        if len(ds) == 0:
            return self.get_thresholds()

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        confs: list[float] = []
        max_sims: list[float] = []
        centroid_sims: list[float] = []

        for images, labels in loader:
            images = images.to(device)
            logits, embs = model(images)
            probs = F.softmax(logits, dim=1).cpu()
            embs_cpu = embs.cpu()

            top_probs, preds = probs.max(dim=1)
            sims_gallery_all = torch.matmul(embs_cpu, self.embeddings.T)
            # Evitar que duplicados exactos (sim > 0.995) entre train y val inflen el umbral
            sims_no_dup = sims_gallery_all.masked_fill(sims_gallery_all > 0.995, -1.0)
            sims_gallery = sims_no_dup.max(dim=1).values
            fallback_sims = sims_gallery_all.max(dim=1).values
            sims_gallery = torch.where(sims_gallery > 0, sims_gallery, fallback_sims)

            sims_centroid = torch.matmul(embs_cpu, self.class_centroids.T)

            for i in range(len(labels)):
                if int(preds[i]) == int(labels[i]):
                    confs.append(float(top_probs[i]))
                    max_sims.append(float(sims_gallery[i]))
                    centroid_sims.append(float(sims_centroid[i, int(preds[i])]))

        if len(confs) >= 5:
            # Márgenes pensados para generalizar a fotos externas (no solo el mismo dataset)
            self.min_confidence = float(np.clip(np.percentile(confs, percentile) - 0.15, 0.45, 0.70))
            self.min_similarity = float(
                np.clip(np.percentile(max_sims, percentile) - 0.08, 0.55, 0.75)
            )
            self.min_centroid_similarity = float(
                np.clip(np.percentile(centroid_sims, percentile) - 0.08, 0.50, 0.70)
            )
            log(
                "Umbrales OOD calibrados con validación -> "
                f"confianza >= {self.min_confidence:.2f}, "
                f"similitud_galería >= {self.min_similarity:.2f}, "
                f"similitud_centroide >= {self.min_centroid_similarity:.2f}"
            )
        return self.get_thresholds()

    def get_thresholds(self) -> dict[str, float]:
        return {
            "min_confidence": round(self.min_confidence, 4),
            "min_similarity": round(self.min_similarity, 4),
            "min_centroid_similarity": round(self.min_centroid_similarity, 4),
        }

    def save(self, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embeddings": self.embeddings,
            "paths": self.paths,
            "labels": self.labels,
            "class_names": self.class_names,
            "class_centroids": self.class_centroids,
            "image_size": self.image_size,
            "min_confidence": self.min_confidence,
            "min_similarity": self.min_similarity,
            "min_centroid_similarity": self.min_centroid_similarity,
        }
        torch.save(payload, output_path)
        return output_path

    @classmethod
    def load(cls, index_path: str | Path) -> "CBIRIndex":
        payload = torch.load(Path(index_path), map_location="cpu", weights_only=False)
        return cls(
            embeddings=payload["embeddings"],
            paths=payload["paths"],
            labels=payload["labels"],
            class_names=payload["class_names"],
            class_centroids=payload["class_centroids"],
            image_size=payload.get("image_size", 224),
            min_confidence=payload.get("min_confidence", 0.60),
            min_similarity=payload.get("min_similarity", 0.55),
            min_centroid_similarity=payload.get("min_centroid_similarity", 0.45),
        )

    @torch.no_grad()
    def query(
        self,
        model: FruitVegCBIRModel,
        image_path: str | Path,
        top_k: int = 5,
        min_confidence: float | None = None,
        min_similarity: float | None = None,
        min_centroid_similarity: float | None = None,
        device: torch.device | str | None = None,
    ) -> RetrievalResult:
        """Clasifica una imagen de consulta, recupera las top-k más parecidas y evalúa si es OOD."""
        device = torch.device(device or next(model.parameters()).device)
        model.eval()

        img = load_rgb_image(image_path)
        tensor = get_eval_transform(self.image_size)(img).unsqueeze(0).to(device)

        logits, emb = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()
        emb_cpu = emb.squeeze(0).cpu()

        max_prob, pred_idx = torch.max(probs, dim=0)
        pred_idx_int = int(pred_idx)
        confidence = float(max_prob)
        top_class_raw = self.class_names[pred_idx_int]

        # Top-3 probabilidades para mostrar en consola / interfaz
        k_probs = min(3, len(self.class_names))
        p_vals, p_idxs = torch.topk(probs, k=k_probs)
        top_probabilities = [
            (self.class_names[int(i)], float(v)) for i, v in zip(p_idxs.tolist(), p_vals.tolist())
        ]

        # Similitud coseno contra la galería de referencia
        sims = torch.matmul(self.embeddings, emb_cpu)
        k_ret = min(top_k, len(self.paths))
        top_vals, top_idxs = torch.topk(sims, k=k_ret)
        top_matches = [
            MatchItem(
                path=self.paths[idx],
                label=self.labels[idx],
                similarity=float(sim),
            )
            for idx, sim in zip(top_idxs.tolist(), top_vals.tolist())
        ]
        max_sim = top_matches[0].similarity if top_matches else 0.0
        centroid_sim = float(torch.dot(self.class_centroids[pred_idx_int], emb_cpu))

        th_conf = self.min_confidence if min_confidence is None else min_confidence
        th_sim = self.min_similarity if min_similarity is None else min_similarity
        th_cent = (
            self.min_centroid_similarity
            if min_centroid_similarity is None
            else min_centroid_similarity
        )

        reasons: list[str] = []
        if confidence < th_conf:
            reasons.append(f"confianza baja ({confidence:.2%} < {th_conf:.2%})")
        if max_sim < th_sim:
            reasons.append(f"baja similitud con galería ({max_sim:.3f} < {th_sim:.3f})")
        if centroid_sim < th_cent:
            reasons.append(f"lejos del centroide de '{top_class_raw}' ({centroid_sim:.3f} < {th_cent:.3f})")

        # Consenso CBIR: si la galería respalda fuertemente la clase predicha (>=60% de los top-K),
        # evitamos falsos rechazos en fotos externas difíciles donde solo baja un poco la confianza.
        same_class_ratio = (
            sum(1 for m in top_matches if m.label == top_class_raw) / max(len(top_matches), 1)
        )
        strong_cbir_consensus = (
            min_confidence is None
            and min_similarity is None
            and min_centroid_similarity is None
            and confidence >= max(0.45, th_conf - 0.15)
            and max_sim >= th_sim
            and centroid_sim >= th_cent
            and same_class_ratio >= 0.60
        )

        if reasons and not strong_cbir_consensus:
            return RetrievalResult(
                status="FUERA_DE_DOMINIO",
                predicted_class=None,
                top_class_raw=top_class_raw,
                confidence=confidence,
                max_similarity=max_sim,
                centroid_similarity=centroid_sim,
                top_probabilities=top_probabilities,
                top_matches=top_matches,
                ood_reason="; ".join(reasons),
            )

        return RetrievalResult(
            status="RECONOCIDO",
            predicted_class=top_class_raw,
            top_class_raw=top_class_raw,
            confidence=confidence,
            max_similarity=max_sim,
            centroid_similarity=centroid_sim,
            top_probabilities=top_probabilities,
            top_matches=top_matches,
            ood_reason=None,
        )


def print_retrieval_result(image_path: str | Path, res: RetrievalResult) -> None:
    print("=" * 70)
    print(f"CONSULTA CBIR: {image_path}")
    print("=" * 70)
    print(f"Estado          : {res.status}")
    if res.status == "RECONOCIDO":
        print(f"Clase predicha  : {res.predicted_class} (confianza: {res.confidence:.2%})")
    else:
        print(f"Clase más cercana: {res.top_class_raw} (confianza: {res.confidence:.2%})")
        print(f"Motivo OOD      : {res.ood_reason}")
    print(
        f"Similitudes     : galería_max={res.max_similarity:.4f} | "
        f"centroide={res.centroid_similarity:.4f}"
    )
    print("\nTop probabilidades:")
    for cls, p in res.top_probabilities:
        print(f"  - {cls:20s}: {p:.2%}")
    print("\nImágenes más similares recuperadas:")
    for rank, m in enumerate(res.top_matches, start=1):
        print(f"  #{rank} [{m.label}] sim={m.similarity:.4f} -> {m.path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construcción del índice CBIR y consultas por similitud desde consola."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Construir el índice de embeddings de la galería.")
    p_build.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best_model.pt"))
    p_build.add_argument("--dataset", type=Path, required=True)
    p_build.add_argument("--output", type=Path, default=Path("artifacts/model/gallery_index.pt"))
    p_build.add_argument("--batch-size", type=int, default=32)
    p_build.add_argument("--include-val", action="store_true")
    p_build.add_argument("--no-calibrate", action="store_true")

    p_query = sub.add_parser("query", help="Consultar una imagen contra el índice CBIR.")
    p_query.add_argument("--checkpoint", type=Path, default=Path("artifacts/model/best_model.pt"))
    p_query.add_argument("--index", type=Path, default=Path("artifacts/model/gallery_index.pt"))
    p_query.add_argument("--image", type=Path, required=True)
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.add_argument("--min-confidence", type=float, default=None)
    p_query.add_argument("--min-similarity", type=float, default=None)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.command == "build":
        model, meta = load_checkpoint(args.checkpoint, device=device)
        index = CBIRIndex.build_from_dataset(
            model=model,
            dataset_root=args.dataset,
            class_names=meta["class_names"],
            image_size=meta.get("image_size", 224),
            batch_size=args.batch_size,
            include_validation_in_gallery=args.include_val,
            calibrate_ood=not args.no_calibrate,
            device=device,
        )
        out = index.save(args.output)
        print(f"Índice CBIR guardado en: {out} ({len(index.paths)} imágenes indexadas)")

    elif args.command == "query":
        model, _ = load_checkpoint(args.checkpoint, device=device)
        index = CBIRIndex.load(args.index)
        res = index.query(
            model=model,
            image_path=args.image,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            min_similarity=args.min_similarity,
            device=device,
        )
        print_retrieval_result(args.image, res)


if __name__ == "__main__":
    main()
