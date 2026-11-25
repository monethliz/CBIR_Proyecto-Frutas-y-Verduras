from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _inspect_single_image(
    path: Path, compute_histogram: bool
) -> tuple[bool, tuple[int, int] | None, np.ndarray | None, str]:
    """Abre y valida una sola imagen en un paso (con decodificación rápida para JPEG)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(path) as img:
                orig_size = img.size
                if compute_histogram:
                    # Decodificación rápida para JPEG de alta resolución
                    if img.format == "JPEG":
                        img.draft("RGB", (128, 128))
                    rgb = img.convert("RGB")
                    hsv = rgb.resize((64, 64), Image.Resampling.BILINEAR).convert("HSV")
                    arr = np.asarray(hsv, dtype=np.float32)
                    h_bin = np.clip((arr[:, :, 0] / 256.0 * 16).astype(int), 0, 15)
                    s_bin = np.clip((arr[:, :, 1] / 256.0 * 4).astype(int), 0, 3)
                    v_bin = np.clip((arr[:, :, 2] / 256.0 * 4).astype(int), 0, 3)
                    idx = (h_bin * 16 + s_bin * 4 + v_bin).ravel()
                    hist = np.bincount(idx, minlength=256).astype(np.float32)
                    norm = float(np.linalg.norm(hist))
                    hist = (hist / norm) if norm > 0 else None
                    return True, orig_size, hist, str(path)
                else:
                    img.verify()
                    return True, orig_size, None, str(path)
    except Exception:
        return False, None, None, str(path)


def _is_image_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in VALID_IMAGE_EXTS


def resolve_dataset_splits(dataset_root: Path) -> dict[str, Path]:
    """Detecta las carpetas train / validation (o val) / test dentro de dataset_root."""
    dataset_root = Path(dataset_root)
    splits: dict[str, Path] = {}

    candidates = {
        "train": ["train", "Train", "training", "Training"],
        "validation": ["validation", "Validation", "val", "Val"],
        "test": ["test", "Test", "testing", "Testing"],
    }
    for split_name, names in candidates.items():
        for cand in names:
            p = dataset_root / cand
            if p.is_dir():
                splits[split_name] = p
                break
    return splits


def inspect_split(
    split_dir: Path,
    compute_histograms: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    """Inspecciona una partición (train/validation/test) buscando corruptos, conteos e histogramas HSV."""
    split_dir = Path(split_dir)
    classes = sorted([p.name for p in split_dir.iterdir() if p.is_dir()])
    stats: dict[str, dict] = {}
    corrupt_files: list[str] = []
    widths: list[int] = []
    heights: list[int] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx_cls, cls in enumerate(classes, start=1):
            cls_dir = split_dir / cls
            files = [p for p in cls_dir.iterdir() if _is_image_file(p)]
            valid_count = 0
            hsv_hists: list[np.ndarray] = []

            results = pool.map(
                lambda f: _inspect_single_image(f, compute_histograms),
                files,
            )
            for ok, size, hist, fstr in results:
                if ok and size is not None:
                    widths.append(size[0])
                    heights.append(size[1])
                    if hist is not None:
                        hsv_hists.append(hist)
                    valid_count += 1
                else:
                    corrupt_files.append(fstr)

            mean_hist = (
                np.mean(hsv_hists, axis=0) if hsv_hists else np.zeros(256, dtype=np.float32)
            )
            n = float(np.linalg.norm(mean_hist))
            if n > 0:
                mean_hist = mean_hist / n

            stats[cls] = {
                "count": valid_count,
                "mean_hist": mean_hist,
            }
            if progress_callback and (idx_cls % 3 == 0 or idx_cls == len(classes)):
                progress_callback(f"[{split_dir.name}] Procesadas {idx_cls}/{len(classes)} clases...")

    size_summary = {}
    if widths:
        size_summary = {
            "min_width": int(min(widths)),
            "max_width": int(max(widths)),
            "mean_width": round(float(np.mean(widths)), 1),
            "min_height": int(min(heights)),
            "max_height": int(max(heights)),
            "mean_height": round(float(np.mean(heights)), 1),
        }

    return {
        "split_dir": str(split_dir),
        "num_classes": len(classes),
        "total_valid": int(sum(info["count"] for info in stats.values())),
        "classes": stats,
        "corrupt_files": corrupt_files,
        "size_summary": size_summary,
    }


def compute_visual_similarity_matrix(stats: dict[str, dict]) -> tuple[list[str], np.ndarray]:
    """Calcula la matriz de similitud del coseno entre los histogramas HSV promedio de cada clase."""
    names = [c for c, info in stats.items() if info["count"] > 0]
    if not names:
        return [], np.zeros((0, 0), dtype=np.float32)
    hists = np.stack([stats[c]["mean_hist"] for c in names], axis=0)
    sim_matrix = np.clip(hists @ hists.T, 0.0, 1.0)
    return names, sim_matrix


def suggest_distinct_subset(stats: dict[str, dict], k: int = 6) -> list[str]:
    """Sugiere k clases visualmente más distintas entre sí (algoritmo greedy max-min)."""
    names, sim_matrix = compute_visual_similarity_matrix(stats)
    if len(names) <= k:
        return names

    # Elegir primero la clase con menor similitud promedio frente al resto
    avg_sim = (sim_matrix.sum(axis=1) - 1.0) / max(len(names) - 1, 1)
    selected = [int(np.argmin(avg_sim))]

    while len(selected) < k:
        best_candidate = None
        best_score = float("inf")
        for idx in range(len(names)):
            if idx in selected:
                continue
            # Minimizar la máxima similitud con las ya seleccionadas
            max_sim_to_selected = max(float(sim_matrix[idx, s]) for s in selected)
            if max_sim_to_selected < best_score:
                best_score = max_sim_to_selected
                best_candidate = idx
        if best_candidate is None:
            break
        selected.append(best_candidate)

    return [names[i] for i in selected]


def find_most_similar_pairs(stats: dict[str, dict], top_n: int = 10) -> list[tuple[str, str, float]]:
    """Identifica los pares de clases visualmente más parecidas (casos complejos para etapas posteriores)."""
    names, sim_matrix = compute_visual_similarity_matrix(stats)
    pairs: list[tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((names[i], names[j], float(sim_matrix[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_n]


def inspect_dataset(
    dataset_root: str | Path,
    k_distinct: int = 6,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    """Ejecuta el análisis exploratorio completo sobre train, validation y test."""
    dataset_root = Path(dataset_root)
    splits = resolve_dataset_splits(dataset_root)
    if "train" not in splits:
        raise FileNotFoundError(
            f"No se encontró carpeta 'train' dentro de {dataset_root}. "
            "Se esperaba la estructura train / validation / test."
        )

    split_reports: dict[str, dict] = {}
    for split_name, split_path in splits.items():
        compute_hist = split_name == "train"
        split_reports[split_name] = inspect_split(
            split_path,
            compute_histograms=compute_hist,
            progress_callback=progress_callback,
        )

    train_stats = split_reports["train"]["classes"]
    starter_subset = suggest_distinct_subset(train_stats, k=k_distinct)
    similar_pairs = find_most_similar_pairs(train_stats, top_n=10)
    names, sim_matrix = compute_visual_similarity_matrix(train_stats)

    return {
        "dataset_root": str(dataset_root.resolve()),
        "splits": split_reports,
        "starter_subset": starter_subset,
        "most_similar_pairs": similar_pairs,
        "similarity_names": names,
        "similarity_matrix": sim_matrix,
    }


def export_eda_report_json(report: dict, output_path: str | Path) -> Path:
    """Guarda el reporte de EDA en formato JSON (excluyendo arrays numpy pesados)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable_splits = {}
    for split_name, info in report["splits"].items():
        serializable_splits[split_name] = {
            "split_dir": info["split_dir"],
            "num_classes": info["num_classes"],
            "total_valid": info["total_valid"],
            "corrupt_count": len(info["corrupt_files"]),
            "corrupt_files": info["corrupt_files"],
            "size_summary": info["size_summary"],
            "class_counts": {cls: cinfo["count"] for cls, cinfo in info["classes"].items()},
        }

    payload = {
        "dataset_root": report["dataset_root"],
        "splits": serializable_splits,
        "starter_subset": report["starter_subset"],
        "most_similar_pairs": [
            {"class_a": a, "class_b": b, "hsv_similarity": round(sim, 4)}
            for a, b, sim in report["most_similar_pairs"]
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def save_eda_plots(report: dict, output_dir: str | Path) -> list[Path]:
    """Genera y guarda gráficas de distribución de clases y matriz de similitud visual HSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    train_classes = report["splits"]["train"]["classes"]
    sorted_items = sorted(train_classes.items(), key=lambda x: x[1]["count"], reverse=True)
    labels = [c for c, _ in sorted_items]
    counts = [info["count"] for _, info in sorted_items]

    # 1. Distribución de imágenes por clase en train
    fig_h = max(4.5, min(14.0, len(labels) * 0.32))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    starter_set = set(report["starter_subset"])
    colors = ["#2e86ab" if lbl in starter_set else "#95a5a6" for lbl in labels]
    ax.barh(labels[::-1], counts[::-1], color=colors[::-1])
    ax.set_xlabel("Número de imágenes válidas (train)")
    ax.set_title("Distribución de clases (azul = subconjunto inicial más distinguible)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    dist_path = output_dir / "eda_class_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    saved.append(dist_path)

    # 2. Mapa de calor de similitud visual (HSV)
    names = report["similarity_names"]
    sim_matrix = report["similarity_matrix"]
    if len(names) >= 2:
        side = max(6.0, min(14.0, len(names) * 0.38))
        fig, ax = plt.subplots(figsize=(side, side))
        im = ax.imshow(sim_matrix, cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title("Matriz de similitud visual HSV entre clases (train)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Similitud coseno")
        fig.tight_layout()
        sim_path = output_dir / "eda_visual_similarity.png"
        fig.savefig(sim_path, dpi=150)
        plt.close(fig)
        saved.append(sim_path)

    return saved


def print_eda_summary(report: dict) -> None:
    print("=" * 70)
    print(f"REPORTE EDA - Dataset: {report['dataset_root']}")
    print("=" * 70)

    for split_name, info in report["splits"].items():
        print(
            f"\n[{split_name.upper()}] Clases: {info['num_classes']} | "
            f"Imágenes válidas: {info['total_valid']} | "
            f"Corruptas: {len(info['corrupt_files'])}"
        )
        if info["size_summary"]:
            sz = info["size_summary"]
            print(
                f"  Resoluciones -> Ancho: {sz['min_width']}..{sz['max_width']} "
                f"(prom {sz['mean_width']}) | Alto: {sz['min_height']}..{sz['max_height']} "
                f"(prom {sz['mean_height']})"
            )
        if info["corrupt_files"]:
            print("  Primeros archivos corruptos:")
            for cf in info["corrupt_files"][:10]:
                print("   -", cf)

    train_classes = report["splits"]["train"]["classes"]
    print("\nConteo por clase en TRAIN (menor a mayor):")
    for cls, info in sorted(train_classes.items(), key=lambda x: x[1]["count"]):
        val_c = (
            report["splits"]["validation"]["classes"].get(cls, {}).get("count", 0)
            if "validation" in report["splits"]
            else "-"
        )
        test_c = (
            report["splits"]["test"]["classes"].get(cls, {}).get("count", 0)
            if "test" in report["splits"]
            else "-"
        )
        print(f"  {cls:25s}: train={info['count']:4d} | val={str(val_c):>4s} | test={str(test_c):>4s}")

    print(f"\nSubconjunto inicial sugerido ({len(report['starter_subset'])} clases más distinguibles):")
    for c in report["starter_subset"]:
        print(f"  * {c}")

    if report["most_similar_pairs"]:
        print("\nPares de clases visualmente más parecidos (casos complejos):")
        for a, b, sim in report["most_similar_pairs"][:8]:
            print(f"  - {a} <-> {b}  (similitud HSV: {sim:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Análisis Exploratorio de Datos (EDA) para el clasificador CBIR de frutas y verduras."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Ruta raíz del dataset que contiene train / validation / test.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=6,
        help="Cantidad de clases visualmente distintas a sugerir para inicio incremental (default: 6).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/eda"),
        help="Carpeta donde guardar el JSON y gráficas del EDA.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="No generar gráficas PNG.",
    )
    args = parser.parse_args()

    report = inspect_dataset(
        args.dataset,
        k_distinct=args.k,
        progress_callback=lambda msg: print(msg, flush=True),
    )
    print_eda_summary(report)

    json_path = export_eda_report_json(report, args.output_dir / "eda_report.json")
    print(f"\nReporte JSON guardado en: {json_path}")

    if not args.no_plots:
        plots = save_eda_plots(report, args.output_dir)
        for p in plots:
            print(f"Gráfica guardada en: {p}")


if __name__ == "__main__":
    main()
