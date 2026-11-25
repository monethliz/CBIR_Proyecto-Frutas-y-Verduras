from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

from .eda import VALID_IMAGE_EXTS, resolve_dataset_splits

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_split_dirs(dataset_root: str | Path) -> dict[str, Path]:
    """Alias público para localizar train / validation / test en el dataset."""
    return resolve_dataset_splits(Path(dataset_root))


def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """Transformaciones con Data Augmentation (rotaciones, recortes, brillo/contraste)."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Transformaciones deterministas para validación, prueba e inferencia."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_rgb_image(path: str | Path, draft_size: int = 512) -> Image.Image:
    """Abre una imagen manejando paletas/transparencias y acelerando JPEG de alta resolución."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as img:
            if img.format == "JPEG" and max(img.size) > draft_size * 2:
                img.draft("RGB", (draft_size, draft_size))
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                return background
            return img.convert("RGB")


class FruitVegDataset(Dataset):
    """Dataset de imágenes organizado por subcarpetas de clase, con soporte para subconjuntos."""

    def __init__(
        self,
        split_dir: str | Path,
        transform=None,
        selected_classes: Sequence[str] | None = None,
        validate_images: bool = False,
        return_path: bool = False,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.transform = transform
        self.return_path = return_path

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"No existe la carpeta del split: {self.split_dir}")

        available_classes = sorted([p.name for p in self.split_dir.iterdir() if p.is_dir()])
        if selected_classes is not None:
            requested = list(dict.fromkeys(selected_classes))
            missing = [c for c in requested if c not in available_classes]
            if missing:
                raise ValueError(
                    f"Las siguientes clases no existen en {self.split_dir}: {missing}"
                )
            self.classes = sorted(requested)
        else:
            self.classes = available_classes

        self.class_to_idx: dict[str, int] = {cls: i for i, cls in enumerate(self.classes)}
        self.samples: list[tuple[Path, int]] = []
        self.skipped_files: list[str] = []

        for cls in self.classes:
            cls_dir = self.split_dir / cls
            label = self.class_to_idx[cls]
            files = sorted(
                [
                    p
                    for p in cls_dir.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() in VALID_IMAGE_EXTS
                ]
            )
            for f in files:
                if validate_images:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            with Image.open(f) as img:
                                img.verify()
                    except Exception:
                        self.skipped_files.append(str(f))
                        continue
                self.samples.append((f, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        img = load_rgb_image(path)
        if self.transform is not None:
            img = self.transform(img)
        if self.return_path:
            return img, label, str(path)
        return img, label
