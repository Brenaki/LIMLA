"""
Testes para manifest_dataset.py.
Verifica carregamento correto de imagens por split/run a partir do manifest.vls.
"""

import pytest
from PIL import Image

from src.data.manifest_dataset import ManifestDataset, get_run, load_manifest
from src.data.quality_paths import manifest_quality_values


MANIFEST_CONTENT = b"""
runs = 2

[[quality]]
id = 0
kind = "original"
path = "original"
quality_factor = 0

[[quality]]
id = 1
kind = "jpeg"
path = "q1"
quality_factor = 1

[[quality]]
id = 2
kind = "jpeg"
path = "q5"
quality_factor = 5

[[quality]]
id = 3
kind = "h264"
path = "h264-low"
quality_factor = 0

[[run]]
id = 1
train = ["cat/img001", "cat/img002", "dog/img001"]
val = ["cat/img003"]
test = ["cat/img004", "dog/img002"]

[[run]]
id = 2
train = ["cat/img003", "cat/img004", "dog/img002"]
val = ["cat/img001"]
test = ["cat/img002", "dog/img001"]
"""


@pytest.fixture
def manifest_file(tmp_path):
    """Cria manifest.vls temporário."""
    path = tmp_path / "manifest.vls"
    path.write_bytes(MANIFEST_CONTENT)
    return str(path)


@pytest.fixture
def compressed_dir(tmp_path):
    """
    Cria estrutura de diretórios flat: {quality}/{class}/{stem}.jpg
    """
    classes = {"cat": ["img001", "img002", "img003", "img004"],
               "dog": ["img001", "img002"]}
    qualities = [1, 5]

    for cls, stems in classes.items():
        class_dir = tmp_path / "original" / cls
        class_dir.mkdir(parents=True)
        for stem in stems:
            img = Image.new("RGB", (10, 10), color=(100, 150, 200))
            img.save(class_dir / f"{stem}.png")

    for q in qualities:
        for cls, stems in classes.items():
            class_dir = tmp_path / f"q{q}" / cls
            class_dir.mkdir(parents=True)
            for stem in stems:
                img = Image.new("RGB", (10, 10), color=(100, 150, 200))
                img.save(class_dir / f"{stem}.jpg")

    return str(tmp_path)


# --- load_manifest ---

def test_load_manifest_qualities(manifest_file):
    m = load_manifest(manifest_file)
    assert manifest_quality_values(m) == ["original", 1, 5, "h264-low"]


def test_load_manifest_unknown_kind_does_not_break_known_quality(manifest_file, compressed_dir):
    ds = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=5,
        split="train",
        run_id=1,
    )
    assert len(ds) == 3


def test_load_manifest_run_count(manifest_file):
    m = load_manifest(manifest_file)
    assert len(m["run"]) == 2


# --- get_run ---

def test_get_run_correct_id(manifest_file):
    m = load_manifest(manifest_file)
    run = get_run(m, 1)
    assert run["id"] == 1
    assert "cat/img001" in run["train"]


def test_get_run_different_splits(manifest_file):
    m = load_manifest(manifest_file)
    r1 = get_run(m, 1)
    r2 = get_run(m, 2)
    assert r1["train"] != r2["train"]


def test_get_run_invalid_id_raises(manifest_file):
    m = load_manifest(manifest_file)
    with pytest.raises(ValueError, match="99"):
        get_run(m, 99)


# --- ManifestDataset ---

def test_manifest_dataset_train_count(manifest_file, compressed_dir):
    ds = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=1,
        split="train",
        run_id=1,
    )
    # run 1 train has 3 entries: cat/img001, cat/img002, dog/img001
    assert len(ds) == 3


def test_manifest_dataset_val_count(manifest_file, compressed_dir):
    ds = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=1,
        split="val",
        run_id=1,
    )
    assert len(ds) == 1


def test_manifest_dataset_loads_original_png(manifest_file, compressed_dir):
    ds = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality="original",
        split="train",
        run_id=1,
    )

    assert len(ds) == 3
    assert all(path.endswith(".png") for path, _ in ds.samples)


def test_manifest_dataset_detects_classes(manifest_file, compressed_dir):
    ds = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=1,
        split="train",
        run_id=1,
    )
    assert set(ds.get_classes()) == {"cat", "dog"}


def test_manifest_dataset_run2_differs(manifest_file, compressed_dir):
    ds1 = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=1,
        split="train",
        run_id=1,
    )
    ds2 = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=1,
        split="train",
        run_id=2,
    )
    paths1 = {s[0] for s in ds1.samples}
    paths2 = {s[0] for s in ds2.samples}
    assert paths1 != paths2, "Runs diferentes devem ter splits diferentes"


def test_manifest_dataset_returns_tensor(manifest_file, compressed_dir):
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    ds = ManifestDataset(
        data_dir=compressed_dir,
        manifest_path=manifest_file,
        quality=1,
        split="train",
        run_id=1,
        transform=transform,
    )
    img, label = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 32, 32)
    assert isinstance(label, int)
