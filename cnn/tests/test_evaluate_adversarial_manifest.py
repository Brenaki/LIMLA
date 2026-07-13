"""
Testes do loader por manifest do FGSM standalone (Issue #11, Marco M4).

`build_manifest_raw_test_loader` deve atacar apenas o split de TESTE do run
(paridade com o treino), em [0, 1] (Resize 224 → ToTensor, SEM Normalize), e não
a pasta inteira da qualidade. O script vive em `scripts/`, fora de `src`, por
isso é carregado por caminho (importlib). Só usa torch/torchvision/Pillow (ART é
lazy-import nos use_cases) → roda na CI enxuta.
"""

import importlib.util
from pathlib import Path

import torch
from PIL import Image

_CNN_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _CNN_ROOT / "scripts" / "evaluate_adversarial.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("_fgsm_eval", _SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _make_image(path: Path, color) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)


def _write_dataset(base: Path):
    """Cria q1/{classe}/{stem}.png + manifest.vls (3 train, 1 val, 2 test)."""
    stems = {
        "train": [("cane", "t1"), ("cane", "t2"), ("gatto", "t3")],
        "val": [("gatto", "v1")],
        "test": [("cane", "s1"), ("gatto", "s2")],
    }
    for refs in stems.values():
        for cls, stem in refs:
            _make_image(base / "q1" / cls / f"{stem}.png", (100, 120, 140))

    def _refs(split):
        return ", ".join(f'"{cls}/{stem}"' for cls, stem in stems[split])

    manifest = base / "manifest.vls"
    manifest.write_text(
        "\n".join([
            "[[quality]]",
            "id = 1",
            'kind = "jpeg"',
            'path = "q1"',
            "quality_factor = 1",
            "",
            "[[run]]",
            "id = 1",
            f"train = [{_refs('train')}]",
            f"val = [{_refs('val')}]",
            f"test = [{_refs('test')}]",
            "",
        ]),
        encoding="utf-8",
    )
    return manifest


def test_fgsm_manifest_loader_uses_only_test_split(tmp_path):
    manifest = _write_dataset(tmp_path)
    loader = script.build_manifest_raw_test_loader(
        str(tmp_path), str(manifest), "1",
        split_id=1, batch_size=2, num_workers=0,
    )
    # Split de teste tem 2 amostras (não as 6 do dataset inteiro).
    assert len(loader.dataset) == 2
    assert sorted(loader.dataset.classes) == ["cane", "gatto"]


def test_fgsm_manifest_loader_yields_unit_range_tensors(tmp_path):
    manifest = _write_dataset(tmp_path)
    loader = script.build_manifest_raw_test_loader(
        str(tmp_path), str(manifest), "1",
        split_id=1, batch_size=2, num_workers=0,
    )
    images, labels = next(iter(loader))
    assert images.shape == (2, 3, 224, 224)   # Resize 224, sem Normalize
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert labels.dtype == torch.int64


def test_parse_epsilons_integer_numerators_are_over_255():
    # "1" deve virar 1/255 (não 1.0 = escala cheia). Some a antiga linha lixo eps=255.
    assert script.parse_epsilons("1,2,4,8") == [1 / 255, 2 / 255, 4 / 255, 8 / 255]


def test_parse_epsilons_keeps_subunit_fractions_literal():
    # Frações < 1 já vêm normalizadas em [0, 1] — mantidas como estão.
    assert script.parse_epsilons("0.03,0.5") == [0.03, 0.5]
