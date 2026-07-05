"""
Testes da avaliação limpa isolada (Issue #9, decomposição do entry point).

Foco em `resolve_test_qualities`: comportamento de detecção de qualidades em
folder-mode e manifest-mode, extraído de `main_sacred.py` sem mudança de
comportamento (paridade de saída). O módulo `evaluate` é importável SEM Sacred —
requisito da decomposição — e o import de sklearn é adiado, então estes testes
rodam na CI enxuta (só torch/pillow).
"""

import subprocess
import sys
from pathlib import Path

from src.use_cases.evaluate import QualityEvaluation, resolve_test_qualities

_CNN_ROOT = Path(__file__).resolve().parents[1]


def _import_with_sacred_blocked(module: str) -> subprocess.CompletedProcess:
    """Importa `module` num processo onde `import sacred` falha explicitamente."""
    code = (
        "import builtins\n"
        "_real = builtins.__import__\n"
        "def _block(name, *a, **k):\n"
        "    if name == 'sacred' or name.startswith('sacred.'):\n"
        "        raise ImportError('sacred bloqueado no teste')\n"
        "    return _real(name, *a, **k)\n"
        "builtins.__import__ = _block\n"
        f"import {module}\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_CNN_ROOT),
        capture_output=True,
        text=True,
    )


# Manifest tipado mínimo: original + duas qualidades jpeg + um kind desconhecido
# (que deve ser ignorado por include_unknown=False, como no fluxo real).
MANIFEST_CONTENT = b"""
runs = 1

[[quality]]
id = 0
kind = "original"
path = "original"
quality_factor = 0

[[quality]]
id = 1
kind = "jpeg"
path = "q10"
quality_factor = 10

[[quality]]
id = 2
kind = "jpeg"
path = "q1"
quality_factor = 1

[[quality]]
id = 3
kind = "h264"
path = "h264-low"
quality_factor = 0

[[run]]
id = 1
train = ["cat/img001"]
val = ["cat/img002"]
test = ["cat/img003"]
"""


def test_module_imports_without_sacred():
    """A decomposição exige use cases importáveis sem Sacred."""
    result = _import_with_sacred_blocked("src.use_cases.evaluate")
    assert result.returncode == 0, result.stderr


def test_resolve_manifest_mode_lists_known_qualities(tmp_path):
    manifest = tmp_path / "manifest.vls"
    manifest.write_bytes(MANIFEST_CONTENT)

    qualities, original_dir = resolve_test_qualities(str(manifest), str(tmp_path))

    # Kind desconhecido ('h264') é filtrado; ordem preservada do manifest.
    assert qualities == ["original", "10", "1"]
    # Manifest-mode não usa diretório 'original' de folder-mode.
    assert original_dir is None


def test_resolve_folder_mode_detects_q_dirs_and_original(tmp_path):
    # q1/test, q10/test e original/test → detectados; q5 sem test é ignorado.
    for q in ("q1", "q10"):
        (tmp_path / q / "test").mkdir(parents=True)
    (tmp_path / "q5").mkdir()  # sem subpasta test → não entra
    (tmp_path / "original" / "test").mkdir(parents=True)

    qualities, original_dir = resolve_test_qualities("", str(tmp_path))

    # Numéricas ordenadas crescentes, 'original' ao final.
    assert qualities == ["1", "10", "original"]
    assert original_dir is not None
    assert original_dir.name == "original"


def test_resolve_folder_mode_without_original(tmp_path):
    (tmp_path / "q1" / "test").mkdir(parents=True)

    qualities, original_dir = resolve_test_qualities("", str(tmp_path))

    assert qualities == ["1"]
    assert original_dir is None


def test_quality_evaluation_dataclass_holds_results():
    ev = QualityEvaluation(
        test_quality="10",
        n_test=42,
        metrics={"loss": 0.5, "accuracy": 90.0},
        sklearn_metrics={"f1": 0.88},
    )
    assert ev.test_quality == "10"
    assert ev.n_test == 42
    assert ev.metrics["accuracy"] == 90.0
    assert ev.sklearn_metrics["f1"] == 0.88
