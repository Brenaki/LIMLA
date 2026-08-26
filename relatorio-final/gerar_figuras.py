#!/usr/bin/env python3
"""Gera, sem dependências Python externas, as figuras do relatório final LIMLA.

As agregações do Animals-10 e dos experimentos adversariais são calculadas a
partir dos CSVs versionados no repositório. Os quatro agregados limpos do
Imagenette são preservados a partir de docs/i18n/pt/cross-stage-synthesis.md,
pois o CSV limpo desse benchmark foi arquivado após a consolidação do ciclo.
"""

from __future__ import annotations

import base64
import csv
import html
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figuras"

QUALITY_ORDER = ["original", "10", "5", "1"]
QUALITY_LABELS = {
    "original": "Original",
    "10": "Q10",
    "5": "Q5",
    "1": "Q1",
}
MODEL_ORDER = ["MobileNetV2", "VGG16", "VGG19"]
SCENARIO_ORDER = ["A", "B", "C"]

COLORS = {
    "blue": "#245C8A",
    "orange": "#D97925",
    "green": "#3A7D5D",
    "red": "#B84A46",
    "purple": "#72558A",
    "gray": "#66717A",
    "light_gray": "#E7EBEE",
    "dark": "#20272D",
    "white": "#FFFFFF",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        raise ValueError("Não é possível calcular a média de um conjunto vazio")
    return statistics.fmean(materialized)


def clean_animals_rows() -> list[dict[str, str]]:
    rows = read_csv(ROOT / "cnn" / "tabela_resultados.csv")
    selected = [
        row
        for row in rows
        if row["split"] == "test"
        and row["epoch_type"] == "best"
        and row["metric"] == "accuracy"
    ]
    assert len(selected) == 240, f"Esperadas 240 avaliações limpas, obtidas {len(selected)}"
    assert {row["model"] for row in selected} == set(MODEL_ORDER)
    assert {row["data_order_id"] for row in selected} == {"0", "1", "2", "3", "4"}
    return selected


def aggregate_clean_animals(rows: Sequence[dict[str, str]]) -> tuple[dict[str, float], dict[str, float]]:
    homogeneous: dict[str, float] = {}
    for quality in QUALITY_ORDER:
        values = [
            float(row["value"])
            for row in rows
            if row["train_quality"] == quality and row["test_quality"] == quality
        ]
        assert len(values) == 15
        homogeneous[quality] = mean(values)

    selected_pairs = {
        "original-original": ("original", "original"),
        "original-q1": ("original", "1"),
        "q1-q1": ("1", "1"),
        "q1-original": ("1", "original"),
    }
    shifts: dict[str, float] = {}
    for label, (train_quality, test_quality) in selected_pairs.items():
        values = [
            float(row["value"])
            for row in rows
            if row["train_quality"] == train_quality
            and row["test_quality"] == test_quality
        ]
        assert len(values) == 15
        shifts[label] = mean(values)
    return homogeneous, shifts


def validate_animals_stability(rows: Sequence[dict[str, str]]) -> tuple[float, float]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["train_quality"], row["test_quality"])].append(
            float(row["value"])
        )
    assert len(grouped) == 48
    deviations = [statistics.pstdev(values) for values in grouped.values()]
    average = mean(deviations)
    maximum = max(deviations)
    assert round(average, 2) == 1.04
    assert round(maximum, 2) == 4.10
    return average, maximum


def adversarial_rows(path: Path, expected: int) -> list[dict[str, str]]:
    rows = read_csv(path)
    assert len(rows) == expected, f"{path}: esperadas {expected} linhas, obtidas {len(rows)}"
    return rows


def aggregate_adversarial() -> tuple[
    dict[str, dict[str, dict[str, float]]],
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
]:
    dataset_files = {
        "Animals-10": (
            ROOT / "cnn" / "adversarial_fgsm.csv",
            ROOT / "cnn" / "adversarial_scenarios.csv",
        ),
        "Imagenette": (
            ROOT / "cnn" / "adversarial_fgsm_imagenette.csv",
            ROOT / "cnn" / "adversarial_scenarios_imagenette.csv",
        ),
    }
    scenario_values: dict[str, dict[str, dict[str, float]]] = {}
    jpeg_values: dict[str, dict[str, float]] = {}
    fgsm_values: dict[str, dict[str, dict[str, float]]] = {}

    for dataset, (fgsm_path, pgd_path) in dataset_files.items():
        fgsm = adversarial_rows(fgsm_path, 240)
        pgd = adversarial_rows(pgd_path, 840)

        scenario_values[dataset] = {}
        for scenario in SCENARIO_ORDER:
            scenario_values[dataset][scenario] = {}
            for model in MODEL_ORDER:
                values = [
                    float(row["robust_accuracy"])
                    for row in pgd
                    if row["scenario"] == scenario
                    and row["model"] == model
                    and int(float(row["epsilon_k255"])) == 4
                ]
                assert values
                scenario_values[dataset][scenario][model] = mean(values)

        jpeg_values[dataset] = {}
        for quality in ["10", "5", "1"]:
            values = [
                float(row["robust_accuracy"])
                for row in pgd
                if row["scenario"] == "A"
                and int(float(row["epsilon_k255"])) == 4
                and str(row["jpeg_quality"]) == quality
            ]
            assert values
            jpeg_values[dataset][quality] = mean(values)

        fgsm_values[dataset] = {}
        for quality in ["original", "1"]:
            fgsm_values[dataset][quality] = {}
            for model in MODEL_ORDER:
                values = [
                    float(row["robust_accuracy"])
                    for row in fgsm
                    if row["test_quality"] == quality
                    and row["model"] == model
                    and int(float(row["epsilon_k255"])) == 4
                ]
                assert len(values) == 5
                fgsm_values[dataset][quality][model] = mean(values)

    expected_scenarios = {
        "Animals-10": {
            "A": {"MobileNetV2": 50.91, "VGG16": 56.50, "VGG19": 58.29},
            "B": {"MobileNetV2": 14.09, "VGG16": 15.70, "VGG19": 16.11},
            "C": {"MobileNetV2": 5.82, "VGG16": 28.51, "VGG19": 29.33},
        },
        "Imagenette": {
            "A": {"MobileNetV2": 68.58, "VGG16": 62.58, "VGG19": 64.69},
            "B": {"MobileNetV2": 11.00, "VGG16": 19.46, "VGG19": 18.95},
            "C": {"MobileNetV2": 3.75, "VGG16": 40.72, "VGG19": 40.18},
        },
    }
    for dataset, scenarios in expected_scenarios.items():
        for scenario, models in scenarios.items():
            for model, expected in models.items():
                actual = scenario_values[dataset][scenario][model]
                assert abs(actual - expected) < 0.02, (dataset, scenario, model, actual, expected)

    return scenario_values, jpeg_values, fgsm_values


def xml(value: object) -> str:
    return html.escape(str(value), quote=True)


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    size: int = 24,
    anchor: str = "middle",
    weight: str = "normal",
    fill: str = COLORS["dark"],
    rotate: int | None = None,
) -> str:
    transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}"{transform}>{xml(text)}</text>'
    )


def svg_document(width: int, height: int, content: Sequence[str], description: str) -> str:
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                f'height="{height}" viewBox="0 0 {width} {height}">'
            ),
            f"<title>{xml(description)}</title>",
            f'<rect width="{width}" height="{height}" fill="{COLORS["white"]}"/>',
            *content,
            "</svg>",
        ]
    )


def add_y_axis(
    content: list[str],
    *,
    left: float,
    top: float,
    plot_height: float,
    plot_width: float,
    maximum: float,
    ticks: Sequence[float],
    label: str,
) -> None:
    bottom = top + plot_height
    content.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="{COLORS["dark"]}" stroke-width="2"/>'
    )
    content.append(
        f'<line x1="{left}" y1="{bottom}" x2="{left + plot_width}" y2="{bottom}" stroke="{COLORS["dark"]}" stroke-width="2"/>'
    )
    for tick in ticks:
        y = bottom - (tick / maximum) * plot_height
        content.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" '
            f'stroke="{COLORS["light_gray"]}" stroke-width="1"/>'
        )
        content.append(svg_text(left - 14, y + 7, f"{tick:g}", size=19, anchor="end"))
    content.append(svg_text(left - 70, top + plot_height / 2, label, size=22, rotate=-90))


def save_svg(name: str, width: int, height: int, content: Sequence[str], description: str) -> Path:
    path = FIGURES_DIR / f"{name}.svg"
    path.write_text(svg_document(width, height, content, description), encoding="utf-8")
    return path


def grouped_bar_chart(
    name: str,
    *,
    title: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
    y_label: str,
    maximum: float = 100.0,
    source: str,
    width: int = 1200,
    height: int = 760,
) -> Path:
    left, right, top, bottom_margin = 115.0, 45.0, 115.0, 155.0
    plot_width = width - left - right
    plot_height = height - top - bottom_margin
    bottom = top + plot_height
    content: list[str] = [svg_text(width / 2, 50, title, size=30, weight="bold")]
    add_y_axis(
        content,
        left=left,
        top=top,
        plot_height=plot_height,
        plot_width=plot_width,
        maximum=maximum,
        ticks=[0, 20, 40, 60, 80, 100] if maximum == 100 else [0, 1, 2, 3, 4, 5],
        label=y_label,
    )

    group_width = plot_width / len(categories)
    gap = 10.0
    total_bar_width = group_width * 0.78
    bar_width = min(82.0, (total_bar_width - gap * (len(series) - 1)) / len(series))
    for category_index, category in enumerate(categories):
        center = left + group_width * (category_index + 0.5)
        first_x = center - (len(series) * bar_width + (len(series) - 1) * gap) / 2
        for series_index, (_, values, color) in enumerate(series):
            value = float(values[category_index])
            bar_height = (value / maximum) * plot_height
            x = first_x + series_index * (bar_width + gap)
            y = bottom - bar_height
            content.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" '
                f'fill="{color}" rx="3"/>'
            )
            content.append(svg_text(x + bar_width / 2, y - 8, f"{value:.1f}", size=17))
        content.append(svg_text(center, bottom + 34, category, size=21))

    legend_y = height - 78
    legend_width = sum(45 + len(label) * 12 for label, _, _ in series)
    legend_x = max(left, (width - legend_width) / 2)
    for label, _, color in series:
        content.append(
            f'<rect x="{legend_x:.1f}" y="{legend_y - 17:.1f}" width="25" height="18" fill="{color}" rx="2"/>'
        )
        content.append(svg_text(legend_x + 34, legend_y, label, size=19, anchor="start"))
        legend_x += 45 + len(label) * 12
    content.append(svg_text(width / 2, height - 22, source, size=15, fill=COLORS["gray"]))
    return save_svg(name, width, height, content, title)


def plot_stability(animals_average: float, animals_maximum: float) -> Path:
    return grouped_bar_chart(
        "estabilidade_ordens",
        title="Variabilidade residual entre ordens de dados",
        categories=["Animals-10", "Imagenette"],
        series=[
            ("Desvio médio", [animals_average, 0.86], COLORS["blue"]),
            ("Desvio máximo", [animals_maximum, 3.41], COLORS["orange"]),
        ],
        y_label="Desvio-padrão da acurácia (p.p.)",
        maximum=5.0,
        source="Fonte: elaboração própria a partir dos resultados controlled-v1.",
    )


def plot_clean_accuracy(animals: dict[str, float]) -> Path:
    imagenette = {"original": 97.86, "10": 96.76, "5": 94.01, "1": 87.26}
    return grouped_bar_chart(
        "acuracia_limpa_homogenea",
        title="Acurácia limpa em condições homogêneas",
        categories=[QUALITY_LABELS[q] for q in QUALITY_ORDER],
        series=[
            ("Animals-10", [animals[q] for q in QUALITY_ORDER], COLORS["blue"]),
            ("Imagenette", [imagenette[q] for q in QUALITY_ORDER], COLORS["orange"]),
        ],
        y_label="Acurácia média (%)",
        source="Fonte: elaboração própria; média das três arquiteturas e cinco ordens.",
    )


def plot_domain_shift(animals: dict[str, float]) -> Path:
    imagenette = {
        "original-original": 97.86,
        "original-q1": 64.31,
        "q1-q1": 87.26,
        "q1-original": 90.99,
    }
    labels = ["Original→Original", "Original→Q1", "Q1→Q1", "Q1→Original"]
    keys = ["original-original", "original-q1", "q1-q1", "q1-original"]
    return grouped_bar_chart(
        "mudanca_dominio",
        title="Efeito da mudança de domínio entre treino e teste",
        categories=labels,
        series=[
            ("Animals-10", [animals[key] for key in keys], COLORS["blue"]),
            ("Imagenette", [imagenette[key] for key in keys], COLORS["orange"]),
        ],
        y_label="Acurácia média (%)",
        source="Fonte: elaboração própria; média das três arquiteturas e cinco ordens.",
        width=1380,
    )


def plot_scenarios(values: dict[str, dict[str, dict[str, float]]]) -> list[Path]:
    paths: list[Path] = []
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    for dataset in ["Animals-10", "Imagenette"]:
        series = []
        for model, color in zip(MODEL_ORDER, colors):
            series.append(
                (
                    model,
                    [values[dataset][scenario][model] for scenario in SCENARIO_ORDER],
                    color,
                )
            )
        paths.append(
            grouped_bar_chart(
                f"cenarios_pgd_{dataset.lower().replace('-', '_')}",
                title=f"Robustez por ordem ataque×compressão — {dataset}",
                categories=["A: ataque→JPEG", "B: JPEG→ataque", "C: cruzado"],
                series=series,
                y_label="Acurácia robusta média (%)",
                source="Fonte: elaboração própria; PGD, ε=4/255, protocolo controlled-v1.",
                width=1380,
            )
        )
    return paths


def plot_jpeg_defense(values: dict[str, dict[str, float]]) -> Path:
    qualities = ["10", "5", "1"]
    return grouped_bar_chart(
        "jpeg_pos_ataque",
        title="Qualidade JPEG aplicada após o ataque",
        categories=[QUALITY_LABELS[q] for q in qualities],
        series=[
            ("Animals-10", [values["Animals-10"][q] for q in qualities], COLORS["blue"]),
            ("Imagenette", [values["Imagenette"][q] for q in qualities], COLORS["orange"]),
        ],
        y_label="Acurácia robusta média (%)",
        source="Fonte: elaboração própria; cenário A, PGD, ε=4/255.",
    )


def plot_fgsm(values: dict[str, dict[str, dict[str, float]]]) -> list[Path]:
    paths: list[Path] = []
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    for dataset in ["Animals-10", "Imagenette"]:
        series = []
        for model, color in zip(MODEL_ORDER, colors):
            series.append(
                (
                    model,
                    [values[dataset][quality][model] for quality in ["original", "1"]],
                    color,
                )
            )
        paths.append(
            grouped_bar_chart(
                f"fgsm_arquiteturas_{dataset.lower().replace('-', '_')}",
                title=f"Robustez FGSM por arquitetura — {dataset}",
                categories=["Original", "Q1"],
                series=series,
                y_label="Acurácia robusta média (%)",
                source="Fonte: elaboração própria; FGSM, ε=4/255, validação técnica.",
            )
        )
    return paths


def extract_compression_example() -> Path:
    source_path = ROOT / "docs" / "i18n" / "pt" / "LIMLA_Victor_Cerqueira-Relatório_Semestral.md"
    prefix = "[image1]: <data:image/png;base64,"
    encoded: str | None = None
    with source_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(prefix):
                encoded = line[len(prefix) :].strip()
                if encoded.endswith(">"):
                    encoded = encoded[:-1]
                break
    if not encoded:
        raise RuntimeError(f"Imagem ilustrativa não encontrada em {source_path}")
    destination = FIGURES_DIR / "exemplo_compressao.png"
    destination.write_bytes(base64.b64decode(encoded, validate=True))
    return destination


def convert_svgs(svg_paths: Sequence[Path]) -> list[Path]:
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("rsvg-convert não encontrado; os SVGs foram gerados, mas faltam os PNGs")
    png_paths: list[Path] = []
    for svg_path in svg_paths:
        png_path = svg_path.with_suffix(".png")
        subprocess.run(
            [converter, "-w", "2400", "-a", "-o", str(png_path), str(svg_path)],
            check=True,
        )
        png_paths.append(png_path)
    return png_paths


def write_manifest(paths: Sequence[Path]) -> None:
    lines = ["Figuras geradas por relatorio-final/gerar_figuras.py", ""]
    for path in sorted(paths):
        lines.append(f"- {path.name}: {path.stat().st_size} bytes")
    (FIGURES_DIR / "MANIFESTO.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    clean_rows = clean_animals_rows()
    animals_homogeneous, animals_shifts = aggregate_clean_animals(clean_rows)
    animals_std_average, animals_std_maximum = validate_animals_stability(clean_rows)
    scenarios, jpeg_defense, fgsm = aggregate_adversarial()

    svg_paths = [
        plot_stability(animals_std_average, animals_std_maximum),
        plot_clean_accuracy(animals_homogeneous),
        plot_domain_shift(animals_shifts),
        *plot_scenarios(scenarios),
        plot_jpeg_defense(jpeg_defense),
        *plot_fgsm(fgsm),
    ]
    png_paths = convert_svgs(svg_paths)
    compression_path = extract_compression_example()
    write_manifest([*svg_paths, *png_paths, compression_path])

    print(f"Figuras geradas e validadas em {FIGURES_DIR}")
    print(f"SVGs: {len(svg_paths)} | PNGs: {len(png_paths) + 1}")


if __name__ == "__main__":
    main()
