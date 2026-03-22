"""
Visualizações dos resultados de treinamento.
Gera os 4 gráficos principais para o relatório semestral.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.quality_paths import train_quality_sort_key

QUALITY_ORDER = ['original', '10', '5', '1']
QUALITY_LABELS = {'original': 'Original', '1': 'Q1', '5': 'Q5', '10': 'Q10'}


def _sort_key(q):
    """Ordena: original > 10 > 5 > 1 (melhor para pior qualidade)."""
    order = {'original': 0, '10': 1, '5': 2, '1': 3}
    return order.get(str(q), 99)


def _load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df['train_quality'] = df['train_quality'].astype(str)
    df['test_quality'] = df['test_quality'].astype(str)
    return df


def _test_acc_best(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df['split'] == 'test') &
        (df['epoch_type'] == 'best') &
        (df['metric'] == 'accuracy')
    ].copy()


# ---------------------------------------------------------------------------
# Gráfico 1 — Heatmap da matriz cross-quality
# ---------------------------------------------------------------------------
def plot_heatmap_cross_quality(df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    """
    Heatmap: accuracy média (melhor época) para cada combinação
    (train_quality × test_quality), agregando modelos e seeds.
    """
    data = _test_acc_best(df)
    data['value'] = pd.to_numeric(data['value'], errors='coerce')

    pivot = (
        data.groupby(['train_quality', 'test_quality'])['value']
        .mean()
        .unstack('test_quality')
    )

    # Ordena linhas e colunas: original > 10 > 5 > 1
    row_order = sorted(pivot.index.tolist(), key=_sort_key)
    col_order = [q for q in QUALITY_ORDER if q in pivot.columns]
    pivot = pivot.loc[row_order, col_order]

    row_labels = [QUALITY_LABELS.get(q, q) for q in row_order]
    col_labels = [QUALITY_LABELS.get(q, q) for q in col_order]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt='.1f',
        cmap='RdYlGn',
        vmin=0,
        vmax=100,
        linewidths=0.5,
        ax=ax,
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar_kws={'label': 'Accuracy média (%)'}
    )
    ax.set_xlabel('Qualidade de teste', fontsize=12)
    ax.set_ylabel('Qualidade de treino', fontsize=12)
    ax.set_title('Accuracy média por qualidade de treino × teste\n(melhor época, média entre modelos e seeds)', fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Gráfico 1 salvo em: {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Gráfico 2 — Por arquitetura (Opção B: 1 subplot por modelo)
# ---------------------------------------------------------------------------
def plot_accuracy_por_arquitetura(df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    """
    3 subplots (um por modelo). Cada subplot: X=test_quality, Y=accuracy média,
    4 linhas (uma por train_quality). Barras de erro = desvio padrão entre seeds.
    """
    data = _test_acc_best(df)
    data['value'] = pd.to_numeric(data['value'], errors='coerce')

    models = sorted(data['model'].unique())
    train_qualities = sorted(data['train_quality'].unique(), key=_sort_key)
    test_qualities = sorted(
        [q for q in QUALITY_ORDER if q in data['test_quality'].unique()],
        key=_sort_key
    )

    colors = sns.color_palette('tab10', len(train_qualities))
    tq_colors = {tq: colors[i] for i, tq in enumerate(train_qualities)}

    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        model_data = data[data['model'] == model]

        for train_q in train_qualities:
            subset = model_data[model_data['train_quality'] == train_q]
            means, stds, xs = [], [], []

            for tq in test_qualities:
                vals = subset[subset['test_quality'] == tq]['value'].dropna().values
                if len(vals) > 0:
                    means.append(vals.mean())
                    stds.append(vals.std(ddof=1) if len(vals) > 1 else 0)
                    xs.append(QUALITY_LABELS.get(tq, tq))

            if means:
                ax.errorbar(
                    xs, means,
                    yerr=stds,
                    marker='o',
                    linewidth=2,
                    markersize=7,
                    capsize=4,
                    label=f'Treino: {QUALITY_LABELS.get(train_q, train_q)}',
                    color=tq_colors[train_q]
                )

        ax.set_title(model, fontsize=13, fontweight='bold')
        ax.set_xlabel('Qualidade de teste', fontsize=11)
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Accuracy (%)', fontsize=11)
    fig.suptitle('Accuracy por arquitetura — comparação de qualidades de treino\n(melhor época, média ± dp entre seeds)', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Gráfico 2 salvo em: {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Gráfico 3 — Boxplot por seed (variância)
# ---------------------------------------------------------------------------
def plot_boxplot_seeds(df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    """
    Boxplot mostrando dispersão entre seeds para cada combinação
    (train_quality × test_quality), separado por modelo.
    """
    data = _test_acc_best(df)
    data['value'] = pd.to_numeric(data['value'], errors='coerce')

    train_qualities = sorted(data['train_quality'].unique(), key=_sort_key)
    n = len(train_qualities)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    test_qualities_present = sorted(
        [q for q in QUALITY_ORDER if q in data['test_quality'].unique()],
        key=_sort_key
    )

    for ax, train_q in zip(axes, train_qualities):
        subset = data[data['train_quality'] == train_q].copy()
        subset['test_quality'] = pd.Categorical(
            subset['test_quality'],
            categories=test_qualities_present,
            ordered=True
        )
        subset = subset.sort_values('test_quality')
        subset['test_quality_label'] = subset['test_quality'].map(
            lambda q: QUALITY_LABELS.get(str(q), str(q))
        )

        sns.boxplot(
            data=subset,
            x='test_quality_label',
            y='value',
            hue='model',
            ax=ax,
            order=[QUALITY_LABELS.get(q, q) for q in test_qualities_present],
            palette='Set2'
        )

        ax.set_title(f'Treino: {QUALITY_LABELS.get(train_q, train_q)}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Qualidade de teste', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(title='Modelo', fontsize=9, title_fontsize=9)

    axes[0].set_ylabel('Accuracy (%)', fontsize=11)
    fig.suptitle('Dispersão da accuracy entre seeds por qualidade de teste\n(melhor época)', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Gráfico 3 salvo em: {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Gráfico 4 — Épocas até convergência por train_quality
# ---------------------------------------------------------------------------
def plot_epocas_convergencia(df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    """
    Barras com erro: número médio de épocas até a melhor época (early stopping)
    por qualidade de treino, separado por modelo.
    Proxy de custo de treinamento.
    """
    # Usa train split, best epoch — pega a coluna 'epoch' que indica qual foi a melhor
    train_best = df[
        (df['split'] == 'train') &
        (df['epoch_type'] == 'best') &
        (df['metric'] == 'accuracy')
    ][['model', 'train_quality', 'seed', 'epoch']].drop_duplicates().copy()

    train_best['epoch'] = pd.to_numeric(train_best['epoch'], errors='coerce')

    models = sorted(train_best['model'].unique())
    train_qualities = sorted(train_best['train_quality'].unique(), key=_sort_key)
    tq_labels = [QUALITY_LABELS.get(q, q) for q in train_qualities]

    x = np.arange(len(train_qualities))
    width = 0.25
    colors = sns.color_palette('Set1', len(models))

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, model in enumerate(models):
        model_data = train_best[train_best['model'] == model]
        means, stds = [], []

        for tq in train_qualities:
            vals = model_data[model_data['train_quality'] == tq]['epoch'].dropna().values
            means.append(vals.mean() if len(vals) > 0 else 0)
            stds.append(vals.std(ddof=1) if len(vals) > 1 else 0)

        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, means,
            width=width,
            label=model,
            color=colors[i],
            alpha=0.85,
            yerr=stds,
            capsize=4,
            error_kw={'elinewidth': 1.5}
        )

        # Anotações de valor
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f'{mean:.1f}',
                ha='center', va='bottom', fontsize=9
            )

    ax.set_xticks(x)
    ax.set_xticklabels(tq_labels, fontsize=11)
    ax.set_xlabel('Qualidade de treino', fontsize=12)
    ax.set_ylabel('Número de épocas (melhor época)', fontsize=12)
    ax.set_title('Épocas até convergência por qualidade de treino\n(proxy de custo de treinamento, média ± dp entre seeds)', fontsize=12)
    ax.legend(title='Modelo', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Gráfico 4 salvo em: {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description='Gera visualizações dos resultados')
    parser.add_argument('--csv_path', type=str, default='tabela_resultados_merged.csv')
    parser.add_argument('--output_dir', type=str, default='outs')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Carregando dados de: {args.csv_path}")
    df = _load_data(args.csv_path)
    print(f"Total de linhas: {len(df)}")

    sns.set_style("whitegrid")
    plt.rcParams['font.family'] = 'DejaVu Sans'

    print("\nGerando gráficos...")

    plot_heatmap_cross_quality(df, output_dir / 'heatmap_cross_quality.png', dpi=args.dpi)
    plot_accuracy_por_arquitetura(df, output_dir / 'accuracy_por_arquitetura.png', dpi=args.dpi)
    plot_boxplot_seeds(df, output_dir / 'boxplot_seeds.png', dpi=args.dpi)
    plot_epocas_convergencia(df, output_dir / 'epocas_convergencia.png', dpi=args.dpi)

    print("\nConcluído! Gráficos salvos em:", output_dir.resolve())


if __name__ == '__main__':
    main()
