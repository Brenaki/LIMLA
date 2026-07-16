"""
Análise estatística dos resultados adversariais controlled-v1.

Consome os CSVs longos gerados pela matriz adversarial:
  - adversarial_fgsm.csv       (validação técnica, FGSM)
  - adversarial_scenarios.csv  (oficial, PGD, cenários A/B/C)

Para cada pergunta científica roda ANOVA one-way sobre `robust_accuracy`
(ou `tasr`) e, conforme o teste de homocedasticidade de Levene, escolhe o
pós-teste: Tukey HSD (variâncias homogêneas) ou Games-Howell (heterogêneas).

Reutiliza as rotinas já existentes em `statistical_analysis.py` para manter
uma única implementação dos testes.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Reutiliza as rotinas estatísticas já validadas do módulo de classificação.
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.statistical_analysis import (  # noqa: E402
    check_assumptions,
    games_howell,
    one_way_anova,
    tukey_hsd,
)


def run_question(
    df: pd.DataFrame,
    factor: str,
    label: str,
    value_col: str = "robust_accuracy",
    alpha: float = 0.05,
):
    """Roda ANOVA + pós-teste adequado para uma pergunta (um fator).

    Retorna dict com o resumo da ANOVA e o DataFrame do pós-teste (ou None
    quando não há grupos suficientes). Também imprime um relatório legível.
    """
    print("\n" + "=" * 68)
    print(f"[{label}]  {value_col} ~ {factor}")
    print("=" * 68)

    sub = df.dropna(subset=[value_col]).copy()
    if sub[factor].nunique() < 2:
        print("  grupos < 2 — pulando")
        return {"label": label, "factor": factor, "value_col": value_col, "skipped": True}, None

    assumptions = check_assumptions(sub, factor, value_col)
    homogeneous = assumptions["homogeneity"].get("homogeneous", True)
    levene_p = assumptions["homogeneity"].get("p_value")

    anova = one_way_anova(sub, factor, value_col)
    if "error" in anova:
        print(f"  {anova['error']}")
        return {"label": label, "factor": factor, "value_col": value_col, "error": anova["error"]}, None

    print(f"  n_total={anova['n_total']}  grupos={len(anova['groups'])}")
    print(f"  médias: " + "  ".join(f"{k}={v:.2f}" for k, v in anova["means"].items()))
    print(f"  Levene p={levene_p:.4g}  -> variâncias "
          f"{'homogêneas' if homogeneous else 'heterogêneas'}")
    print(f"  ANOVA  F({anova['df_between']},{anova['df_within']})="
          f"{anova['f_statistic']:.3f}  p={anova['p_value']:.3e}  "
          f"{'SIGNIFICATIVO' if anova['significant'] else 'n.s.'}")

    if homogeneous:
        post = tukey_hsd(sub, factor, value_col, alpha)
        post_name = "Tukey HSD"
    else:
        post = games_howell(sub, factor, value_col, alpha)
        post_name = "Games-Howell"

    print(f"  pós-teste: {post_name}")
    if post is not None and len(post) > 0:
        print(post.to_string(index=False))

    summary = {
        "label": label,
        "factor": factor,
        "value_col": value_col,
        "n_total": anova["n_total"],
        "n_groups": len(anova["groups"]),
        "levene_p": levene_p,
        "homogeneous": homogeneous,
        "f_statistic": anova["f_statistic"],
        "df_between": anova["df_between"],
        "df_within": anova["df_within"],
        "p_value": anova["p_value"],
        "significant": anova["significant"],
        "post_hoc": post_name,
        "means": anova["means"],
    }
    if post is not None and len(post) > 0:
        post = post.copy()
        post.insert(0, "label", label)
        post.insert(1, "post_hoc", post_name)
    return summary, post


def analyze(fgsm_csv: str, pgd_csv: str, output_dir: str, eps_k: int = 4):
    out = Path(output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    fgsm = pd.read_csv(fgsm_csv)
    pgd = pd.read_csv(pgd_csv)
    # Fixa a magnitude de perturbação para isolar os demais fatores.
    fgsm_e = fgsm[fgsm["epsilon_k255"] == eps_k]
    pgd_e = pgd[pgd["epsilon_k255"] == eps_k]

    anova_rows = []
    post_frames = []

    def collect(summary, post):
        if summary is not None:
            anova_rows.append(summary)
        if post is not None and len(post) > 0:
            post_frames.append(post)

    print("\n########## FGSM (validação técnica) — eps=%d/255 ##########" % eps_k)
    # Q1: efeito da arquitetura na robustez, por qualidade de teste.
    for q in ["original", "10", "5", "1"]:
        collect(*run_question(
            fgsm_e[fgsm_e["test_quality"].astype(str) == q],
            "model", f"FGSM/arquitetura/q={q}"))
    # Q2: efeito da qualidade da imagem na robustez, por modelo.
    for m in sorted(fgsm_e["model"].unique()):
        collect(*run_question(
            fgsm_e[fgsm_e["model"] == m],
            "test_quality", f"FGSM/qualidade/{m}"))

    print("\n########## PGD (oficial, cenários A/B/C) — eps=%d/255 ##########" % eps_k)
    # Q3: efeito do CENÁRIO (ordem ataque×compressão) — achado principal.
    collect(*run_question(pgd_e, "scenario", "PGD/cenario/global"))
    collect(*run_question(pgd_e, "scenario", "PGD/cenario/global/tasr", value_col="tasr"))
    # Q4: efeito da arquitetura dentro de cada cenário.
    for s in sorted(pgd_e["scenario"].unique()):
        collect(*run_question(
            pgd_e[pgd_e["scenario"] == s],
            "model", f"PGD/arquitetura/cenario={s}"))
    # Q5: efeito da qualidade JPEG pós-ataque (cenário A).
    a = pgd_e[pgd_e["scenario"] == "A"].copy()
    a["jpeg_quality"] = a["jpeg_quality"].astype(str)
    collect(*run_question(a, "jpeg_quality", "PGD/jpeg_pos_ataque/cenarioA"))

    anova_df = pd.DataFrame(anova_rows)
    anova_path = out / "tables" / "adversarial_anova.csv"
    anova_df.to_csv(anova_path, index=False)
    print(f"\nANOVA salvo em: {anova_path}  ({len(anova_df)} perguntas)")

    if post_frames:
        post_df = pd.concat(post_frames, ignore_index=True)
        post_path = out / "tables" / "adversarial_posthoc.csv"
        post_df.to_csv(post_path, index=False)
        print(f"Pós-testes salvos em: {post_path}  ({len(post_df)} comparações)")

    return anova_df


def main():
    parser = argparse.ArgumentParser(description="Análise estatística adversarial controlled-v1")
    parser.add_argument("--fgsm_csv", default="adversarial_fgsm.csv")
    parser.add_argument("--pgd_csv", default="adversarial_scenarios.csv")
    parser.add_argument("--output_dir", default="results/adversarial")
    parser.add_argument("--eps_k", type=int, default=4, help="numerador k de eps=k/255 a fixar")
    args = parser.parse_args()
    analyze(args.fgsm_csv, args.pgd_csv, args.output_dir, args.eps_k)


if __name__ == "__main__":
    main()
