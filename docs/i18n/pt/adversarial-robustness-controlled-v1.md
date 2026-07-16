# Robustez adversarial — resultados `controlled-v1`

> Versão em português. O documento canônico está em
> [`docs/adversarial-robustness-controlled-v1.md`](../../adversarial-robustness-controlled-v1.md).

Este documento resume os resultados dos ataques adversariais executados sobre a
matriz oficial `controlled-v1` (seed fixa 42, ordem dos dados variada). Serve de
base para a próxima versão do Relatório Semestral. Os números aqui **não
substituem** os CSVs longos — eles são derivados deles e reproduzíveis a
qualquer momento.

## 1. Escopo e desenho experimental

- **Checkpoints atacados:** 60 = 3 arquiteturas (MobileNetV2, VGG16, VGG19)
  × 4 qualidades de treino (`original`, q10, q5, q1) × 5 ordens de dados
  (`data_order_id` 0–4, seed fixa 42).
- **Alvo do ataque:** apenas o **split de teste** do manifest (`n_test = 2622`),
  em paridade com o treino — carregado por manifest, `Resize(224)+ToTensor`,
  **sem** normalização (ataque no espaço `[0, 1]`).
- **FGSM** (`adversarial_fgsm.csv`, `result_kind=technical-validation`) —
  validação técnica. Varredura `ε ∈ {1, 2, 4, 8}/255`, 4 linhas por checkpoint
  → **240 linhas**.
- **PGD** (`adversarial_scenarios.csv`, `kind=official`) — resultado oficial.
  `ε ∈ {4, 8}/255`, cenários A/B/C, JPEG `{10, 5, 1}` → **14 linhas por
  checkpoint** → **840 linhas**.
- **Cenários** (ordem entre ataque e compressão):
  - **A** — atacar → **depois** comprimir em JPEG. Compressão como *defesa*.
  - **B** — comprimir → **depois** atacar. Ataque vê a imagem já comprimida.
  - **C** — cruzado por qualidade (ataque numa qualidade, avaliação em outra).
- **Métricas:** `clean_accuracy`, `robust_accuracy`, `delta_accuracy` (ΔAcc),
  `tasr` (taxa de sucesso do ataque, 0–1).

Salvo indicação, as tabelas abaixo fixam **ε = 4/255** (regime saturado, ver §3).

## 2. Conclusões principais

### 2.1 A ordem ataque×compressão domina tudo (achado principal)

PGD @ 4/255, `robust_accuracy` média (%) e `tasr`:

| Cenário | MobileNetV2 | VGG16 | VGG19 | tasr (faixa) |
|---|---|---|---|---|
| **A** ataque→JPEG | 50.91 | 56.50 | 58.29 | 0.34–0.44 |
| **B** JPEG→ataque | 14.09 | 15.70 | 16.11 | **0.93–0.99** |
| **C** cruzado | 5.82 | 28.51 | 29.33 | 0.74–0.99 |

Comprimir **depois** do ataque (A) destrói a perturbação e recupera acurácia;
comprimir **antes** (B) não oferece defesa (o ataque quase sempre tem sucesso,
`tasr ≈ 1`). Mesma magnitude `ε`, resultado oposto — **quem comprime por último
vence**.

### 2.2 JPEG pós-ataque: quanto mais leve a compressão, melhor a defesa

Cenário A, `robust_accuracy` por qualidade JPEG aplicada após o ataque:
**q10 = 72.00 > q5 = 56.66 > q1 = 37.04**. Compressão agressiva (q1) remove a
perturbação, mas também remove sinal útil demais; q10 mata a perturbação
preservando a imagem.

### 2.3 PGD satura em 4/255

`robust_accuracy` média global: **ε=4/255 → 33.26** vs **ε=8/255 → 32.68**.
Dobrar `ε` praticamente não muda o resultado — 4/255 já está no regime saturado.

### 2.4 Arquitetura: VGG resiste melhor no ataque limpo, mas o efeito é
condicional

FGSM @ 4/255, `robust_accuracy` sobre imagens `original`: **VGG19 = 54.35,
VGG16 = 51.70, MobileNetV2 = 17.32** — as três com `clean_accuracy ≈ 95.8 %`.
A capacidade extra do VGG absorve a perturbação; a MobileNetV2 colapsa.
**Porém o efeito é condicional** (ver §2.5 e §3): some quando o JPEG já defende
(cenário A) e **se inverte** na qualidade mais agressiva (q1).

### 2.5 q5 é o melhor compromisso de treino

A robustez cresce à medida que o treino usa compressão mais agressiva, mas q1
sacrifica a acurácia limpa (`clean ≈ 68 %`). q5 mantém `clean ≈ 83 %` com
robustez intermediária — o melhor equilíbrio limpa×robusta.

## 3. Validação estatística (ANOVA + pós-teste)

ANOVA one-way sobre `robust_accuracy` (`tasr` quando indicado), fixando
ε = 4/255. O pós-teste é escolhido pelo teste de homocedasticidade de Levene:
**Tukey HSD** (variâncias homogêneas) ou **Games-Howell** (heterogêneas).
Gerado por `cnn/scripts/analyze_adversarial_stats.py`; tabelas completas em
`cnn/results/adversarial/tables/`.

| Pergunta | Fator | Teste | Estatística | p | Conclusão |
|---|---|---|---|---|---|
| PGD — efeito do cenário | scenario (A/B/C) | ANOVA | F(2,417)=430.85 | 3.4e-102 | **significativo** |
| PGD — cenário (tasr) | scenario | ANOVA | F(2,417)=662.22 | 3.7e-130 | **significativo** |
| PGD — JPEG pós-ataque (cen. A) | jpeg_quality (10/5/1) | ANOVA | F(2,177)=161.83 | 1.1e-40 | **significativo** |
| PGD — arquitetura no cen. A | model | ANOVA | F(2,177)=2.85 | 0.061 | **n.s.** |
| PGD — arquitetura no cen. C | model | ANOVA | F(2,57)=27.90 | 3.6e-9 | **significativo** |
| FGSM — arquitetura (original) | model | ANOVA | F(2,12)=101.14 | 3.1e-8 | **significativo** |
| FGSM — arquitetura (q1) | model | ANOVA | F(2,12)=11.48 | 1.6e-3 | **significativo (invertido)** |
| FGSM — qualidade (por modelo) | test_quality | ANOVA | todos p<0.01 | — | **significativo** |

Pós-testes que sustentam as conclusões:

- **Cenário (Games-Howell):** os três pares diferem — A>B (Δ=39.9, p≈0),
  A>C (Δ=34.0, p≈0), C>B (Δ=5.9, p=0.015). A ordem A ≫ C > B é estatisticamente
  firme.
- **JPEG pós-ataque (Games-Howell):** q10>q5 (Δ=15.3), q10>q1 (Δ=35.0),
  q5>q1 (Δ=19.6), todos p<1e-12.
- **Arquitetura no cenário A (Tukey):** nenhum par difere — **quando o JPEG
  defende, a arquitetura deixa de importar**.
- **Arquitetura no cenário C (Games-Howell):** MobileNetV2 ≪ VGG16 e ≪ VGG19
  (Δ≈-23, p<1e-6); VGG16 vs VGG19 n.s. A MobileNetV2 colapsa (5.82 %) sob ataque
  cruzado.
- **FGSM arquitetura (q1, Tukey):** o sinal se **inverte** — MobileNetV2 supera
  VGG16 (Δ=+3.9, p=0.002) e VGG19 (Δ=+3.5, p=0.006). A vantagem do VGG só existe
  nas qualidades mais altas; na compressão mais agressiva ela desaparece e vira
  desvantagem.

## 4. Ressalvas

- A vantagem de robustez do VGG **não é universal**: é forte em `original`/q10,
  encolhe em q5, some no cenário A e **inverte** em q1. Reportar como efeito
  **condicional à qualidade e ao cenário**, não como regra geral.
- O `games_howell` do repo aplica correção de Bonferroni sobre t de Welch (não a
  amplitude estudentizada clássica) — conservador, adequado para triagem.
- FGSM é validação técnica (single-step); as conclusões oficiais de robustez vêm
  do PGD.

## 5. Artefatos e reprodução

- `cnn/adversarial_fgsm.csv` — FGSM, 240 linhas, 60 checkpoints.
- `cnn/adversarial_scenarios.csv` — PGD A/B/C, 840 linhas, 60 checkpoints.
- `cnn/results/adversarial/tables/adversarial_anova.csv` — 13 perguntas ANOVA.
- `cnn/results/adversarial/tables/adversarial_posthoc.csv` — 48 comparações.

Reproduzir a estatística:

```bash
cd cnn
uv run python scripts/analyze_adversarial_stats.py \
    --fgsm_csv adversarial_fgsm.csv \
    --pgd_csv adversarial_scenarios.csv \
    --output_dir results/adversarial --eps_k 4
```
