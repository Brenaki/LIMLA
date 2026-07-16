# Guia de reprodução dos experimentos

> Versão em português. O documento canônico está em
> [`docs/reproduction-guide.md`](../../reproduction-guide.md).

Este é o passo a passo concreto, fim a fim, que reproduz o ciclo de imagem
`controlled-v1`, com os **comandos reais** e os artefatos que eles produzem. As
regras normativas e os gates estão em
[`controlled-v1-protocol.md`](controlled-v1-protocol.md); o dataset está
documentado em [`datasets.md`](datasets.md). Não avance de um passo cujo gate
falhar.

Comandos Rust rodam na raiz do repo; comandos do CNN rodam a partir de `cnn/`
com o ambiente uv (`uv run …`).

## 0. Ambiente

Registre o código e o ambiente exatos para o run ser reproduzível.

```bash
git rev-parse HEAD          # commit do código
cargo --version
cd cnn && uv sync --frozen  # ambiente Python bloqueado (PyTorch ROCm por padrão)
uv run python --version
cd ..
```

Registre também SO, acelerador, driver e versão de CUDA/ROCm.

**Nota de storage.** Neste repositório, as saídas pesadas são symlinks para
discos externos: `cnn/out` → checkpoints, `cnn/sacred_runs` → logs do Sacred,
`compressed` → o dataset derivado. Os CSVs ficam locais em `cnn/`.

## 1. Gerar o dataset (Rust)

Derive as quatro qualidades e o manifest tipado da pasta bruta do Animals-10 numa
única execução (split 80/10/10, `split_seed=42`):

```bash
cargo build --release
cargo run --release -- \
    --path ./raw-img \
    --quality "original,1,5,10" \
    --output ./compressed \
    --runs 1
```

Produz `compressed/{original,q1,q5,q10}/{class}/{stem}` (flat, modo manifest)
mais `compressed/manifest.vls` com registros `[[quality]]` tipados
(`{id, kind, path, quality_factor}`) e um `[[run]]` (`split_id=1`).

## 2. Gate de paridade

O baseline `original` deve casar com as variantes JPEG stem a stem. Garanta isso
antes do treino:

```bash
cargo test                       # inclui testes de paridade stem/contagem/split
sha256sum compressed/manifest.vls
cd cnn && uv run pytest tests/   # suíte Python controlled-v1
cd ..
```

Qualquer falha bloqueia os passos seguintes. População esperada: `n_train=20898`,
`n_val=2608`, `n_test=2622` (26 128 no total), idêntica entre as quatro
qualidades.

## 3. Piloto (MobileNetV2, ordens 0–1)

Valide o protocolo na configuração mais barata antes da matriz completa:

```bash
cd cnn
uv run python scripts/run_experiments_sacred.py \
    --data_dir ../compressed --manifest ../compressed/manifest.vls \
    --output_dir out --dataset animals10 --pilot --skip_existing
```

`--pilot` ⇒ MobileNetV2, seed 42, `split_id=1`, `data_order_id ∈ {0,1}`,
qualidades `original,10,5,1`. Cada treino avalia as quatro qualidades de teste
numa passada (homogênea + heterogênea). Reexecutar com `--skip_existing` deve
pular tudo (checagem de idempotência).

## 4. Matriz oficial (3 modelos × 4 qualidades × 5 ordens = 60 treinos)

```bash
cd cnn
uv run python scripts/run_experiments_sacred.py \
    --data_dir ../compressed --manifest ../compressed/manifest.vls \
    --output_dir out --dataset animals10 \
    --models MobileNetV2 VGG16 VGG19 \
    --train_qualities original 10 5 1 \
    --seeds 42 --split_id 1 --data_order_ids 0 1 2 3 4 \
    --skip_existing
```

Reaproveita os runs do piloto. Idempotente (`--skip_existing`): seguro
reexecutar após interrupções; rode em lotes se o orçamento de GPU exigir. Os
checkpoints ficam em `out/{model}_{qtag}_seed42_order{n}/` (`best.pt` = menor
val_loss, `last.pt` = mais recente). Os resultados limpos são anexados ao CSV
consolidado em formato longo.

## 5. Matriz adversarial (FGSM técnico + PGD A/B/C oficial)

O driver ataca o **split de teste do manifest** dos 60 checkpoints numa chamada:

```bash
cd cnn
uv run python scripts/run_adversarial_matrix.py \
    --data_dir ../compressed --manifest ../compressed/manifest.vls \
    --output_dir out \
    --models MobileNetV2 VGG16 VGG19 \
    --train_qualities original 10 5 1 \
    --seed 42 --split_id 1 --data_order_ids 0 1 2 3 4 \
    --fgsm_epsilons 1,2,4,8 --epsilons 4,8 \
    --jpeg_qualities 10,5,1 --scenarios A,B,C \
    --protocol controlled-v1
```

- **FGSM** (`--fgsm_epsilons 1,2,4,8`) → `adversarial_fgsm.csv`,
  `result_kind=technical-validation` (sanidade single-step, 240 linhas).
- **PGD** (`--epsilons 4,8`, cenários A/B/C, `--protocol controlled-v1` ⇒
  `kind=official`) → `adversarial_scenarios.csv` (840 linhas). Cenário A =
  ataque→compressão; B = compressão→ataque; C = cruzado por qualidade.

Use `--dry_run` para imprimir os comandos por checkpoint sem executar, e
`--no_fgsm` / `--no_pgd` para rodar só uma família. Checkpoints individuais
também podem ser atacados direto com `scripts/evaluate_adversarial.py` (FGSM) ou
`scripts/run_adversarial_scenarios.py` (PGD).

## 6. Análise estatística

```bash
cd cnn
uv run python scripts/analyze_adversarial_stats.py \
    --fgsm_csv adversarial_fgsm.csv \
    --pgd_csv adversarial_scenarios.csv \
    --output_dir results/adversarial --eps_k 4
```

ANOVA one-way por pergunta científica, com pós-teste escolhido por Levene (Tukey
HSD para variâncias homogêneas, Games-Howell caso contrário). Escreve
`results/adversarial/tables/adversarial_anova.csv` (13 perguntas) e
`adversarial_posthoc.csv` (48 comparações). Os achados são interpretados em
[`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md).

## 7. Artefatos produzidos

| Artefato | Conteúdo |
|---|---|
| `compressed/manifest.vls` | Schema tipado de qualidade + split (`split_id=1`). |
| `compressed/{original,q1,q5,q10}/` | Quatro qualidades derivadas (paridade verificada). |
| `cnn/out/{model}_{qtag}_seed42_order{n}/` | Checkpoints (`best.pt`, `last.pt`). |
| `cnn/sacred_runs/` | Proveniência por run (hash do manifest, quatro seeds, protocolo). |
| `cnn/tabela_resultados.csv` | Resultados limpos treino×teste (formato longo). |
| `cnn/adversarial_fgsm.csv` | Validação técnica FGSM (240 linhas). |
| `cnn/adversarial_scenarios.csv` | PGD oficial A/B/C (840 linhas). |
| `cnn/results/adversarial/tables/` | Tabelas ANOVA + pós-teste. |

## 8. Documentos relacionados

- [`controlled-v1-protocol.md`](controlled-v1-protocol.md) — regras normativas e
  gates (o "que precisa ser verdade").
- [`datasets.md`](datasets.md) — cartão de dados do Animals-10.
- [`adversarial-robustness-controlled-v1.md`](adversarial-robustness-controlled-v1.md)
  — interpretação dos resultados adversariais.
- [`expansion-criteria.md`](expansion-criteria.md) — critérios para adicionar
  novos benchmarks ou mídias.
