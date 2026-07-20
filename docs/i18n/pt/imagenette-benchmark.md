# Imagenette — segundo benchmark

> Versão em português. O documento canônico está em
> [`docs/imagenette-benchmark.md`](../../imagenette-benchmark.md).

Este documento é o dataset card **e** o procedimento de reprodução do segundo
benchmark de classificação de imagem, **Imagenette**. Foi selecionado em
[`expansion-criteria.md`](expansion-criteria.md) §1; o tooling abaixo o roda pelo
mesmo protocolo `controlled-v1` do Animals-10
([`controlled-v1-protocol.md`](controlled-v1-protocol.md)).

**Status:** **executado fim-a-fim**
([`scripts/run_imagenette_pipeline.sh`](../../../scripts/run_imagenette_pipeline.sh)) —
consolidação de dados, 60 treinos controlados, FGSM/PGD cenários A/B/C e estatística
todos concluídos. O split derivado do manifest é
`n_train/n_val/n_test = 10715/1339/1340`. Os resultados e a comparação com o
Animals-10 estão em [`cross-dataset-comparison.md`](cross-dataset-comparison.md). As
contagens na §1 são contagens de pasta bruta.

## 1. Identidade e proveniência

| Campo | Valor |
|---|---|
| Nome | Imagenette (v2, release de dez/2019, 70/30) |
| Fonte | fast.ai — `imagenette2.tgz` (Jeremy Howard / fast.ai) |
| Domínio | Imagens naturais, classificação single-label (subconjunto ImageNet de 10 classes) |
| Classes | 10 (nomes de pasta = synsets ImageNet) |
| Imagens brutas | 13 394 (`train` 9469 + `val` 3925) |
| Resolução | Tamanho cheio (menor lado não redimensionado; também distribuído em 320 px / 160 px) |
| Licença | Apache-2.0 (fast.ai) — **confirmar na fonte antes de redistribuir** |
| Path local | `imagenette2/{train,val}/{synset}/{stem}.JPEG` |

Imagenette é um subconjunto de 10 classes ImageNet **fáceis de classificar**.
Espelha a escala de 10 classes do Animals-10, mantém resolução cheia (então o
fator de qualidade JPEG ainda degrada de forma significativa) e tem licença
permissiva — satisfazendo os critérios de aceitação em
[`expansion-criteria.md`](expansion-criteria.md) §1.1.

### Por que Imagenette, não Imagewang

A família fast.ai também distribui o **Imagewang** (Imagenette + Imagewoof
combinados). Imagewang é um benchmark deliberadamente **semi-supervisionado e
desbalanceado** e **não** encaixa no protocolo supervisionado `controlled-v1`:

- o `train/` tem 20 classes mas o `val/` só tem 10 (as classes de cão do
  Imagewoof);
- só ~10 % dos rótulos do Imagewoof estão no `train/`, o resto fica sem rótulo em
  `unsup/`;
- `unsup/` é flat (sem pastas de classe) e seus rótulos não podem ser usados.

`controlled-v1` precisa de uma árvore class-folder única da qual deriva o
**próprio** split determinístico 80/10/10. Imagenette fornece isso de forma limpa;
Imagewang exigiria descartar a maior parte do seu desenho. Imagewoof (10 classes
de cão fine-grained) permanece uma "variante mais difícil" futura válida pela
shortlist.

## 2. Classes

Nomes de pasta são synsets ImageNet. O mapa e contagens brutas por classe:

| Synset | Rótulo | train | val | total |
|---|---|---:|---:|---:|
| `n01440764` | tench | 963 | 387 | 1350 |
| `n02102040` | English springer | 955 | 395 | 1350 |
| `n02979186` | cassette player | 993 | 357 | 1350 |
| `n03000684` | chain saw | 858 | 386 | 1244 |
| `n03028079` | church | 941 | 409 | 1350 |
| `n03394916` | French horn | 956 | 394 | 1350 |
| `n03417042` | garbage truck | 961 | 389 | 1350 |
| `n03425413` | gas pump | 931 | 419 | 1350 |
| `n03445777` | golf ball | 951 | 399 | 1350 |
| `n03888257` | parachute | 960 | 390 | 1350 |
| **Total** | | **9469** | **3925** | **13 394** |

Quase balanceado (~1350/classe; chain saw um pouco menor). Os nomes de pasta
(synsets) ficam como rótulos de classe — sem renomear.

## 3. Adaptação ao `controlled-v1`

Imagenette vem **pré-split** (`train/` 70 %, `val/` 30 %), mas o `controlled-v1`
computa o próprio split para paridade entre qualidades. A fase
[`restructure`](../../../scripts/run_imagenette_pipeline.sh) remodela o download
numa árvore class-folder única que o pipeline Rust ingere:

1. **Merge** de `train/{synset}` e `val/{synset}` numa pasta única `{synset}/` sob
   `imagenette-raw/` — o split 70/30 original é descartado; o manifest re-splita
   80/10/10 com `split_seed=42`.
2. **Renomeia** `.JPEG` → `.jpeg`. O collector Rust faz glob de `**/*.jpg` e
   `**/*.jpeg` de forma **case-sensitive** (`src/image/collector.rs`); `.JPEG`
   maiúsculo seria silenciosamente ignorado.
3. **Hardlink** (não cópia). Fonte e destino compartilham o filesystem, então os
   links não custam espaço extra para os ~1,5 GB. Os nomes recebem prefixo
   `t_`/`v_` para garantir unicidade após o merge.

A classe de cada imagem é o nome da pasta-pai imediata (o collector usa
`path.parent().file_name()`), então o layout `{synset}/` produz rótulos de synset
diretamente.

## 4. Rodando o pipeline

[`scripts/run_imagenette_pipeline.sh`](../../../scripts/run_imagenette_pipeline.sh)
é dirigido por fases. Os paths são **separados** do Animals-10 (checkpoints
`out_imagenette`, `compressed_imagenette` em `/data/hd`, CSVs `*_imagenette`) para
nada se misturar.

```bash
./scripts/run_imagenette_pipeline.sh restructure compress   # prepara dados (leve, sem GPU)
./scripts/run_imagenette_pipeline.sh pilot                  # valida protocolo (MobileNetV2, orders 0-1)
./scripts/run_imagenette_pipeline.sh matrix                 # oficial 3×4×5 = 60 treinos (GPU pesado)
./scripts/run_imagenette_pipeline.sh adversarial stats      # FGSM+PGD A/B/C, depois ANOVA/pós-hoc
./scripts/run_imagenette_pipeline.sh all                    # tudo em ordem
```

Rode sem argumentos para imprimir o cabeçalho de uso. Overrides:
`EPOCHS=… OUTPUT=… CKPT_DIR=… RAW=… ./scripts/run_imagenette_pipeline.sh …`.

| Fase | Comando subjacente | Gate |
|---|---|---|
| `restructure` | merge por hardlink → `imagenette-raw/` | > 0 imagens consolidadas |
| `compress` | `cargo run -- --path imagenette-raw --quality "original,1,5,10" --output <OUTPUT> --runs 1` | `manifest.vls` escrito |
| `parity` | `cargo test` + `uv run pytest tests/` | suíte de paridade do código passa |
| `pilot` | `run_experiments_sacred.py --pilot` | treina + checkpoint de uma config |
| `matrix` | `run_experiments_sacred.py … --data_order_ids 0 1 2 3 4 --skip_existing` | 60 treinos idempotentes |
| `adversarial` | `run_adversarial_matrix.py … --scenarios A,B,C --protocol controlled-v1` | CSVs FGSM + PGD |
| `stats` | `analyze_adversarial_stats.py` | tabelas ANOVA + pós-hoc |

O mapa de fases espelha o walkthrough do Animals-10 em
[`reproduction-guide.md`](reproduction-guide.md); o pipeline é dataset-agnóstico,
então o único passo específico do Imagenette é o `restructure`.

`matrix` e `adversarial` são horas de GPU — rode sob `nohup`/`tmux` ou em
background, e rode `pilot` primeiro para confirmar que treino + checkpoint
funcionam antes de comprometer a matriz de 60 configs.

## 5. Armazenamento

| Artefato | Local | Nota |
|---|---|---|
| Download bruto | `imagenette2/` | intocado pelo pipeline |
| Árvore consolidada | `imagenette-raw/` | hardlinks; `restructure` reconstrói (`rm -rf` no início — idempotente) |
| Dataset derivado + manifest | `/data/hd/LIMLA/compressed_imagenette/` (padrão `OUTPUT`) | `/data/hd` tem espaço de sobra; sem precisar limpar o Animals-10 antes |
| Checkpoints | `cnn/out_imagenette/` (padrão `CKPT_DIR`) | separados do `cnn/out` do Animals-10 |
| CSVs adversariais | `cnn/adversarial_{fgsm,scenarios}_imagenette.csv` | nomes específicos do dataset |
| Tabelas de estatística | `cnn/results/adversarial_imagenette/` | dir de saída separado |

## 6. Documentos relacionados

- [`expansion-criteria.md`](expansion-criteria.md) — os critérios de aceitação e a
  shortlist que selecionaram o Imagenette.
- [`reproduction-guide.md`](reproduction-guide.md) — o walkthrough end-to-end do
  Animals-10 que este pipeline espelha.
- [`controlled-v1-protocol.md`](controlled-v1-protocol.md) — as regras normativas
  aplicadas identicamente ao Imagenette.
- [`storage-and-archival.md`](storage-and-archival.md) — liberar espaço e arquivar
  o ciclo Animals-10.
