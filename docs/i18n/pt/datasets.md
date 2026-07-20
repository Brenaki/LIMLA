# Bases de dados utilizadas

> Versão em português. O documento canônico está em
> [`docs/datasets.md`](../../datasets.md).

Este documento é o cartão de dados (dataset card) das bases usadas pelo LIMLA. O
ciclo de classificação atual usa um único benchmark, o **Animals-10**. Os
critérios e candidatos para adicionar novos benchmarks de imagem (e outras
mídias) estão em [`expansion-criteria.md`](expansion-criteria.md).

## 1. Animals-10

### 1.1 Identidade e proveniência

| Campo | Valor |
|---|---|
| Nome | Animals-10 |
| Fonte | Kaggle — `alessiocorrado99/animals10` (Corrado Alessio) |
| Domínio | Imagens naturais, classificação de animais rótulo único |
| Classes | 10 (nomes de pasta em italiano) |
| Imagens brutas | 26 179 (uma pasta por classe) |
| Caminho local | `raw-img/{class}/{stem}.{ext}` |

As imagens foram coletadas de buscas na web, então **imagens individuais podem
ter direitos autorais próprios**. A página do Kaggle informa uma licença no
nível do dataset; **confirme os termos atuais na página de origem antes de
qualquer redistribuição**. O LIMLA em si é licenciado sob MIT (ver
[`LICENSE`](../../../LICENSE)); essa licença cobre o código e a documentação do
LIMLA, **não** as imagens de terceiros.

### 1.2 Classes

Os nomes das pastas estão em italiano. Mapa para o inglês e contagens por classe:

| Pasta (IT) | Inglês | Imagens brutas | No manifest |
|---|---|---:|---:|
| `cane` | dog | 4863 | 4863 |
| `cavallo` | horse | 2623 | 2623 |
| `elefante` | elephant | 1446 | 1438 |
| `farfalla` | butterfly | 2112 | 2072 |
| `gallina` | chicken | 3098 | 3098 |
| `gatto` | cat | 1668 | 1667 |
| `mucca` | cow | 1866 | 1866 |
| `pecora` | sheep | 1820 | 1820 |
| `ragno` | spider | 4821 | 4819 |
| `scoiattolo` | squirrel | 1862 | 1862 |
| **Total** | | **26 179** | **26 128** |

A diferença de 51 imagens (bruto 26 179 → manifest 26 128) são arquivos
ilegíveis/corrompidos pulados na compressão (elefante −8, farfalla −40,
gatto −1, ragno −2). As contagens do manifest são a população autoritativa de
todos os experimentos controlados.

### 1.3 Derivação `controlled-v1`

O pipeline de compressão (Rust, raiz do repo) deriva **quatro qualidades** das
imagens brutas numa única execução. Elas compartilham os mesmos stems, rótulos e
split — ver [`controlled-v1-protocol.md`](controlled-v1-protocol.md) §2 para as
regras de paridade.

| Qualidade | Caminho | Formato | Definição |
|---|---|---|---|
| `original` | `compressed/original/` | PNG (sem perdas) | Baseline controlado: mesmo pipeline geométrico das variantes comprimidas, quantização JPEG omitida. **Não** é a imagem bruta do dataset. |
| `q10` | `compressed/q10/` | JPEG QF 10 | Saída JPEG com fator de qualidade 10. |
| `q5` | `compressed/q5/` | JPEG QF 5 | Saída JPEG com fator de qualidade 5. |
| `q1` | `compressed/q1/` | JPEG QF 1 | Saída JPEG com fator de qualidade 1. |

### 1.4 Split

O split canônico é declarado uma única vez em `compressed/manifest.vls` (schema
tipado de qualidade, `[[quality]]` + `[[run]]`) e reusado por todas as quatro
qualidades.

| Campo | Valor |
|---|---:|
| `split_id` | 1 |
| `split_seed` | 42 |
| proporção | 80 / 10 / 10 |
| `n_train` | 20 898 |
| `n_val` | 2 608 |
| `n_test` | 2 622 |
| Total | 26 128 |

O split é calculado por `{class}/{stem}`. As quatro qualidades têm `n_train`,
`n_val` e `n_test` idênticos; uma divergência invalida o dataset controlado.

### 1.5 Pré-processamento

- **Pipeline geométrico (Rust):** aplicado de forma idêntica a todas as
  qualidades; `original` difere apenas por pular a quantização JPEG e salvar em
  PNG.
- **Augmentation de treino (`augmentation_policy=v1`):** resize 256 → crop
  224×224 → flip horizontal (p=0,5) → tensor → normalização ImageNet.
  Determinística por amostra e época (`hash(stem + augmentation_seed + epoch)`).
- **Validação/teste:** sem augmentation aleatória.
- **Carregamento adversarial:** apenas o split de teste do manifest,
  `Resize(224)+ToTensor`, **sem** normalização (ataques operam no espaço
  `[0, 1]`).

### 1.6 Integridade / inventário de entrada

Antes de um run controlado, registre um inventário com hash dos arquivos de
entrada e o SHA-256 do `manifest.vls`, e não renomeie amostras entre runs
([`controlled-v1-protocol.md`](controlled-v1-protocol.md) §9, passo 2):

```bash
sha256sum compressed/manifest.vls
find raw-img -type f | sort | xargs sha256sum > raw-img.inventory.sha256
```

## 2. Benchmarks adicionais

Um segundo benchmark, **Imagenette**, foi selecionado e preparado: seu dataset
card e pipeline de reprodução estão em
[`imagenette-benchmark.md`](imagenette-benchmark.md). Adicioná-lo estava
condicionado à consolidação do ciclo controlado Animals-10 (agora concluída) e aos
critérios de aceitação em [`expansion-criteria.md`](expansion-criteria.md), que
também guarda a shortlist de candidatos avaliados. A matriz de treino/adversarial
do Imagenette foi então **executada fim-a-fim** (60 treinos + FGSM/PGD cenários
A/B/C + estatística; split `n_train/n_val/n_test = 10715/1339/1340`); os resultados
e a comparação com o Animals-10 estão em
[`cross-dataset-comparison.md`](cross-dataset-comparison.md).
