# Protocolo experimental `controlled-v1`

> Versão em português. O documento canônico está em
> [`docs/controlled-v1-protocol.md`](../../controlled-v1-protocol.md).

Este documento congela o protocolo científico usado nos experimentos de imagem
do LIMLA. Ele é normativo: um resultado que divergir destas regras não pode ser
publicado como resultado oficial de `controlled-v1`.

## 1. Escopo

O protocolo cobre classificação de imagens do dataset Animals-10, comparação
entre quatro qualidades de imagem, treino limpo e avaliação limpa ou
adversarial. Áudio e vídeo estão fora do escopo imediato.

O piloto técnico usa MobileNetV2. A matriz oficial também inclui VGG16 e VGG19,
somente depois que os gates de dados, reprodutibilidade e rastreabilidade
estiverem satisfeitos.

## 2. Dataset e qualidades

O dataset é o Animals-10. A unidade de identidade de uma amostra é o `stem`
qualificado pela classe, no formato `{class}/{stem}`. A documentação completa da
base está em [`datasets.md`](datasets.md).

As qualidades controladas são:

| Qualidade | Definição |
|---|---|
| `original` | Baseline controlado: usa o mesmo pipeline geométrico das qualidades comprimidas, omite apenas a quantização JPEG e é salvo sem perdas. Não é a imagem bruta ou "pura" do dataset. |
| `q10` | Saída JPEG com fator de qualidade 10. |
| `q5` | Saída JPEG com fator de qualidade 5. |
| `q1` | Saída JPEG com fator de qualidade 1. |

As quatro qualidades devem conter exatamente:

- os mesmos stems;
- o mesmo rótulo por stem;
- o mesmo split por stem;
- os mesmos valores de `n_train`, `n_val` e `n_test`.

Uma divergência em qualquer desses itens invalida o dataset controlado e
bloqueia treino, avaliação e ataques oficiais.

## 3. Manifest e split

O split canônico é 80% treino, 10% validação e 10% teste, declarado uma única
vez em `manifest.vls` e compartilhado por todas as qualidades.

| Campo | Valor canônico |
|---|---:|
| `split_id` | `1` |
| `split_seed` | `42` |
| treino | `0.8` |
| validação | `0.1` |
| teste | `0.1` |

O split deve ser feito por `{class}/{stem}`. Não se permite recalcular o split
por qualidade, inferi-lo pela estrutura de diretórios ou selecionar outro run
do manifest durante uma comparação.

O SHA-256 do `manifest.vls` deve ser registrado em todo run. Alterar o manifest
cria outro conjunto experimental, mesmo que `split_id` continue igual a `1`.

## 4. Fontes de aleatoriedade

O protocolo separa quatro seeds independentes:

| Seed | Valor | Responsabilidade | Varia com `data_order_id`? |
|---|---:|---|---|
| `split_seed` | `42` | Geração do split no manifest. | Não |
| `model_init_seed` | `42` | Inicialização do modelo. | Não |
| `augmentation_seed` | `42` | Crop, flip e demais decisões da augmentation. | Não |
| `data_order_seed` | `42 + data_order_id * 1000` | Ordem de apresentação das amostras de treino. | Sim |

Os conjuntos de ordens autorizados são:

- piloto técnico: `data_order_id in {0, 1}`;
- resultado oficial: `data_order_id in {0, 1, 2, 3, 4}`;
- dez ordens: somente extensão futura, condicionada a orçamento computacional.

Variar `data_order_id` deve alterar somente a sequência de apresentação das
amostras de treino. Não pode alterar split, pesos iniciais, augmentation, crop,
flip, seed de worker, validação ou teste.

## 5. Augmentation `v1`

A política de treino é versionada como `augmentation_policy=v1`:

1. resize para 256;
2. crop 224 x 224;
3. flip horizontal com probabilidade 0,5;
4. conversão para tensor;
5. normalização ImageNet.

As decisões aleatórias são determinísticas por amostra e época:

```text
augmentation_key = hash(stem + augmentation_seed + epoch)
```

O hash deve ser estável entre processos e máquinas; o algoritmo e a
serialização da chave devem ser versionados com a política. Para o mesmo stem,
seed e época, crop e flip devem ser idênticos, independentemente do
`data_order_id`. A augmentation pode mudar entre épocas.

Validação e teste não usam augmentation aleatória.

## 6. Métricas

Todas as métricas devem ser calculadas sobre o mesmo conjunto de amostras e
registradas por modelo, qualidade de treino, qualidade de teste, `split_id` e
`data_order_id`.

### 6.1 Métricas limpas

- **Accuracy:** proporção de predições corretas.
- **Loss:** média da função de perda usada na avaliação, atualmente entropia
  cruzada.
- **Precision:** média macro da precisão por classe, com tratamento explícito
  para divisão por zero.
- **Recall:** média macro do recall por classe, com tratamento explícito para
  divisão por zero.
- **F1 macro:** média não ponderada do F1 de cada classe.

### 6.2 Métricas adversariais

- **Robust Accuracy:** acurácia nas amostras após o ataque.
- **TASR:** taxa de sucesso do ataque entre as amostras corretamente
  classificadas no conjunto limpo:

  ```text
  TASR = n(clean_correct and adversarial_wrong) / n(clean_correct)
  ```

- **DeltaAcc:** degradação absoluta de acurácia:

  ```text
  DeltaAcc = clean_accuracy - robust_accuracy
  ```

Quando acurácias são reportadas em porcentagem, `DeltaAcc` é expresso em pontos
percentuais. Se não houver amostras corretamente classificadas no conjunto
limpo, TASR deve ser registrado como indefinido, nunca como zero.

## 7. Matriz treino x teste

Cada modelo treinado em uma qualidade deve ser avaliado nas quatro qualidades:

```text
train_quality in {original, q10, q5, q1}
test_quality  in {original, q10, q5, q1}
```

| treino \ teste | `original` | `q10` | `q5` | `q1` |
|---|---|---|---|---|
| `original` | homogênea | heterogênea | heterogênea | heterogênea |
| `q10` | heterogênea | homogênea | heterogênea | heterogênea |
| `q5` | heterogênea | heterogênea | homogênea | heterogênea |
| `q1` | heterogênea | heterogênea | heterogênea | homogênea |

A diagonal mede o cenário homogêneo `Qx -> Qx`. As demais 12 células medem
generalização heterogênea `Qx -> Qy`.

Para MobileNetV2, o piloto produz 8 treinos controlados (4 qualidades x 2
ordens) e 32 avaliações limpas (8 modelos x 4 qualidades de teste). O resultado
oficial produz 20 treinos e 80 avaliações por arquitetura.

## 8. Oficialidade e validação técnica

### 8.1 Resultado oficial

Um resultado só é oficial quando todos os itens abaixo são verdadeiros:

- o modelo foi treinado com `protocol=controlled-v1`;
- o dataset passou nas verificações de paridade de stems, splits e contagens;
- foi usado `manifest.vls`, `split_id=1` e o hash do manifest foi registrado;
- os quatro seeds foram registrados e respeitam os valores deste documento;
- a augmentation está registrada como política determinística `v1`;
- a matriz usa `data_order_id in {0, 1, 2, 3, 4}`;
- a proveniência completa consta no Sacred e nos arquivos tabulares;
- o run terminou com estado `COMPLETED`, sem substituição silenciosa de dados.

O piloto com `data_order_id in {0, 1}` pode usar toda a infraestrutura
`controlled-v1`, mas continua sendo piloto técnico e não substitui a agregação
oficial com cinco ordens.

### 8.2 Validação técnica

Modelos antigos, resultados sem o carimbo `protocol=controlled-v1`, folder-mode
legado e runs sem proveniência completa servem apenas para validação técnica.
Eles podem verificar integração, sanidade numérica e funcionamento do ART, mas
não podem ser misturados com a tabela oficial nem usados como evidência final.

## 9. Guia de reprodução

Esta seção fixa as **regras** de reprodução, na ordem em que os gates devem ser
satisfeitos. Não avance quando um gate falhar. Para o passo a passo **concreto e
já executado**, com os comandos reais e os artefatos produzidos, use
[`reproduction-guide.md`](reproduction-guide.md).

### Passo 1 - Fixar código e ambiente

Registre o commit usado e instale os ambientes bloqueados do Rust e do Python:

```bash
git rev-parse HEAD
cargo --version
cd cnn
uv sync --frozen
uv run python --version
cd ..
```

Registre também sistema operacional, acelerador, versão do driver e versão de
CUDA ou ROCm, quando aplicável.

### Passo 2 - Preparar o Animals-10

Organize a origem como uma pasta por classe e preserve os stems. Registre a
proveniência do download, a lista de classes, o número de arquivos por classe e
um inventário com hash dos arquivos de entrada. Não renomeie amostras entre
runs.

Exemplo de variável usada nos comandos seguintes:

```bash
export ANIMALS10_DIR=/caminho/animals10/raw-img
export CONTROLLED_DATA_DIR=/caminho/animals10/controlled-v1
```

### Passo 3 - Gerar as quatro qualidades e o manifest

Gere as quatro qualidades na mesma execução, com split 80/10/10 e
`split_seed=42`. A interface Rust é semanticamente equivalente a:

```bash
cargo run --release -- \
  --path "$ANIMALS10_DIR" \
  --train 0.8 \
  --val 0.1 \
  --test 0.1 \
  --quality "original,10,5,1" \
  --output "$CONTROLLED_DATA_DIR" \
  --runs 1
```

O run gerado deve ser `split_id=1`, usar `split_seed=42` e produzir
`manifest.vls` com registros tipados para `original`, `q10`, `q5` e `q1`.

### Passo 4 - Validar o gate de dados

Antes do treino:

1. confirme que os quatro conjuntos de `{class}/{stem}` são idênticos;
2. confirme que cada stem pertence ao mesmo split em todas as qualidades;
3. confirme `n_train`, `n_val` e `n_test` idênticos por qualidade;
4. confirme ausência de sobreposição entre treino, validação e teste;
5. registre o hash do manifest.

```bash
sha256sum "$CONTROLLED_DATA_DIR/manifest.vls"
cd cnn
uv run pytest tests -q
cd ..
```

Qualquer falha bloqueia os passos seguintes.

### Passo 5 - Executar o piloto MobileNetV2

O piloto usa uma única configuração científica, variando apenas a qualidade de
treino, a qualidade de teste e `data_order_id`:

```text
protocol = controlled-v1
model = MobileNetV2
manifest_path = $CONTROLLED_DATA_DIR/manifest.vls
split_id = 1
split_seed = 42
model_init_seed = 42
augmentation_seed = 42
augmentation_policy = v1
train_quality = original | q10 | q5 | q1
test_quality = original | q10 | q5 | q1
data_order_id = 0 | 1
data_order_seed = 42 + data_order_id * 1000
```

O runner idempotente materializa as 32 células de avaliação e pula somente runs
comprovadamente concluídos para a mesma chave completa.

### Passo 6 - Auditar a rastreabilidade

Para cada run, confira no Sacred e no CSV:

- commit do código;
- caminho e SHA-256 do manifest;
- `protocol`, modelo, qualidades de treino e teste;
- `split_id`, `data_order_id` e os quatro seeds;
- política de augmentation e sua versão;
- hiperparâmetros, estado final e caminho do checkpoint;
- métricas limpas por split.

Runs incompletos ou sem esses campos devem ser reexecutados, não preenchidos
manualmente.

### Passo 7 - Escalar para resultado oficial

Depois de validar o piloto, execute a mesma matriz com
`data_order_id in {0, 1, 2, 3, 4}`. Não altere simultaneamente hiperparâmetros,
split ou política de augmentation. Agregue resultados entre ordens somente
depois de preservar também os valores individuais.

### Passo 8 - Avaliação adversarial

Ataques FGSM e PGD só entram depois dos gates de dados, reprodutibilidade e do
runner controlado. Modelos antigos podem ser usados para validar tecnicamente o
wrapper ART, com essa classificação explícita. Métricas adversariais oficiais
exigem checkpoints `protocol=controlled-v1` e as cinco ordens oficiais.

## 10. Checklist de publicação

- [ ] Dataset identificado como Animals-10 e inventário de entrada preservado.
- [ ] `original`, `q10`, `q5` e `q1` têm stems, splits e contagens idênticos.
- [ ] `manifest.vls`, `split_id=1` e SHA-256 registrados.
- [ ] Quatro seeds independentes registrados.
- [ ] Augmentation determinística `v1` registrada.
- [ ] Matriz 4 x 4 completa para cada ordem declarada.
- [ ] Cinco `data_order_id` presentes para resultado oficial.
- [ ] Métricas limpas e adversariais usam as definições deste documento.
- [ ] Resultados técnicos estão separados dos oficiais.
- [ ] Áudio e vídeo não foram incluídos neste ciclo.
