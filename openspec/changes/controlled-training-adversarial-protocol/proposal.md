## Why

O ciclo experimental anterior do LIMLA (MobileNetV2/VGG16/VGG19 × Original/Q10/Q5/Q1 × múltiplas seeds) é válido como resultado parcial, mas não é suficientemente controlado para servir de base aos testes adversariais. O relatório semestral e o `PDR.md` exigem, antes da fase de robustez, um protocolo reprodutível com seed fixa, split explícito, ordem de apresentação isolada das demais fontes de aleatoriedade, política de augmentation congelada e rastreabilidade completa via Sacred. Sem isso, os resultados adversariais (FGSM/PGD via ART) não podem ser considerados oficiais.

## What Changes

- Gerar a qualidade **`original`** como baseline controlado (mesmo pipeline geométrico das comprimidas, pulando apenas a quantização JPEG), com **mesmos stems, mesmo split e mesmas contagens** de Q10/Q5/Q1.
- Substituir o schema frágil de qualidades por um **schema tipado** `{id, kind, path, quality_factor}` (**BREAKING** no formato do `manifest.vls`).
- Conectar o **manifest-mode** ao entry point Sacred com **`split_id`** explícito (substitui a varredura de pastas em folder-mode).
- Separar a aleatoriedade em **quatro seeds independentes**: `split_seed`, `model_init_seed`, `augmentation_seed`, `data_order_seed = 42 + data_order_id*1000`.
- Tornar a **augmentation determinística por amostra** via `hash(stem + augmentation_seed + epoch)`.
- Registrar no Sacred e nos CSVs: hash do manifest, `split_id`, `data_order_id`, os quatro seeds, a política de augmentation e o carimbo `protocol=controlled-v1`.
- Decompor `main_sacred.py` (evitar "God script") em módulos de responsabilidade única.
- Criar **runner idempotente** para a matriz treino × teste (homogênea e heterogênea).
- Implementar **pipeline adversarial ART**: FGSM standalone, depois PGD com cenários (ataque→compressão, compressão→ataque, cruzado por qualidade).
- Documentar o protocolo `controlled-v1` e o guia de reprodução.
- Fora do escopo imediato: áudio e vídeo (apenas `kind` futuro no schema).

## Capabilities

### New Capabilities
- `controlled-protocol-doc`: Documentação do protocolo científico `controlled-v1` (dataset, qualidades, split, seeds, augmentation, métricas, matriz treino×teste, oficial vs. validação técnica).
- `original-baseline-rust`: Geração da qualidade `original` como baseline controlado no pipeline Rust.
- `typed-quality-manifest`: Schema tipado de qualidades no `manifest.vls`.
- `quality-count-parity-tests`: Testes de paridade de stems e contagens entre `original` e comprimidas.
- `manifest-sacred-split-id`: Manifest-mode + `split_id` explícito no entry point Sacred.
- `independent-seeds`: Quatro seeds independentes.
- `deterministic-augmentation`: Augmentation determinística por `hash(stem+augmentation_seed+epoch)`.
- `experiment-traceability`: Registro de hash do manifest, seeds, `split_id`, `data_order_id` e `protocol`.
- `training-architecture-refactor`: Decomposição de `main_sacred.py`.
- `idempotent-matrix-runner`: Runner idempotente da matriz treino × teste.
- `art-fgsm-standalone`: Pipeline adversarial standalone com FGSM via ART.
- `pgd-attack-scenarios`: PGD e cenários de ataque × compressão.

### Modified Capabilities
<!-- Nenhuma spec existente em openspec/specs/ — todas as capabilities são novas. -->

## Impact

- **Rust** (`src/image/*`, `src/manifest/*`, `src/cli.rs`, `src/config.rs`): geração de `original` e schema tipado (BREAKING no `manifest.vls`).
- **CNN/Python** (`cnn/main_sacred.py`, `cnn/src/data/*`, `cnn/src/infrastructure/*`, `cnn/src/use_cases/*`, `cnn/scripts/*`): manifest-mode, seeds, augmentation, tracking, refator, runners, adversarial.
- **Dependências**: adiciona `adversarial-robustness-toolbox` ao `cnn/pyproject.toml`.
- **Dados**: regenera `compressed/manifest.vls` e cria `compressed/original/`.
- **Docs**: novo guia de protocolo em `docs/`.
