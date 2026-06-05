# Spec: original-baseline-rust

**Relação com a change:** `controlled-training-adversarial-protocol` (Issue #19, Marco M1).
**Contexto:** A pasta `compressed/` só contém `q1/q5/q10`; não há baseline `original` controlado, e `raw-img/` não compartilha o pipeline geométrico.
**Objetivo:** Gerar `compressed/original/` como baseline controlado.
**Escopo:** Pipeline Rust (`src/image/*`, `src/cli.rs`, `src/config.rs`). **Fora de escopo:** schema do manifest (Issue #20), áudio/vídeo.
**Dependências:** depende da Issue #18; bloqueia Issues #20 e #21. **Riscos:** divergência de transform entre original e comprimidas — mitigar reusando o mesmo `ImageTransform`.

## ADDED Requirements

### Requirement: Geração da qualidade original como baseline controlado
O pipeline Rust SHALL gerar a variante `original` aplicando o mesmo pipeline geométrico (resize/crop) das qualidades comprimidas, omitindo apenas o passo de quantização JPEG, salvando em formato sem perdas sob `compressed/original/{class}/{stem}`.

#### Scenario: Original usa o mesmo transform geométrico
- **WHEN** uma imagem é processada para `original` e para `q10`
- **THEN** ambas passam pelo mesmo redimensionamento/corte e diferem apenas pela ausência de compressão JPEG em `original`

#### Scenario: Original salvo sem perdas
- **WHEN** a variante `original` é escrita em disco
- **THEN** o arquivo é gravado em formato lossless (ex.: PNG), sem requantização JPEG do pipeline LIMLA

### Requirement: CLI aceita a qualidade original
A CLI Rust SHALL aceitar a inclusão de `original` (via token ou flag dedicada) sem quebrar o parsing das qualidades numéricas existentes.

#### Scenario: Solicitar original junto das comprimidas
- **WHEN** o usuário solicita qualidades incluindo `original` e `1,5,10`
- **THEN** o pipeline gera `compressed/original/` e `compressed/q1|q5|q10/` na mesma execução
