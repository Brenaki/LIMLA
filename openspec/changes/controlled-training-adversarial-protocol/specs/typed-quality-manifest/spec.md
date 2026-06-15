# Spec: typed-quality-manifest

**Relação com a change:** `controlled-training-adversarial-protocol` (Issue #20, Marco M1).
**Contexto:** O `manifest.vls` representava qualidades como array `u8`, o que não acomoda `original` nem extensões futuras de mídia.
**Objetivo:** Substituir por um schema tipado `{id, kind, path, quality_factor}`.
**Escopo:** Writer Rust do manifest e parser Python de datasets manifest-driven. **Fora de escopo:** mudar lógica de split, áudio/vídeo executável.
**Dependências:** depende da Issue #19; bloqueia Issue #22.

## ADDED Requirements

### Requirement: Manifest escreve qualidades tipadas
O pipeline Rust SHALL escrever cada qualidade como uma tabela `[[quality]]` com `id`, `kind`, `path` e `quality_factor`, usando `kind="original"`, `path="original"`, `quality_factor=0` para o baseline original e `kind="jpeg"`, `path="qN"`, `quality_factor=N` para qualidades JPEG.

#### Scenario: Manifest com original e JPEGs
- **WHEN** o usuário gera `original,10,5,1`
- **THEN** o `manifest.vls` contém quatro tabelas `[[quality]]` tipadas e TOML válido

### Requirement: Split permanece único por stem
O manifest SHALL manter `[[run]] id/train/val/test` como listas de `{class}/{stem}`, compartilhadas por todas as qualidades.

#### Scenario: Split independente de qualidade
- **WHEN** o manifest é gerado com múltiplas qualidades
- **THEN** as listas de split não incluem diretórios de qualidade nem extensões de arquivo

### Requirement: Parser Python resolve paths tipados
O parser Python SHALL interpretar `[[quality]]` e resolver imagens como `compressed/{path}/{class}/{stem}` usando extensões de imagem disponíveis.

#### Scenario: Original lossless
- **WHEN** `ManifestDataset` recebe `quality="original"`
- **THEN** ele carrega imagens sob `compressed/original/{class}/{stem}.png`

### Requirement: Kind desconhecido é extensível
O parser Python SHALL evitar validação global de todos os valores de `kind`, permitindo entradas futuras desconhecidas sem quebrar o carregamento de qualidades conhecidas.

#### Scenario: Manifest contém kind futuro
- **WHEN** o manifest contém uma entrada `kind` desconhecida e o dataset solicita `q5`
- **THEN** o parser ignora a entrada futura e carrega `q5` normalmente
