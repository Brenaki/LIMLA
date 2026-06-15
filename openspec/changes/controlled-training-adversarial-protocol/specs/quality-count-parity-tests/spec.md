# Spec: quality-count-parity-tests

**Relação com a change:** `controlled-training-adversarial-protocol` (Issue #21, Marco M1).
**Contexto:** O baseline `original` só é válido se compartilhar exatamente o mesmo split e as mesmas contagens das qualidades comprimidas.
**Objetivo:** Testar automaticamente a paridade de stems e contagens entre `original`, `q10`, `q5` e `q1`.
**Escopo:** Testes Python em `cnn/tests`. **Fora de escopo:** lógica de geração de dados ou alteração do manifest.
**Dependências:** depende da Issue #19; bloqueia Issues #22 e #27.

## ADDED Requirements

### Requirement: Paridade de stems por split
O sistema SHALL ter teste automatizado que verifica, para `split_id=1`, que `original`, `q10`, `q5` e `q1` possuem conjuntos idênticos de `{class}/{stem}` em `train`, `val` e `test`.

#### Scenario: Stems iguais entre qualidades
- **WHEN** os datasets manifest-driven são carregados para `original/q10/q5/q1` no `split_id=1`
- **THEN** cada split contém exatamente o mesmo conjunto de stems em todas as qualidades

### Requirement: Paridade de contagens por split
O sistema SHALL ter teste automatizado que verifica, para `split_id=1`, que `n_train`, `n_val` e `n_test` são idênticos entre `original`, `q10`, `q5` e `q1`.

#### Scenario: Contagens iguais entre qualidades
- **WHEN** os datasets manifest-driven são carregados para cada qualidade controlada
- **THEN** as contagens por split são iguais entre todas as qualidades

### Requirement: Falha diagnóstica em divergência
O teste SHALL falhar com mensagem que identifique a qualidade e o split divergentes quando houver diferença de stems ou contagem.

#### Scenario: Divergência reporta qualidade e split
- **WHEN** uma qualidade perde uma imagem de um split
- **THEN** a falha aponta a qualidade e o split afetados
