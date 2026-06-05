# Spec: controlled-protocol-doc

**Relação com a change:** `controlled-training-adversarial-protocol` (Issue #1, Marco M1).
**Contexto:** Sem um protocolo científico documentado e congelado, os resultados de treino e de robustez não são comparáveis nem publicáveis.
**Objetivo:** Documentar o protocolo `controlled-v1` e o guia de reprodução.
**Escopo:** Documentação (`docs/`). **Fora de escopo:** código de treino/ataque, áudio/vídeo.
**Dependências:** bloqueia todas as demais. **Riscos:** divergência entre doc e implementação — mitigar revisando ao fim de cada marco.

## ADDED Requirements

### Requirement: Documento do protocolo controlado v1
O sistema SHALL fornecer um documento em `docs/` que defina o protocolo `controlled-v1`, incluindo dataset (Animals-10), qualidades (`original`, `q10`, `q5`, `q1`), split 80/10/10 fixo via `manifest.vls` com `split_id=1`, os quatro seeds independentes, a política de augmentation versionada e as métricas (Accuracy, Loss, Precision, Recall, F1; Robust Accuracy, TASR, ΔAcc).

#### Scenario: Documento descreve seeds e ordens
- **WHEN** um pesquisador consulta o documento do protocolo
- **THEN** encontra `split_seed=42`, `model_init_seed=42`, `augmentation_seed=42`, `data_order_seed=42+data_order_id*1000`, com `data_order_id ∈ {0,1}` para piloto e `{0,1,2,3,4}` para resultado oficial

#### Scenario: Documento define matriz treino x teste
- **WHEN** o documento é lido
- **THEN** especifica a avaliação homogênea (train Qx → test Qx) e heterogênea (train Qx → test Qy) sobre `original/q10/q5/q1`

### Requirement: Distinção entre resultado oficial e validação técnica
O documento SHALL definir explicitamente que apenas modelos treinados com `protocol=controlled-v1` produzem resultados oficiais, e que modelos antigos servem apenas para validação técnica.

#### Scenario: Critério de oficialidade
- **WHEN** um resultado adversarial é gerado a partir de um modelo antigo
- **THEN** o documento determina que ele seja classificado como validação técnica, não publicável

### Requirement: Guia de reprodução
O documento SHALL incluir um guia passo a passo para reproduzir o piloto e a matriz controlada (geração de dados, manifest, treino, avaliação, ataque).

#### Scenario: Reprodução do piloto
- **WHEN** um novo colaborador segue o guia
- **THEN** consegue executar o piloto MobileNetV2 com `seed=42` e `split_id=1` sem decisões ambíguas
