# Tasks — controlled-training-adversarial-protocol

Cada grupo mapeia a uma spec/issue. Ordem de bloqueio em `design.md`.

## M1 — Base científica (prioridade máxima)

### 1. controlled-protocol-doc (Issue #1)
- [x] Documentar protocolo `controlled-v1`: dataset, qualidades, split, 4 seeds, augmentation, métricas.
- [x] Documentar matriz treino × teste (homogênea + heterogênea).
- [x] Definir critérios de resultado oficial vs. validação técnica.
- [x] Guia de reprodução.

### 2. original-baseline-rust (Issue #19)
- [x] Emitir `compressed/original/{class}/{stem}` com mesmo pipeline geométrico, sem quantização JPEG (lossless).
- [x] Aceitar token/flag `original` na CLI e no parser de qualidades.

### 3. typed-quality-manifest (Issue #20)
- [x] Escrever schema tipado `{id,kind,path,quality_factor}` no writer Rust.
- [x] Atualizar parser Python (`manifest_dataset.py`, `quality_paths.py`).

### 4. quality-count-parity-tests (Issue #21)
- [x] Teste: mesmos stems entre `original/q10/q5/q1`.
- [x] Teste: `n_train/n_val/n_test` idênticos entre qualidades para `split_id=1`.
- [x] Teste: falha aponta qualidade/split divergente quando houver diferença.

## M2 — Reprodutibilidade

### 5. manifest-sacred-split-id (Issue #5)
- [x] Migrar entry point para `create_manifest_*` com `run_id=split_id`.
- [x] Ler qualidades do manifest (sem varrer pastas).

### 6. independent-seeds (Issue #6)
- [x] Módulo `seeding.py` com 4 seeds independentes.
- [x] `worker_init_fn` derivado de `augmentation_seed`; generator do DataLoader só para ordem.

### 7. deterministic-augmentation (Issue #7)
- [ ] Augmentation por `hash(stem+augmentation_seed+epoch)`.
- [ ] Política `v1` serializável.

### 8. experiment-traceability (Issue #8)
- [ ] Registrar manifest hash, split_id, data_order_id, 4 seeds, augmentation_policy, `protocol=controlled-v1` no Sacred e CSV.

## M3 — Experimentos limpos

### 9. training-architecture-refactor (Issue #9)
- [ ] Decompor `main_sacred.py` (train/evaluate/adversarial/tracking/runners).

### 10. idempotent-matrix-runner (Issue #10)
- [ ] Runner idempotente por `(model, train_q, test_q, split_id, data_order_id)`.
- [ ] Piloto MobileNetV2 com `data_order_id ∈ {0,1}`.

## M4 — Adversarial (validação técnica)

### 11. art-fgsm-standalone (Issue #11)
- [ ] Dep ART; `PyTorchClassifier` (clip 0-1, preprocessing mean/std, entrada [0,1]).
- [ ] FGSM + Robust Accuracy/TASR/ΔAcc; protótipo em modelos antigos.

## M5 — Adversarial (oficial)

### 12. pgd-attack-scenarios (Issue #12)
- [ ] PGD; cenários A (ataque→compressão), B (compressão→ataque), C (cruzado por qualidade).
- [ ] Escalar VGG16/VGG19 + `data_order_id` 0–4; resultados oficiais (`controlled-v1`).
