# Design — controlled-training-adversarial-protocol

## Decisões finais obrigatórias

1. Resultado oficial: `data_order_id = 0, 1, 2, 3, 4` (≥5 ordens).
2. Piloto técnico: `data_order_id = 0, 1`.
3. Dez ordens são extensão futura (apenas se houver orçamento computacional).
4. `original` é **baseline controlado**, não imagem "pura".
5. `original`, `q10`, `q5`, `q1` têm **os mesmos stems, o mesmo split e as mesmas contagens** (`n_train/n_val/n_test` idênticos).
6. `data_order_id` **não** altera split, inicialização do modelo, augmentation, crop, flip ou worker seed.
7. Augmentation determinística por amostra: `hash(stem + augmentation_seed + epoch)`.
8. Modelos antigos servem **apenas** para validação técnica do ART.
9. Resultados oficiais só de modelos `protocol=controlled-v1`.
10. Áudio e vídeo fora do escopo imediato (apenas `kind` futuro no schema).
11. Prioridade máxima: M1 + M2.

## Schema tipado de qualidades (manifest.vls)

Substitui `qualities = [1, 5, 10]` (u8-array) por tabela tipada:

```toml
[[quality]]
id = 0
kind = "original"   # original | jpeg | (futuro: jpeg2000, h264, hevc, mp3, opus)
path = "original"   # subpasta sob compressed/
quality_factor = 0  # 0 = sem compressão JPEG; QF 1-100 caso contrário

[[quality]]
id = 1
kind = "jpeg"
path = "q10"
quality_factor = 10
# ... q5 (id=2), q1 (id=3)
```

O split permanece único: `[[run]] id/train/val/test` por **stem** (`{class}/{stem}`), compartilhado por todas as qualidades. `original` reusa exatamente os mesmos stems.

## Quatro seeds independentes

| Seed | Onde atua | Varia com `data_order_id`? |
|------|-----------|----------------------------|
| `split_seed = 42` | geração do split no manifest (Rust, em build-time) | Não |
| `model_init_seed = 42` | `torch.manual_seed` antes de `build_model` | Não |
| `augmentation_seed = 42` | RNG da augmentation determinística por amostra | Não |
| `data_order_seed = 42 + data_order_id*1000` | generator do sampler/shuffle do DataLoader de treino | **Sim** |

Correção do acoplamento atual: `worker_init_fn` (hoje `torch.initial_seed()`, herdando o seed do shuffle) passa a derivar de `augmentation_seed`, e o generator do DataLoader controla **apenas** a ordem.

## Augmentation determinística por amostra

`RandomCrop`/`RandomHorizontalFlip` deixam de consumir o RNG global no `__getitem__`. Para cada amostra, deriva-se um seed local `seed_local = stable_hash(stem) ^ augmentation_seed ^ epoch` e aplica-se a transformação com um `random.Random(seed_local)`/`torch.Generator`. Resultado: a mesma imagem na mesma época recebe a mesma augmentation, independentemente da ordem de apresentação; varia entre épocas. Política versionada `v1` serializável e registrada no Sacred.

## Wrapper ART (PyTorch)

`PyTorchClassifier` com:
- entrada em `[0,1]` (loader raw, sem `Normalize`);
- `clip_values=(0.0, 1.0)`;
- `preprocessing=(mean, std)` ImageNet (normalização delegada ao wrapper → epsilon interpretável em espaço de pixel);
- `loss=nn.CrossEntropyLoss()`, `input_shape=(3,224,224)`, `nb_classes=len(classes)`.

FGSM (`FastGradientMethod`, `eps ∈ {1,2,4,8}/255`); PGD (`ProjectedGradientDescent`, `eps`, `eps_step`, `max_iter`). Métricas: Robust Accuracy, ΔAcc, TASR, `compute_success`.

## Decomposição de `main_sacred.py`

`main_sacred.py` torna-se um orquestrador fino. Responsabilidades isoladas: protocolo/manifest, dataloader+augmentation, seeding, treino limpo (`use_cases/train.py`), avaliação limpa (`use_cases/evaluate.py`), avaliação adversarial (`use_cases/adversarial.py`), tracking Sacred (camada fina), runners de grid. Use_cases **não importam Sacred**.

## Marcos

- **M1** (issues 1–4): protocolo doc, `original` baseline, manifest tipado, testes de paridade.
- **M2** (issues 5–8): manifest+split_id, 4 seeds, augmentation determinística, rastreabilidade.
- **M3** (issues 9–10): refator de arquitetura, runner idempotente, piloto MobileNetV2.
- **M4** (issue 11): ART standalone FGSM (validação técnica em modelos antigos).
- **M5** (issue 12): VGG16/VGG19 + `data_order_id` 0–4 + PGD nos cenários A/B/C (resultado oficial).
