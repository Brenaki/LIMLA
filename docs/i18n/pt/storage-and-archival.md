# Armazenamento e arquivamento

> Versão em português. O documento canônico está em
> [`docs/storage-and-archival.md`](../../storage-and-archival.md).

Este documento descreve como o LIMLA armazena seus artefatos pesados entre discos,
o que é regenerável versus insubstituível, e como arquivar o ciclo Animals-10 num
único container verificado para liberar as cópias de trabalho — por exemplo para
liberar espaço antes de rodar um segundo benchmark
([`imagenette-benchmark.md`](imagenette-benchmark.md)) ou uma nova mídia.

## 1. Layout de disco

O repositório mantém só código, docs e CSVs pequenos no disco primário. Os
artefatos pesados vivem em discos externos, acessados por symlinks no repo:

| Symlink (no repo) | Alvo | Conteúdo |
|---|---|---|
| `compressed` | `/data/nvme/LIMLA/compressed` | Dataset derivado (`original` + q10/q5/q1) + `manifest.vls` |
| `cnn/out` | `/data/hd/LIMLA/out` | Checkpoints de treino (`best.pt`, `last.pt`) |
| `cnn/sacred_runs` | `/data/hd/LIMLA/sacred_runs` | Proveniência/logs Sacred por run |

`raw-img/` (a pasta bruta do Animals-10) e os CSVs consolidados (`cnn/*.csv`,
`cnn/results/`) ficam no disco primário.

## 2. Regenerável vs. insubstituível

Antes de apagar qualquer coisa, classifique o que se perderia:

| Ativo | Tamanho típico | Regenerável? | Notas |
|---|---:|---|---|
| `raw-img/` | ~0,6 GB | Re-baixável do Kaggle, mas **âncora de reprodução** | Os bytes exatos definem os 51 pulados/ilegíveis (26 179 → 26 128). Um download diferente pode mudar esse conjunto e quebrar a paridade de split. Trate como quase-insubstituível. |
| `compressed/` | ~5 GB | **Sim** — 100% derivado | Determinístico a partir de `raw-img` (`split_seed=42`) com um `cargo run`. Guarde só `manifest.vls` (+`classes.json`) para preservar o contrato de split barato. |
| `cnn/out` (checkpoints) | ~18 GB | Sim, mas **caro** | A matriz controlada inteira (60 treinos em GPU). Ataques (FGSM/PGD) precisam dos **pesos exatos**; regenerar é custoso. |
| `cnn/sacred_runs` | ~9 GB | Não (cópia fiel) | Proveniência/logs; não recriável identicamente. |
| CSVs, `results/`, docs | KB | versionado no git | A saída científica. Seguro de qualquer forma. |

**Não "remova tudo".** Apagar `raw-img` + checkpoints quebra a reprodução dos
resultados controlados exatos (os ataques são gradient-based e precisam dos pesos
exatos; a paridade de split precisa dos bytes exatos da fonte). Arquive primeiro.

## 3. Arquivar o ciclo completo

[`scripts/archive_limla_full.sh`](../../../scripts/archive_limla_full.sh) empacota
tudo num único `.tar.zst` em `/data/hd`. Segue os symlinks (`tar -h`,
`--dereference`) para o arquivo guardar os **dados reais**, não links quebrados —
esta é a flag crítica; sem ela o container ficaria vazio dos artefatos pesados.

```bash
./scripts/archive_limla_full.sh
```

Passos executados:

1. **Preflight** — lista cada item com seu tamanho e mostra o espaço livre no
   destino.
2. **Arquivar** — `tar -c -h --totals --use-compress-program='zstd -T0 -3'` sobre
   `raw-img`, `compressed`, `cnn/out`, `cnn/sacred_runs`, `cnn/results` e os CSVs
   de resultado, gravando `/data/hd/LIMLA/archive/LIMLA-full-<STAMP>.tar.zst`.
3. **Verificar** — `zstd -t` (valida o container inteiro), uma lista de arquivos
   de topo (`.filelist`) e um `sha256sum` (`.sha256`).

Sobrescreva o nível de compressão com
`ZSTD_LEVEL=6 ./scripts/archive_limla_full.sh` (maior = menor/mais lento; os
payloads `.pt` e JPEG comprimem pouco).

## 4. Limpeza (só depois de `ZSTD OK`)

O script **não apaga nada**; ele imprime os comandos de limpeza. Rode-os você
mesmo só depois de a verificação imprimir `ZSTD OK`:

```bash
rm -rf /data/nvme/LIMLA/compressed/*      # ~5 GB, mantém a pasta + symlink
rm -rf /data/hd/LIMLA/out/*               # ~18 GB checkpoints
rm -rf /data/hd/LIMLA/sacred_runs/*       # ~9 GB proveniência
rm -rf raw-img/*                          # ~0,6 GB bruto
```

Apagar o **conteúdo** (não os diretórios) preserva os symlinks, então o pipeline
funciona após um restore ou uma regeneração sem reconfigurar os links.

## 5. Restaurar

```bash
cd /home/cbnk/Documents/github/LIMLA
tar -x -I zstd -f /data/hd/LIMLA/archive/LIMLA-full-<STAMP>.tar.zst
```

No restore as entradas dereferenciadas extraem como **diretórios reais**
(`compressed/`, `cnn/out`, `cnn/sacred_runs`) no lugar dos symlinks; recrie os
symlinks depois se quiser o layout de disco externo de volta. Guarde o `.sha256`
junto do arquivo como registro de integridade.

## 6. Orientação de espaço para expansão

O gargalo **não** é o ciclo Animals-10. No momento desta escrita `/data/hd` tem
~277 GB livres, `/data/nvme` ~38 GB, primário ~33 GB. Adicionar um segundo
benchmark de **imagem** (Imagenette bruto ~1,5 GB + variantes derivadas alguns GB)
cabe no `/data/hd` sem limpeza — o pipeline do Imagenette manda a saída pra lá por
padrão. Só uma nova **mídia** (vídeo/áudio, centenas de GB) justificaria arquivar
e limpar o Animals-10, e essas estão diferidas por critério
([`expansion-criteria.md`](expansion-criteria.md) §2).

## 7. Documentos relacionados

- [`imagenette-benchmark.md`](imagenette-benchmark.md) — segundo benchmark cuja
  saída vai pro `/data/hd`, independente das cópias de trabalho do Animals-10.
- [`reproduction-guide.md`](reproduction-guide.md) — o ciclo que produziu os
  artefatos arquivados.
- [`datasets.md`](datasets.md) — dataset card do Animals-10 e inventário de
  integridade.
