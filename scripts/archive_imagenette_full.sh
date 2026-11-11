#!/usr/bin/env bash
# archive_imagenette_full.sh
# Empacota TUDO do ciclo Imagenette (imagenette2, imagenette-raw, compressed_imagenette,
# checkpoints, sacred, CSVs) em UM arquivo .tar.zst no /data/hd. Segue symlinks (-h)
# para gravar os dados reais. Espelha scripts/archive_limla_full.sh (Animals-10) com os
# paths SEPARADOS do Imagenette.
# NAO apaga nada: arquiva + verifica, depois imprime os comandos de limpeza p/ voce rodar.
set -euo pipefail

# ---------------- config ----------------
REPO=/home/cbnk/Documents/github/LIMLA
DEST=/data/hd/LIMLA/archive
STAMP=$(date +%Y%m%d-%H%M%S)
ARCH="$DEST/LIMLA-imagenette-$STAMP.tar.zst"
ZSTD_LEVEL="${ZSTD_LEVEL:-3}"   # override: ZSTD_LEVEL=6 ./archive_imagenette_full.sh

# saida da compressao Imagenette (NAO e symlink no repo, ao contrario do Animals-10):
# vive direto no /data/hd -> arquivada via `-C` para entrar como topo 'compressed_imagenette/'.
OUTPUT=/data/hd/LIMLA/compressed_imagenette

# itens a arquivar (relativos ao REPO). symlinks resolvidos por -h no tar.
# imagenette-raw e hardlink de imagenette2 (mesmo fs) -> tar dedup por inode, nao dobra.
# cnn/out_imagenette (symlink -> /data/hd) ja contem o tabela_resultados.csv do Imagenette.
# cnn/sacred_runs (symlink -> /data/hd) e COMPARTILHADO entre benchmarks (ver limpeza).
ITEMS=(
  imagenette2
  imagenette-raw
  cnn/out_imagenette
  cnn/sacred_runs
  cnn/results/adversarial_imagenette
  cnn/adversarial_fgsm_imagenette.csv
  cnn/adversarial_scenarios_imagenette.csv
)

# ---------------- preflight ----------------
command -v zstd >/dev/null || { echo "ERRO: zstd nao instalado"; exit 1; }
mkdir -p "$DEST"
cd "$REPO"

echo "== itens a arquivar =="
present=()
for it in "${ITEMS[@]}"; do
  if [ -e "$it" ]; then present+=("$it"); printf '  %-42s %s\n' "$it" "$(du -shL "$it" 2>/dev/null | cut -f1)";
  else echo "  (ausente, pulando) $it"; fi
done
if [ -d "$OUTPUT" ]; then
  printf '  %-42s %s\n' "$OUTPUT" "$(du -shL "$OUTPUT" 2>/dev/null | cut -f1)"
else
  echo "  (ausente, pulando) $OUTPUT"
fi
[ ${#present[@]} -gt 0 ] || [ -d "$OUTPUT" ] || { echo "ERRO: nada para arquivar"; exit 1; }

echo "== espaco livre no destino =="
df -h "$DEST"

# ---------------- arquivar ----------------
echo "== gerando $ARCH (zstd -$ZSTD_LEVEL, dereference) =="
tar_args=( -c -h --totals --use-compress-program="zstd -T0 -$ZSTD_LEVEL" -f "$ARCH" )
[ ${#present[@]} -gt 0 ] && tar_args+=( "${present[@]}" )                      # itens do repo (CWD=$REPO)
[ -d "$OUTPUT" ] && tar_args+=( -C "$(dirname "$OUTPUT")" "$(basename "$OUTPUT")" )  # compressed_imagenette no topo
tar "${tar_args[@]}"

echo "== tamanho final =="
du -h "$ARCH"

# ---------------- verificar ----------------
echo "== verificando integridade (zstd -t) =="
zstd -t "$ARCH" && echo "ZSTD OK"

echo "== conferindo conteudo de topo =="
tar -tf "$ARCH" | tee "$ARCH.filelist" | awk -F/ 'NF>=2{print $1"/"$2}' | sort -u
echo "total de entradas: $(wc -l < "$ARCH.filelist")"

echo "== hash sha256 =="
sha256sum "$ARCH" | tee "$ARCH.sha256"

# ---------------- limpeza (NAO executa) ----------------
cat <<EOF

============================================================
ARQUIVO PRONTO E VERIFICADO:
  $ARCH
  $ARCH.sha256
  $ARCH.filelist

So DEPOIS de confirmar 'ZSTD OK' acima, rode a limpeza voce mesmo:

  rm -rf $OUTPUT/*
  rm -rf /data/hd/LIMLA/out_imagenette/*
  rm -rf $REPO/imagenette-raw/*
  rm -rf $REPO/imagenette2/*

  # sacred_runs e COMPARTILHADO (hoje 64/65 runs = dataset=imagenette).
  # So apague se NAO precisar mais dos runs Sacred do Animals-10 tambem:
  # rm -rf /data/hd/LIMLA/sacred_runs/*

(apaga o CONTEUDO, preserva pastas + symlinks)

Restaurar depois:
  # itens do repo (imagenette2, imagenette-raw, cnn/*):
  cd $REPO && tar -x -I zstd -f $ARCH --exclude='compressed_imagenette*'
  # dataset comprimido de volta ao /data/hd:
  tar -x -I zstd -f $ARCH -C $(dirname "$OUTPUT") compressed_imagenette
============================================================
EOF
