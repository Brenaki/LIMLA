#!/usr/bin/env bash
# archive_limla_full.sh
# Empacota TUDO do ciclo Animals-10 (raw-img, compressed, checkpoints, sacred, CSVs)
# em UM arquivo .tar.zst no /data/hd. Segue symlinks (-h) para gravar os dados reais.
# NAO apaga nada: arquiva + verifica, depois imprime os comandos de limpeza p/ voce rodar.
set -euo pipefail

# ---------------- config ----------------
REPO=/home/cbnk/Documents/github/LIMLA
DEST=/data/hd/LIMLA/archive
STAMP=$(date +%Y%m%d-%H%M%S)
ARCH="$DEST/LIMLA-full-$STAMP.tar.zst"
ZSTD_LEVEL="${ZSTD_LEVEL:-3}"   # override: ZSTD_LEVEL=6 ./archive_limla_full.sh

# itens a arquivar (relativos ao REPO). symlinks resolvidos por -h no tar.
ITEMS=(
  raw-img
  compressed
  cnn/out
  cnn/sacred_runs
  cnn/results
  cnn/tabela_resultados.csv
  cnn/tabela_resultados_merged.csv
  cnn/adversarial_fgsm.csv
  cnn/adversarial_scenarios.csv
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
[ ${#present[@]} -gt 0 ] || { echo "ERRO: nada para arquivar"; exit 1; }

echo "== espaco livre no destino =="
df -h "$DEST"

# ---------------- arquivar ----------------
echo "== gerando $ARCH (zstd -$ZSTD_LEVEL, dereference) =="
tar -c -h --totals \
  --use-compress-program="zstd -T0 -$ZSTD_LEVEL" \
  -f "$ARCH" \
  "${present[@]}"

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

  rm -rf /data/nvme/LIMLA/compressed/*
  rm -rf /data/hd/LIMLA/out/*
  rm -rf /data/hd/LIMLA/sacred_runs/*
  rm -rf $REPO/raw-img/*

(apaga o CONTEUDO, preserva pastas + symlinks)

Restaurar depois:
  cd $REPO && tar -x -I zstd -f $ARCH
============================================================
EOF
