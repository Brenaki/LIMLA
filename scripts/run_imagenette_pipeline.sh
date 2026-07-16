#!/usr/bin/env bash
# run_imagenette_pipeline.sh
# Roda o ciclo controlled-v1 completo sobre o Imagenette (imagenette2 baixado do fast.ai),
# espelhando docs/reproduction-guide.md mas com paths SEPARADOS do Animals-10.
#
# Imagenette2 vem pre-split (train/ 70%, val/ 30%, .JPEG maiusculo). controlled-v1 faz o
# PROPRIO split 80/10/10 a partir de uma arvore class-folder unica, entao fase 1 consolida
# train+val por classe (hardlinks, extensao -> .jpeg minuscula p/ o glob do collector.rs casar).
#
# 10 classes (synset -> label):
#   n01440764 tench            n03028079 church          n03425413 gas pump
#   n02102040 English springer n03394916 French horn     n03445777 golf ball
#   n02979186 cassette player  n03417042 garbage truck   n03888257 parachute
#   n03000684 chain saw
#
# Uso:
#   ./run_imagenette_pipeline.sh restructure          # so a fase de consolidacao
#   ./run_imagenette_pipeline.sh restructure compress # consolida + comprime (Rust)
#   ./run_imagenette_pipeline.sh pilot                # piloto MobileNetV2 (valida protocolo)
#   ./run_imagenette_pipeline.sh matrix               # matriz oficial 3x4x5 = 60 treinos (GPU pesado)
#   ./run_imagenette_pipeline.sh adversarial          # FGSM+PGD cenarios A/B/C
#   ./run_imagenette_pipeline.sh stats                # ANOVA + pos-hoc
#   ./run_imagenette_pipeline.sh all                  # tudo em ordem (MUITO pesado)
set -euo pipefail

# ---------------- config ----------------
REPO=/home/cbnk/Documents/github/LIMLA
SRC=$REPO/imagenette2                                   # dataset baixado (train/ val/)
RAW=${RAW:-$REPO/imagenette-raw}                        # arvore class-folder consolidada
OUTPUT=${OUTPUT:-/data/hd/LIMLA/compressed_imagenette}  # saida compressao + manifest.vls
MANIFEST="$OUTPUT/manifest.vls"
CKPT_DIR=${CKPT_DIR:-out_imagenette/models}             # checkpoints em out_imagenette/models/ (relativo a cnn/);
                                                        # o runner deriva o CSV de output_dir.parent -> out_imagenette/tabela_resultados.csv,
                                                        # isolando os resultados imagenette do CSV Animals-10 (cnn/tabela_resultados.csv).
                                                        # out_imagenette e symlink -> /data/hd, entao checkpoints+CSV ficam fora do /home.
DATASET_TAG=imagenette
EPOCHS=${EPOCHS:-50}
SPLIT_ID=1

CLASSES=(n01440764 n02102040 n02979186 n03000684 n03028079 \
         n03394916 n03417042 n03425413 n03445777 n03888257)

log(){ printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }

# ---------------- fase: restructure ----------------
phase_restructure(){
  log "restructure: $SRC/{train,val} -> $RAW (hardlinks, .jpeg)"
  [ -d "$SRC/train" ] && [ -d "$SRC/val" ] || { echo "ERRO: $SRC/train ou /val ausente"; exit 1; }
  rm -rf "$RAW"; mkdir -p "$RAW"
  local total=0
  for c in "${CLASSES[@]}"; do
    mkdir -p "$RAW/$c"
    for split in train val; do
      local pfx=${split:0:1}   # t / v  (evita colisao de nome entre train e val)
      shopt -s nullglob
      for f in "$SRC/$split/$c"/*.JPEG; do
        ln "$f" "$RAW/$c/${pfx}_$(basename "${f%.JPEG}").jpeg"
        total=$((total+1))
      done
      shopt -u nullglob
    done
    printf '  %s  %s imgs\n' "$c" "$(ls "$RAW/$c" | wc -l)"
  done
  echo "total consolidado: $total imgs em ${#CLASSES[@]} classes"
  [ "$total" -gt 0 ] || { echo "ERRO: nada consolidado (extensao/paths?)"; exit 1; }
}

# ---------------- fase: compress (Rust) ----------------
phase_compress(){
  log "compress: cargo run -> $OUTPUT (original + q10/q5/q1)"
  [ -d "$RAW" ] || { echo "ERRO: rode 'restructure' antes"; exit 1; }
  mkdir -p "$OUTPUT"
  cd "$REPO"
  cargo run --release -- --path "$RAW" --quality "original,1,5,10" \
    --output "$OUTPUT" --runs 1
  [ -f "$MANIFEST" ] || { echo "ERRO: manifest nao gerado em $MANIFEST"; exit 1; }
  echo "manifest: $MANIFEST"
}

# ---------------- fase: parity (gate de codigo) ----------------
phase_parity(){
  log "parity: cargo test + pytest (valida pipeline, nao depende do dataset)"
  cd "$REPO"; cargo test --release
  cd "$REPO/cnn"; uv run pytest tests/ -q
}

# ---------------- fase: pilot ----------------
phase_pilot(){
  log "pilot: MobileNetV2, data_order 0-1 (valida protocolo antes da matriz)"
  cd "$REPO/cnn"
  uv run python scripts/run_experiments_sacred.py \
    --data_dir "$OUTPUT" --manifest "$MANIFEST" \
    --output_dir "$CKPT_DIR" --dataset "$DATASET_TAG" \
    --models MobileNetV2 --train_qualities original 10 5 1 \
    --seeds 42 --split_id "$SPLIT_ID" --data_order_ids 0 1 \
    --epochs "$EPOCHS" --pilot --skip_existing
}

# ---------------- fase: matrix (oficial 3x4x5=60) ----------------
phase_matrix(){
  log "matrix: 3 modelos x 4 qualidades x 5 data_orders = 60 treinos (GPU pesado)"
  cd "$REPO/cnn"
  uv run python scripts/run_experiments_sacred.py \
    --data_dir "$OUTPUT" --manifest "$MANIFEST" \
    --output_dir "$CKPT_DIR" --dataset "$DATASET_TAG" \
    --models MobileNetV2 VGG16 VGG19 --train_qualities original 10 5 1 \
    --seeds 42 --split_id "$SPLIT_ID" --data_order_ids 0 1 2 3 4 \
    --epochs "$EPOCHS" --skip_existing
}

# ---------------- fase: adversarial (FGSM+PGD A/B/C) ----------------
phase_adversarial(){
  log "adversarial: FGSM (validacao) + PGD (oficial), cenarios A/B/C"
  cd "$REPO/cnn"
  uv run python scripts/run_adversarial_matrix.py \
    --data_dir "$OUTPUT" --manifest "$MANIFEST" \
    --output_dir "$CKPT_DIR" \
    --models MobileNetV2 VGG16 VGG19 --train_qualities original 10 5 1 \
    --seed 42 --split_id "$SPLIT_ID" --data_order_ids 0 1 2 3 4 \
    --fgsm_epsilons "1,2,4,8" --epsilons "4,8" \
    --jpeg_qualities "10,5,1" --scenarios "A,B,C" --protocol controlled-v1 \
    --fgsm_output adversarial_fgsm_imagenette.csv \
    --pgd_output adversarial_scenarios_imagenette.csv
}

# ---------------- fase: stats ----------------
phase_stats(){
  log "stats: ANOVA + Tukey/Games-Howell"
  cd "$REPO/cnn"
  uv run python scripts/analyze_adversarial_stats.py \
    --fgsm_csv adversarial_fgsm_imagenette.csv \
    --pgd_csv adversarial_scenarios_imagenette.csv \
    --output_dir results/adversarial_imagenette
}

# ---------------- dispatcher ----------------
[ $# -gt 0 ] || { grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0; }
for phase in "$@"; do
  case "$phase" in
    restructure) phase_restructure ;;
    compress)    phase_compress ;;
    parity)      phase_parity ;;
    pilot)       phase_pilot ;;
    matrix)      phase_matrix ;;
    adversarial) phase_adversarial ;;
    stats)       phase_stats ;;
    all)         phase_restructure; phase_compress; phase_parity; \
                 phase_pilot; phase_matrix; phase_adversarial; phase_stats ;;
    *) echo "fase desconhecida: $phase"; exit 1 ;;
  esac
done
log "concluido: $*"
