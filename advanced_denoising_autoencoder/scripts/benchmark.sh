#!/usr/bin/env bash
# Train every architecture on one dataset, then compare them side by side.
#
#   scripts/benchmark.sh                                  # Fashion-MNIST, gaussian noise, 20 epochs
#   DATASET=cifar10 NOISE=mixed EPOCHS=30 scripts/benchmark.sh --augment
#
# Extra arguments are forwarded to train.py.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=${DATASET:-fashion_mnist}
NOISE=${NOISE:-gaussian}
EPOCHS=${EPOCHS:-20}
STAMP=$(date +%Y%m%d-%H%M%S)

RUNS=()
for MODEL in conv_ae unet_ae dncnn; do
  NAME="${STAMP}_${DATASET}_${MODEL}"
  python train.py --dataset "$DATASET" --model "$MODEL" --noise-kind "$NOISE" \
                  --epochs "$EPOCHS" --run-name "$NAME" "$@"
  RUNS+=("runs/$NAME")
done

python compare.py --runs "${RUNS[@]}" --out "runs/${STAMP}_${DATASET}_compare"
