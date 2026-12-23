#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")"

TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
export SAVE_DIR="${SAVE_DIR:-saved_model_v5}"
export RESULTS_DIR="${RESULTS_DIR:-results_v5}"
export PLOTS_DIR="${PLOTS_DIR:-plots}"
export TQDM_DISABLE=1
SEEDS="${SEEDS:-1 2 3 4 5}"
STATE_DIR="${STATE_DIR:-logs/recalibrate_v5_state}"
BACKUP_DIR="${BACKUP_DIR:-logs/recalibrate_v5_backup}"
LOG="logs/recalibrate_v5_${TIMESTAMP}.log"
FAILED="logs/recalibrate_v5_${TIMESTAMP}.failed"
mkdir -p logs "$STATE_DIR"
exec 9>"logs/recalibrate_v5.lock"
if ! flock -n 9; then
  echo "A recalibração já está rodando em outro terminal."
  exit 1
fi

step() {
  local desc="$1"; shift
  local start; start=$(date +%s)
  echo "## $(date '+%d/%m %H:%M:%S') INÍCIO: $desc" | tee -a "$LOG"
  if "$@" >> "$LOG" 2>&1; then
    echo "## $(date '+%d/%m %H:%M:%S') OK: $desc ($(( ($(date +%s) - start) / 60 )) min)" | tee -a "$LOG"
    return 0
  fi
  echo "## $(date '+%d/%m %H:%M:%S') FALHOU: $desc" | tee -a "$LOG"
  echo "$desc" >> "$FAILED"
  return 1
}

backup() {
  [ -d "$BACKUP_DIR" ] && return 0
  rm -rf "$BACKUP_DIR.tmp"
  mkdir -p "$BACKUP_DIR.tmp" \
    && cp -a "$SAVE_DIR" "$BACKUP_DIR.tmp/saved_model" \
    && cp -a "$RESULTS_DIR" "$BACKUP_DIR.tmp/results" \
    && cp -a "$PLOTS_DIR" "$BACKUP_DIR.tmp/plots" \
    && mv "$BACKUP_DIR.tmp" "$BACKUP_DIR"
}

run_config() {
  local n="$1" w="$2" v="$3"
  for cv in "$v" "${v}-acc" "${v}-last"; do
    COUNT=$((COUNT + 1))
    local marker="$STATE_DIR/${cv}_b${n}_${w}"
    [ -f "$marker" ] && continue
    echo "== Checkpoint $COUNT de $TOTAL"
    step "CALIBRAÇÃO $cv b$n $w" \
      env N_BRANCHES="$n" LOSS_WEIGHTS_LIST="$w" VARIANT="$cv" uv run python -m src.calibrate \
      || continue
    rm -f "$RESULTS_DIR/cascade_mobilenet_${cv}_b${n}_${w}_best_"*.csv
    step "INFERÊNCIA $cv b$n $w" \
      env N_BRANCHES="$n" LOSS_WEIGHTS_LIST="$w" VARIANT="$cv" uv run python -m src.inference \
      && touch "$marker"
  done
}

START=$(date +%s)
echo "Recalibração iniciada em $(date). Sementes: $SEEDS. Log completo: $LOG"
step "CÓPIA DE SEGURANÇA em $BACKUP_DIR" backup || exit 1

COUNT=0
TOTAL=$(( 30 * $(echo "$SEEDS" | wc -w) ))
for seed in $SEEDS; do
  for n in 2 3 4 5; do
    for w in equal linspace; do
      run_config "$n" "$w" "r$seed"
    done
  done
  run_config 3 equal "s7-14-r$seed"
  run_config 3 inv_linspace "r$seed"
done

if [ -s "$FAILED" ]; then
  echo "Etapas que falharam (rode o script de novo para refazê-las):"
  cat "$FAILED"
  exit 1
fi

step "CONSOLIDAÇÃO stats" uv run python -m src.stats \
  && step "CONSOLIDAÇÃO replicas" uv run python -m src.replicas \
  && step "CONSOLIDAÇÃO per_class" uv run python -m src.per_class \
  && step "CONSOLIDAÇÃO plots" uv run python -m src.plots \
  && step "CONSOLIDAÇÃO reliability" \
    env N_BRANCHES=3 LOSS_WEIGHTS_LIST=linspace VARIANT=r1-last uv run python -m src.reliability \
  && step "VERIFICAÇÃO" uv run python -m src.verify_results \
  || { echo "A consolidação falhou. Veja $LOG e rode o script de novo."; exit 1; }

echo
uv run -q python -m src.verify_minimal | tee -a "$LOG"
echo
echo "Recalibração finalizada em $(date) ($(( ($(date +%s) - START) / 60 )) min). Log completo: $LOG"
