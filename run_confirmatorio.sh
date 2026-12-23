#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")"

export SAVE_DIR="${SAVE_DIR:-saved_model_confirmatorio}"
export RESULTS_DIR="${RESULTS_DIR:-results_confirmatorio}"
export EPOCHS="${EPOCHS:-200}"
export TQDM_DISABLE=1
FIRST_SEED="${FIRST_SEED:-6}"
PAIRS="${PAIRS:-29}"
SEEDS="${SEEDS:-$(seq -s ' ' "$FIRST_SEED" $((FIRST_SEED + PAIRS - 1)))}"
STATE_DIR="${STATE_DIR:-logs/confirmatorio_state}"
STOP_FILE="${STOP_FILE:-logs/confirmatorio.parar}"
LOCK_FILE="${LOCK_FILE:-logs/confirmatorio.lock}"
MODELS=("3 linspace" "0 equal")

mkdir -p logs "$STATE_DIR" "$SAVE_DIR" "$RESULTS_DIR"

trained() {
  local hist="$SAVE_DIR/history/mobilenet_${1}_b${2}_${3}.csv"
  [ -f "$hist" ] && [ "$(wc -l < "$hist")" -eq $((EPOCHS + 1)) ] \
    && [ -f "$SAVE_DIR/mobilenet_${1}-last_b${2}_${3}_best.pth" ]
}

evaluated() {
  local v="$1" n="$2" w="$3" cv
  for cv in "$v" "${v}-acc" "${v}-last"; do
    [ -f "$STATE_DIR/inferencia_${cv}_b${n}_${w}" ] || return 1
  done
}

running() {
  ! flock -n "$LOCK_FILE" true 2>/dev/null
}

status() {
  local done=0 total=0 seed n w
  echo "Sementes: $SEEDS"
  for seed in $SEEDS; do
    local line="  semente $seed:"
    for model in "${MODELS[@]}"; do
      read -r n w <<< "$model"
      total=$((total + 1))
      if trained "r$seed" "$n" "$w" && evaluated "r$seed" "$n" "$w"; then
        line+=" b$n $w pronto;"
        done=$((done + 1))
      else
        line+=" b$n $w pendente;"
      fi
    done
    echo "$line"
  done
  echo "Concluídos: $done de $total treinos."
  if running; then
    echo "Situação: rodando."
    local last_log
    last_log=$(ls -t logs/confirmatorio_2*.log 2>/dev/null | head -1)
    [ -n "$last_log" ] && grep '^## ' "$last_log" | tail -1
  else
    echo "Situação: parado."
  fi
  [ -f "$STOP_FILE" ] && echo "Parada pedida: o script encerra quando o treino atual terminar."
  return 0
}

case "${1:-rodar}" in
  parar)
    if running; then
      touch "$STOP_FILE"
      echo "Parada pedida. O treino atual vai até o fim, com calibração e inferência, e o script encerra."
      echo "Para retomar depois, rode ./run_confirmatorio.sh de novo."
    else
      echo "O script não está rodando."
    fi
    exit 0 ;;
  continuar)
    rm -f "$STOP_FILE"
    echo "Pedido de parada cancelado."
    exit 0 ;;
  status)
    status
    exit 0 ;;
  rodar) ;;
  *)
    echo "Uso: ./run_confirmatorio.sh [rodar|parar|continuar|status]"
    exit 1 ;;
esac

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "O script já está rodando em outro terminal."
  exit 1
fi
rm -f "$STOP_FILE"

TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
LOG="logs/confirmatorio_${TIMESTAMP}.log"
FAILED="logs/confirmatorio_${TIMESTAMP}.failed"
trap 'echo "Interrompido. O treino em andamento recomeça do zero na próxima execução." | tee -a "$LOG"; exit 130' INT TERM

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

stop_if_requested() {
  if [ -f "$STOP_FILE" ]; then
    rm -f "$STOP_FILE"
    echo "== Parado a pedido em $(date). Rode ./run_confirmatorio.sh para retomar." | tee -a "$LOG"
    exit 0
  fi
}

run_model() {
  local n="$1" w="$2" seed="$3"
  local v="r$seed" split=$((41 + seed)) cv
  if ! trained "$v" "$n" "$w"; then
    stop_if_requested
    step "TREINO b$n $w $v (semente $seed, divisão $split)" \
      env N_BRANCHES="$n" LOSS_WEIGHTS_LIST="$w" VARIANT="$v" \
          TRAIN_SEED="$seed" SPLIT_SEED="$split" PRETRAINED=1 \
          uv run python -m src.train || return
  fi
  for cv in "$v" "${v}-acc" "${v}-last"; do
    local marker="$STATE_DIR/inferencia_${cv}_b${n}_${w}"
    [ -f "$marker" ] && continue
    step "CALIBRAÇÃO $cv b$n $w" \
      env N_BRANCHES="$n" LOSS_WEIGHTS_LIST="$w" VARIANT="$cv" uv run python -m src.calibrate \
      && step "INFERÊNCIA $cv b$n $w" \
      env N_BRANCHES="$n" LOSS_WEIGHTS_LIST="$w" VARIANT="$cv" uv run python -m src.inference \
      && touch "$marker"
  done
}

START=$(date +%s)
echo "Treinos confirmatórios iniciados em $(date). Sementes: $SEEDS. Log: $LOG" | tee -a "$LOG"
for seed in $SEEDS; do
  for model in "${MODELS[@]}"; do
    read -r n w <<< "$model"
    run_model "$n" "$w" "$seed"
  done
  echo "== Semente $seed concluída em $(date) ($(( ($(date +%s) - START) / 60 )) min desde o início)" | tee -a "$LOG"
done
rm -f "$STOP_FILE"

echo "Treinos confirmatórios finalizados em $(date) ($(( ($(date +%s) - START) / 60 )) min)" | tee -a "$LOG"
if [ -s "$FAILED" ]; then
  echo "Etapas que falharam (rode de novo para refazer):"
  cat "$FAILED"
  exit 1
fi
