import argparse
import csv
import json
import os
import platform
import random
import time
from datetime import datetime

import numpy as np
import torch

from src import stats
from src.inference import load_model

SAVE_DIR = os.environ.get("SAVE_DIR", "saved_model_v5")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results_v5")
stats.PREDS_DIR = os.path.join(RESULTS_DIR, "preds")

ARCHITECTURES = (0, 2, 3, 4, 5)
CONFIGS = [(2, "equal"), (2, "linspace"), (3, "equal"), (3, "linspace"), (3, "inv_linspace"),
           (4, "equal"), (4, "linspace"), (5, "equal"), (5, "linspace")]
SEEDS = range(1, 6)
CHOSEN = (3, "linspace", 0.90)


def checkpoint_path(n):
    return os.path.join(SAVE_DIR, f"mobilenet_r1-last_b{n}_equal_best.pth")


def prediction_tag(n, weights, seed):
    return f"mobilenet_r{seed}-last_b{n}_{weights}_best"


def confidence(logits):
    return torch.softmax(logits, dim=1).max().item()


@torch.inference_mode()
def path_to_exit(model, x, exit_idx):
    for i in range(min(exit_idx + 1, model.n_branches)):
        x = model.stages[i](x)
        confidence(model.exits[i](x))
    if exit_idx == model.n_branches:
        confidence(model._final_logits(x))


def measure(models, repetitions, warmup, rng):
    image = torch.randn(1, 3, 32, 32)
    paths = [(n, k) for n, model in models.items() for k in range(model.n_branches + 1)]
    for n, k in paths:
        for _ in range(warmup):
            path_to_exit(models[n], image, k)
    times = {path: [] for path in paths}
    for _ in range(repetitions):
        rng.shuffle(paths)
        for n, k in paths:
            start = time.perf_counter_ns()
            path_to_exit(models[n], image, k)
            times[(n, k)].append((time.perf_counter_ns() - start) / 1e6)
    return {path: np.array(values) for path, values in times.items()}


def exit_rows(models, times):
    rows = []
    for n, model in models.items():
        macs = [m / 1e6 for m in model.profile_exit_macs()]
        for k, cum_macs in enumerate(macs):
            t = times[(n, k)]
            rows.append({
                "arquitetura": f"b{n}",
                "saida": "final" if k == model.n_branches else k + 1,
                "bloco": "" if k == model.n_branches else model.exit_positions[k],
                "macs_acum_M": cum_macs,
                "mediana_ms": float(np.median(t)),
                "media_ms": float(t.mean()),
                "p25_ms": float(np.percentile(t, 25)),
                "p75_ms": float(np.percentile(t, 75)),
                "p95_ms": float(np.percentile(t, 95)),
                "medicoes": len(t),
            })
    return rows


def cascade_row(n, weights, seed, p_tar, kind, mode, median, b0_ms, b0_macs):
    d = stats.load(prediction_tag(n, weights, seed), "test")
    _, macs, exit_idx = stats.cascade(d, mode, p_tar)
    fractions = np.bincount(exit_idx, minlength=n + 1) / len(exit_idx)
    expected_ms = float(fractions @ median[n])
    return {
        "configuracao": f"b{n} {weights}",
        "semente": seed,
        "limiar": kind,
        "p_tar": p_tar,
        "modo": mode,
        "macs_M": macs,
        "macs_pct_b0": 100 * macs / b0_macs,
        "tempo_ms": expected_ms,
        "tempo_pct_b0": 100 * expected_ms / b0_ms,
        "fracao_por_saida_pct": " / ".join(f"{100 * f:.1f}" for f in fractions),
    }


def cascade_rows(median, b0_ms, b0_macs, mode):
    rows = []
    for n, weights in CONFIGS:
        for seed in SEEDS:
            args = (median, b0_ms, b0_macs)
            for p_tar in stats.P_TAR_LIST:
                rows.append(cascade_row(n, weights, seed, p_tar, "grade", mode, *args))
            operating = stats.select_ptar(prediction_tag(n, weights, seed), mode)
            rows.append(cascade_row(n, weights, seed, operating, "ponto_operacao", mode, *args))
    return rows


def environment(threads):
    cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                if line.startswith("model name")), platform.processor())
    return {
        "data": datetime.now().isoformat(timespec="seconds"),
        "cpu": cpu,
        "cpus_permitidas": sorted(os.sched_getaffinity(0)),
        "threads_intra": threads,
        "threads_inter": torch.get_num_interop_threads(),
        "torch": torch.__version__,
        "mkldnn": torch.backends.mkldnn.is_available(),
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "paralelismo": torch.__config__.parallel_info(),
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(exits, cascades, b0_ms):
    print("\nTempo até cada saída (mediana, ms), uma imagem por vez:")
    for row in exits:
        print(f"  {row['arquitetura']:>3} saída {str(row['saida']):>5}: {row['mediana_ms']:6.2f} ms"
              f" (p25 {row['p25_ms']:.2f}, p75 {row['p75_ms']:.2f})"
              f" com {row['macs_acum_M']:5.1f} M MACs")

    def mean_of(rows, key):
        return float(np.mean([r[key] for r in rows]))

    print("\nNo ponto de operação de cada treino, média de 5 treinos:")
    for n, weights in CONFIGS:
        rows = [r for r in cascades if r["configuracao"] == f"b{n} {weights}"
                and r["limiar"] == "ponto_operacao"]
        print(f"  b{n} {weights:<12} MACs {mean_of(rows, 'macs_pct_b0'):5.1f}% do b0 | "
              f"tempo {mean_of(rows, 'tempo_ms'):5.2f} ms, {mean_of(rows, 'tempo_pct_b0'):5.1f}% do b0")

    n, weights, p_tar = CHOSEN
    rows = [r for r in cascades if r["configuracao"] == f"b{n} {weights}"
            and r["limiar"] == "grade" and abs(r["p_tar"] - p_tar) < 1e-9]
    print(f"\nConfiguração escolhida, b{n} {weights} em {p_tar}: MACs "
          f"{mean_of(rows, 'macs_pct_b0'):.1f}% do b0 | tempo {mean_of(rows, 'tempo_ms'):.2f} ms, "
          f"{mean_of(rows, 'tempo_pct_b0'):.1f}% do b0 ({b0_ms:.2f} ms)")


def main():
    parser = argparse.ArgumentParser(
        description="Tempo na CPU até cada saída e tempo médio estimado da cascata")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeticoes", type=int, default=500)
    parser.add_argument("--aquecimento", type=int, default=50)
    parser.add_argument("--modo", default="overall", choices=stats.CALIB_MODES)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    models = {n: load_model(checkpoint_path(n), device)[0] for n in ARCHITECTURES}

    env = environment(args.threads)
    print(f"{env['cpu']} | {args.threads} threads | CPUs permitidas: {env['cpus_permitidas']}")
    print(f"{args.repeticoes} medições por saída, depois de {args.aquecimento} de aquecimento")

    times = measure(models, args.repeticoes, args.aquecimento, random.Random(0))
    exits = exit_rows(models, times)
    median = {n: np.array([r["mediana_ms"] for r in exits if r["arquitetura"] == f"b{n}"])
              for n in ARCHITECTURES}
    b0_ms = float(median[0][0])
    b0_macs = next(r["macs_acum_M"] for r in exits if r["arquitetura"] == "b0")
    cascades = cascade_rows(median, b0_ms, b0_macs, args.modo)

    prefix = os.path.join(RESULTS_DIR, f"latencia_cpu_{args.threads}t")
    write_csv(f"{prefix}_saidas.csv", exits)
    write_csv(f"{prefix}_cascata.csv", cascades)
    with open(f"{prefix}_ambiente.json", "w") as fh:
        json.dump({**env, "repeticoes": args.repeticoes, "aquecimento": args.aquecimento,
                   "modo": args.modo}, fh, indent=2, ensure_ascii=False)

    print_summary(exits, cascades, b0_ms)
    print(f"\nArquivos: {prefix}_saidas.csv, {prefix}_cascata.csv, {prefix}_ambiente.json")


if __name__ == "__main__":
    main()
