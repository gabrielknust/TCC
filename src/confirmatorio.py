import argparse
import csv
import math
import os
import re

import numpy as np

from src import stats
from src.stats import cascade, load, select_ptar, temperatures

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results_confirmatorio")
PREDS_DIR = stats.PREDS_DIR = os.path.join(RESULTS_DIR, "preds")

CASCADE_MODEL = "b3_linspace"
BASELINE_MODEL = "b0_equal"
COMPARISONS = [
    ("cascata − b0", "cascade", "b0"),
    ("cascata com a classe da saída final − b0", "cascade_final_rule", "b0"),
    ("cascata − própria saída final", "cascade", "final"),
    ("saída final do b3 − b0", "final", "b0"),
    ("cascata no ponto de operação de cada treino − b0", "operating_point", "b0"),
]


def tag(seed, model):
    return f"mobilenet_r{seed}-last_{model}_best"


def has_predictions(seed):
    return all(os.path.exists(os.path.join(PREDS_DIR, f"{tag(seed, model)}_{split}.npz"))
               for model in (CASCADE_MODEL, BASELINE_MODEL) for split in ("val", "test"))


def available_seeds():
    pattern = re.compile(rf"mobilenet_r(\d+)-last_{CASCADE_MODEL}_best_test\.npz")
    found = (pattern.fullmatch(name) for name in os.listdir(PREDS_DIR))
    return sorted(s for s in (int(m.group(1)) for m in found if m) if has_predictions(s))


def t_cdf(x, df):
    theta = math.atan(abs(x) / math.sqrt(df))
    sin, cos_sq = math.sin(theta), math.cos(theta) ** 2
    if df % 2:
        series = 0.0
        if df > 1:
            term = series = math.cos(theta)
            for k in range(3, df - 1, 2):
                term *= cos_sq * (k - 1) / k
                series += term
        inside = 2 / math.pi * (theta + sin * series)
    else:
        term = series = 1.0
        for k in range(2, df - 1, 2):
            term *= cos_sq * (k - 1) / k
            series += term
        inside = sin * series
    return 0.5 + math.copysign(inside / 2, x)


def t_quantile(p, df):
    low, high = 0.0, 1e4
    for _ in range(200):
        mid = (low + high) / 2
        if t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def run_results(seed, p_tar, mode):
    model = load(tag(seed, CASCADE_MODEL), "test")
    baseline = load(tag(seed, BASELINE_MODEL), "test")
    if not np.array_equal(model["labels"], baseline["labels"]):
        raise RuntimeError(f"semente {seed}: rótulos do b3 e do b0 não batem")
    labels = model["labels"]
    last = model["logits"].shape[1] - 1
    cascade_hit, macs, exit_idx = cascade(model, mode, p_tar)
    cloud = exit_idx == last
    final_hit = model["logits"][:, last].argmax(1) == labels
    scaled = model["logits"] / temperatures(model, mode).reshape(1, -1, 1)
    probs = np.exp(scaled - scaled.max(axis=2, keepdims=True))
    probs /= probs.sum(axis=2, keepdims=True)
    early_class_in_cloud = cloud & (probs.max(axis=2).argmax(axis=1) != last)
    operating_p_tar = select_ptar(tag(seed, CASCADE_MODEL), mode)
    operating_hit, operating_macs, _ = cascade(model, mode, operating_p_tar)
    hits = {
        "cascade": cascade_hit,
        "cascade_final_rule": np.where(cloud, final_hit, cascade_hit),
        "final": final_hit,
        "b0": baseline["logits"][:, -1].argmax(1) == labels,
        "operating_point": operating_hit,
    }
    b0_macs = baseline["cum_macs"][-1] / 1e6
    row = {
        "semente": seed,
        "temperatura_overall": round(model["T_overall"], 4),
        "acc_b0": 100 * hits["b0"].mean(),
        "acc_saida_final_b3": 100 * final_hit.mean(),
        "acc_cascata": 100 * cascade_hit.mean(),
        "acc_cascata_classe_saida_final": 100 * hits["cascade_final_rule"].mean(),
        "macs_cascata_M": macs,
        "macs_b0_M": b0_macs,
        "custo_pct_b0": 100 * macs / b0_macs,
        "frac_borda_pct": 100 * (~cloud).mean(),
        "acc_borda_pct": 100 * cascade_hit[~cloud].mean(),
        "acc_nuvem_pct": 100 * cascade_hit[cloud].mean(),
        "nuvem_com_classe_antecipada_pct": 100 * early_class_in_cloud.mean(),
        "p_tar_ponto_operacao": operating_p_tar,
        "acc_ponto_operacao": 100 * operating_hit.mean(),
        "macs_ponto_operacao_M": operating_macs,
    }
    return hits, row


def bootstrap_interval(differences, draws, rng):
    runs, images = differences.shape
    values = np.empty(draws)
    for i in range(draws):
        run_weights = np.bincount(rng.integers(0, runs, runs), minlength=runs) / runs
        per_image = run_weights @ differences
        values[i] = per_image[rng.integers(0, images, images)].mean()
    return np.percentile(100 * values, [2.5, 97.5])


def compare(name, a, b, all_hits, margin, draws, rng):
    differences = np.array([100 * (h[a].mean() - h[b].mean()) for h in all_hits])
    n = len(differences)
    result = {"comparacao": name, "n": n, "media_pp": differences.mean(),
              "diferencas_pp": " ".join(f"{d:+.2f}" for d in differences)}
    if n < 2:
        return result
    sd = differences.std(ddof=1)
    half = t_quantile(0.975, n - 1) * sd / math.sqrt(n)
    per_image = np.array([h[a].astype(np.float32) - h[b].astype(np.float32) for h in all_hits])
    low, high = bootstrap_interval(per_image, draws, rng)
    result |= {"desvio_pp": sd, "ic95_inf": differences.mean() - half,
               "ic95_sup": differences.mean() + half,
               "ic95_treinos_e_imagens_inf": low, "ic95_treinos_e_imagens_sup": high}
    if margin is not None and sd > 0:
        statistic = (differences.mean() + margin) / (sd / math.sqrt(n))
        result |= {"margem_pp": margin, "p_nao_inferioridade": 1 - t_cdf(statistic, n - 1),
                   "nao_inferior": int(differences.mean() - half > -margin)}
    return result


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Análise dos treinos confirmatórios: b3 linspace contra b0, pareados por semente.")
    parser.add_argument("--limiar", type=float, default=0.90)
    parser.add_argument("--modo", default="overall", choices=("none", "overall", "branches"))
    parser.add_argument("--margem", type=float, default=None,
                        help="margem de não inferioridade, em pontos percentuais")
    parser.add_argument("--sementes", type=int, nargs="*", default=None)
    parser.add_argument("--sorteios", type=int, default=2000)
    args = parser.parse_args()

    seeds = args.sementes or available_seeds()
    missing = [s for s in seeds if not has_predictions(s)]
    if missing:
        raise SystemExit(f"Faltam predições das sementes {missing} em {PREDS_DIR}")
    if not seeds:
        raise SystemExit(f"Nenhum par b3/b0 completo em {PREDS_DIR}")

    all_hits, rows = zip(*(run_results(s, args.limiar, args.modo) for s in seeds))
    rng = np.random.default_rng(0)
    comparisons = [compare(name, a, b, all_hits, args.margem, args.sorteios, rng)
                   for name, a, b in COMPARISONS]

    write_csv(os.path.join(RESULTS_DIR, "confirmatorio_por_treino.csv"), rows)
    write_csv(os.path.join(RESULTS_DIR, "confirmatorio_comparacoes.csv"), comparisons)

    print(f"Sementes: {' '.join(map(str, seeds))} | limiar {args.limiar} | calibração {args.modo}")
    for row in rows:
        print(f"  semente {row['semente']:>3}: b0 {row['acc_b0']:.2f}% | cascata {row['acc_cascata']:.2f}% "
              f"com {row['macs_cascata_M']:.1f} M MACs ({row['custo_pct_b0']:.0f}% do b0) | "
              f"borda {row['frac_borda_pct']:.1f}% | T {row['temperatura_overall']:.2f}")
    for c in comparisons:
        line = f"{c['comparacao']}: {c['media_pp']:+.2f} pp"
        if "ic95_inf" in c:
            line += (f", IC95% {c['ic95_inf']:+.2f} a {c['ic95_sup']:+.2f} (treinos), "
                     f"{c['ic95_treinos_e_imagens_inf']:+.2f} a {c['ic95_treinos_e_imagens_sup']:+.2f} "
                     f"(treinos e imagens)")
        if "nao_inferior" in c:
            verdict = "não inferior" if c["nao_inferior"] else "não inferioridade não demonstrada"
            p_value = c["p_nao_inferioridade"]
            p_text = "p < 0.0001" if p_value < 1e-4 else f"p = {p_value:.4f}"
            line += f"; margem {c['margem_pp']} pp: {verdict} ({p_text})"
        print(line)


if __name__ == "__main__":
    main()
