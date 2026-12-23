import argparse
import math
import os

import numpy as np
import torch

from src.inference import load_model
from src.verify_results import CONFIGS, SAVE_DIR, SEEDS, Data, choose_threshold, forward, load_preds, paired, run_cascade, softmax, tag


def correct_per_seed(label, mode, threshold, data, device):
    if label in ("b0", "b0 do zero"):
        arch = "" if label == "b0" else "scratch-"
        out = []
        for s in SEEDS:
            model, ck = load_model(os.path.join(SAVE_DIR, f"{tag(arch, s, 0, 'equal')}.pth"), device)
            out.append(forward(model, data.x_test, ck, device)[:, -1].argmax(1) == data.y_test)
        return np.array(out), None, None
    config = next(c for c in CONFIGS if c[0] == label)
    _, arch, n, w = config
    out, macs, limits = [], [], []
    for s in SEEDS:
        t = tag(arch, s, n, w)
        dt, dv = load_preds(t, "test"), load_preds(t, "val")
        T = {"none": 1.0, "overall": dt["T_overall"], "branches": dt["T_branches"]}[mode]
        p_tar = threshold if threshold else choose_threshold(softmax(dv["logits"], T), dv["labels"], dv["macs"])
        r = run_cascade(softmax(dt["logits"], T), dt["labels"], p_tar, dt["macs"])
        out.append(r["correct"])
        macs.append(r["macs"])
        limits.append(p_tar)
    return np.array(out), np.array(macs), limits


def main():
    names = [c[0] for c in CONFIGS] + ["b0", "b0 do zero"]
    ap = argparse.ArgumentParser(description="Compara duas configurações treino a treino, no conjunto de teste.")
    ap.add_argument("a", choices=names)
    ap.add_argument("b", choices=names)
    ap.add_argument("--modo", choices=("none", "overall", "branches"), default="overall")
    ap.add_argument("--limiar", type=float, default=None, help="usa este p_tar em vez do escolhido na validação de cada treino")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data() if "b0" in args.a or "b0" in args.b else None
    a, macs_a, lim_a = correct_per_seed(args.a, args.modo, args.limiar, data, device)
    b, macs_b, lim_b = correct_per_seed(args.b, args.modo, args.limiar, data, device)
    acc_a, acc_b = 100 * a.mean(1), 100 * b.mean(1)

    print(f"{'treino':<7}{args.a:>18}{args.b:>18}{'diferença':>12}")
    for i, s in enumerate(SEEDS):
        print(f"{s:<7}{acc_a[i]:>18.2f}{acc_b[i]:>18.2f}{acc_a[i] - acc_b[i]:>+12.2f}")
    if lim_a:
        print(f"limiares de {args.a}: {lim_a}")
    if lim_b:
        print(f"limiares de {args.b}: {lim_b}")
    if macs_a is not None:
        print(f"MACs médios de {args.a}: {macs_a.mean():.2f} M")
    if macs_b is not None:
        print(f"MACs médios de {args.b}: {macs_b.mean():.2f} M")

    p = paired(acc_a, acc_b)
    per_image = 100 * (a.astype(float) - b.astype(float)).mean(0)
    se = per_image.std(ddof=1) / math.sqrt(a.shape[1])
    half = math.hypot(p["half"], 1.96 * se)
    print(f"\ndiferença média: {p['mean']:+.3f} pp, desvio entre treinos {p['sd']:.3f} pp")
    print(f"IC95% entre treinos (t, 4 graus de liberdade): {p['lo']:+.3f} a {p['hi']:+.3f} pp, p = {p['p']:.4f}")
    print(f"treinos com diferença positiva: {p['pos']} de {len(SEEDS)}; negativa: {p['neg']}")
    print(f"erro padrão da amostra de imagens de teste: {se:.3f} pp")
    print(f"IC95% incluindo a amostra de teste: {p['mean'] - half:+.3f} a {p['mean'] + half:+.3f} pp")


if __name__ == "__main__":
    main()
