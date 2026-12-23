import glob
import io
import math
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

from src.inference import load_model
from src.model import MobileNetV2EarlyExit

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results_v5")
SAVE_DIR = os.environ.get("SAVE_DIR", "saved_model_v5")
OUT_DIR = os.path.join(RESULTS_DIR, "verificacao")
PREDS_DIR = os.path.join(RESULTS_DIR, "preds")
DATA_ROOT = "./data"
SEEDS = (1, 2, 3, 4, 5)
SELECTIONS = ("last", "acc", "loss")
MODES = ("none", "overall", "branches")
P_TARS = [round(0.50 + 0.05 * i, 2) for i in range(10)] + [0.96, 0.97, 0.98, 0.99]
BUDGETS = (10, 12, 14, 16, 18, 20)
CONFIGS = ([(f"b{n} {w}", "", n, w) for n in (2, 3, 4, 5) for w in ("equal", "linspace")]
           + [("b3 inv_linspace", "", 3, "inv_linspace"), ("v3b", "s7-14-", 3, "equal")])
GRID = [c[0] for c in CONFIGS if c[0] not in ("b3 inv_linspace", "v3b")]
T_CRIT = 2.776445
N_BINS = 15
CHOSEN = "b3 linspace"

report = []


def check(block, item, expected, observed, tol, source=""):
    if isinstance(expected, str):
        ok = str(observed) == expected
    else:
        ok = bool(np.isfinite(observed) and abs(float(observed) - float(expected)) <= tol)
    report.append({"bloco": block, "item": item, "esperado": expected,
                   "obtido": round(float(observed), 4) if isinstance(observed, (float, np.floating)) else observed,
                   "tolerancia": tol, "status": "OK" if ok else "DIVERGE", "fonte": source})
    return ok


def claim(section, item, text, observed, extra=0.0):
    text = text.replace("−", "-").replace(",", ".").strip()
    decimals = len(text.split(".")[1]) if "." in text else 0
    check(f"README {section}", item, float(text), observed,
          0.5 * 10 ** -decimals + 5e-4 + extra, "README.md")


def tag(arch, seed, n, w, sel="last"):
    v = f"{arch}r{seed}"
    v = v if sel == "loss" else f"{v}-{sel}"
    return f"mobilenet_{v}_b{n}_{w}_best"


def load_preds(t, split):
    z = np.load(os.path.join(PREDS_DIR, f"{t}_{split}.npz"))
    return {"logits": z["logits"].astype(np.float32), "labels": z["labels"].astype(np.int64),
            "macs": np.asarray(z["cum_macs"], dtype=np.float64),
            "T_overall": float(z["temperature_overall"]),
            "T_branches": np.asarray(z["temperatures_branches"], dtype=np.float64)}


def softmax(logits, temperature):
    t = np.asarray(temperature, dtype=np.float64)
    t = t.reshape(1, -1, 1) if t.ndim else t
    z = logits / t
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def mode_temperature(d, mode):
    return {"none": 1.0, "overall": d["T_overall"], "branches": d["T_branches"]}[mode]


def run_cascade(probs, labels, p_tar, macs):
    conf, pred = probs.max(axis=2), probs.argmax(axis=2)
    n, e = conf.shape
    rows = np.arange(n)
    exit_idx = np.full(n, e - 1)
    answer = pred[rows, conf.argmax(axis=1)]
    open_ = np.ones(n, dtype=bool)
    for i in range(e):
        stop = open_ & (conf[:, i] >= p_tar)
        exit_idx[stop] = i
        answer[stop] = pred[stop, i]
        open_ &= ~stop
    correct = answer == labels
    edge = exit_idx < e - 1
    return {"correct": correct, "exit": exit_idx, "macs": macs[exit_idx].mean() / 1e6,
            "acc": 100 * correct.mean(), "frac_edge": 100 * edge.mean(),
            "acc_edge": 100 * correct[edge].mean() if edge.any() else np.nan,
            "acc_cloud": 100 * correct[~edge].mean() if (~edge).any() else np.nan}


def choose_threshold(probs, labels, macs):
    final = (probs[:, -1].argmax(axis=1) == labels).mean()
    accs = [(run_cascade(probs, labels, p, macs)["correct"].mean(), p) for p in P_TARS]
    reach = [p for a, p in accs if a >= final]
    if reach:
        return min(reach)
    best = max(a for a, _ in accs)
    return min(p for a, p in accs if a == best)


def t_cdf4(t):
    return 0.5 + t * (t * t + 6) / (2 * (t * t + 4) ** 1.5)


def paired(a, b=None):
    d = np.asarray(a, dtype=float) - (0.0 if b is None else np.asarray(b, dtype=float))
    mean, sd = d.mean(), d.std(ddof=1)
    half = T_CRIT * sd / math.sqrt(len(d))
    t = mean / (sd / math.sqrt(len(d))) if sd > 0 else np.inf
    p = 2 * (1 - t_cdf4(abs(t))) if np.isfinite(t) else 0.0
    return {"mean": mean, "sd": sd, "lo": mean - half, "hi": mean + half, "half": half,
            "pos": int((d > 0).sum()), "neg": int((d < 0).sum()), "p": p, "deltas": d}


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.zeros(len(p))
    worst = 0.0
    for rank, i in enumerate(np.argsort(p)):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def mcnemar_exact(a, b):
    na, nb = int((a & ~b).sum()), int((~a & b).sum())
    n = na + nb
    if n == 0:
        return na, nb, 1.0
    tail = sum(math.comb(n, i) for i in range(min(na, nb) + 1)) / 2 ** n
    return na, nb, min(1.0, 2 * tail)


def ece(conf, correct):
    total = 0.0
    edges = np.linspace(0, 1, N_BINS + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return 100 * total


def nll(logits, labels, temperature):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -logp[np.arange(len(labels)), labels].mean()


def best_temperature(logits, labels, low=0.2, high=15.0, tol=1e-4):
    logits = logits.astype(np.float64)
    g = (math.sqrt(5) - 1) / 2
    c, d = high - g * (high - low), low + g * (high - low)
    fc, fd = nll(logits, labels, c), nll(logits, labels, d)
    while high - low > tol:
        if fc < fd:
            high, d, fd = d, c, fc
            c = high - g * (high - low)
            fc = nll(logits, labels, c)
        else:
            low, c, fc = c, d, fd
            d = low + g * (high - low)
            fd = nll(logits, labels, d)
    return (low + high) / 2


def lbfgs_line_search(logits, labels, device):
    logits = torch.as_tensor(logits, device=device, dtype=torch.float32)
    labels = torch.as_tensor(labels, device=device)
    t = nn.Parameter(torch.full((1,), 1.5, device=device))
    opt = torch.optim.LBFGS([t], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")
    loss = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        v = loss(logits / t, labels)
        v.backward()
        return v

    opt.step(closure)
    return t.item()


class Data:
    def __init__(self):
        train = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=True)
        test = torchvision.datasets.CIFAR10(DATA_ROOT, train=False, download=True)
        self.x_train = torch.from_numpy(train.data).permute(0, 3, 1, 2)
        self.y_train = np.array(train.targets)
        self.x_test = torch.from_numpy(test.data).permute(0, 3, 1, 2)
        self.y_test = np.array(test.targets)
        self.pil_test = test

    def split(self, split_seed):
        g = torch.Generator().manual_seed(split_seed)
        perm = torch.randperm(len(self.y_train), generator=g)
        val = perm[40000:]
        return perm[:40000], val[:5000], val[5000:]


@torch.no_grad()
def forward(model, images, ckpt, device, batch=500):
    mean = torch.tensor(ckpt["norm_mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(ckpt["norm_std"], device=device).view(1, 3, 1, 1)
    chunks = []
    for i in range(0, len(images), batch):
        x = images[i:i + batch].to(device).float().div_(255)
        chunks.append(torch.stack(model((x - mean) / std), 1).cpu())
    return torch.cat(chunks).numpy()


def integrity(device):
    block = "Integridade"
    histories = sorted(glob.glob(os.path.join(SAVE_DIR, "history", "*.csv")))
    check(block, "históricos de treino", 60, len(histories), 0, "saved_model_v5/history")
    lengths, warmup, first_ft, last_lr = [], [], [], []
    for f in histories:
        h = pd.read_csv(f)
        lengths.append(len(h))
        warmup.append(int((h["phase"] == "Warmup").sum()))
        first_ft.append(float(h.loc[h["phase"] == "FineTune", "lr"].iloc[0]))
        last_lr.append(float(h["lr"].iloc[-1]))
    check(block, "históricos com 200 épocas", 60, sum(n == 200 for n in lengths), 0, "history/*.csv")
    check(block, "históricos com 5 épocas de warmup", 60, sum(n == 5 for n in warmup), 0, "history/*.csv")
    check(block, "lr na primeira época de ajuste fino", 1e-4, float(np.max(first_ft)), 1e-9, "history/*.csv")
    check(block, "lr na última época abaixo de 1e-7", 60, sum(v < 1e-7 for v in last_lr), 0, "history/*.csv")
    logs = glob.glob("logs/retrain_v5_2*.log")
    if logs:
        text = "".join(open(f, errors="ignore").read() for f in logs)
        check(block, "treinos concluídos no log", 60, len(re.findall(r"OK: TREINO", text)), 0, "logs/retrain_v5_*.log")
        check(block, "etapas com falha no log", 0, len(re.findall(r"FALHOU", text)), 0, "logs/retrain_v5_*.log")
    check(block, "checkpoints .pth (3 por treino)", 180, len(glob.glob(os.path.join(SAVE_DIR, "*.pth"))), 0, "saved_model_v5")
    n_ok = 0
    versions = set()
    labels = [(c[0], c[1], c[2], c[3]) for c in CONFIGS] + [("b0", "", 0, "equal"), ("b0 do zero", "scratch-", 0, "equal")]
    for label, arch, n, w in labels:
        for s in SEEDS:
            ck = torch.load(os.path.join(SAVE_DIR, f"{tag(arch, s, n, w)}.pth"), map_location="cpu", weights_only=False)
            good = (ck["weight_decay"] == 5e-5 and ck["lr_schedule"] == "cosine" and ck["max_epochs"] == 200
                    and ck["exit_head"] == "bnpool" and ck["epoch"] == 200 and ck["select_metric"] == "last"
                    and ck["train_seed"] == s and ck["split_seed"] == 41 + s
                    and ck["pretrained"] == (arch != "scratch-")
                    and tuple(ck["norm_mean"]) == (0.485, 0.456, 0.406))
            n_ok += int(good)
            versions.add(ck["torch_version"])
    check(block, "checkpoints finais com a receita declarada", 60, n_ok, 0, "metadados dos .pth")
    check(block, "versão do PyTorch nos checkpoints", "2.9.1+cu128", ",".join(sorted(versions)), 0, "metadados dos .pth")


def splits_and_custody(data, device):
    block = "Dados"
    check(block, "imagens de teste por classe", 1000, int(np.bincount(data.y_test).min()), 0, "CIFAR-10 oficial")
    good = 0
    for s in SEEDS:
        tr, vs, vc = data.split(41 + s)
        a, b, c = set(tr.tolist()), set(vs.tolist()), set(vc.tolist())
        sizes = (len(a), len(b), len(c)) == (40000, 5000, 5000)
        disjoint = not (a & b or a & c or b & c)
        good += int(sizes and disjoint)
    check(block, "divisões 40k/5k/5k disjuntas (5 sementes)", 5, good, 0, "torch.randperm(SPLIT_SEED)")

    custody = {"logit": 0.0, "acc": 0.0, "flips": 0, "total": 0, "labels_test": 0, "labels_val": 0, "temps": 0, "n": 0}
    calib, baseline = {}, {}
    gaps = []
    for label, arch, n, w in CONFIGS:
        for s in SEEDS:
            t = tag(arch, s, n, w)
            model, ck = load_model(os.path.join(SAVE_DIR, f"{t}.pth"), device)
            _, vs, vc = data.split(41 + s)
            z_test = forward(model, data.x_test, ck, device)
            z_sel = forward(model, data.x_train[vs], ck, device)
            z_cal = forward(model, data.x_train[vc], ck, device)
            calib[(label, s)] = (z_cal, data.y_train[vc])
            dt, dv = load_preds(t, "test"), load_preds(t, "val")
            custody["n"] += 1
            custody["labels_test"] += int((dt["labels"] == data.y_test).all())
            custody["labels_val"] += int((dv["labels"] == data.y_train[vs]).all())
            custody["temps"] += int(abs(dt["T_overall"] - ck["temperature_overall"]) < 1e-9
                                    and np.allclose(dt["T_branches"], ck["temperatures_branches"]))
            custody["logit"] = max(custody["logit"], float(np.abs(z_test - dt["logits"]).max()))
            a32, a16 = z_test.argmax(2), dt["logits"].argmax(2)
            custody["flips"] += int((a32 != a16).sum())
            custody["total"] += a32.size
            acc32 = 100 * (a32 == data.y_test[:, None]).mean(0)
            acc16 = 100 * (a16 == data.y_test[:, None]).mean(0)
            custody["acc"] = max(custody["acc"], float(np.abs(acc32 - acc16).max()))
            gaps.append({"config": label, "semente": s,
                         "teste": acc32[-1],
                         "val_select": 100 * (z_sel[:, -1].argmax(1) == data.y_train[vs]).mean(),
                         "val_calib": 100 * (z_cal[:, -1].argmax(1) == data.y_train[vc]).mean()})
    block = "Checkpoints e logits"
    n = custody["n"]
    check(block, "rótulos de teste iguais aos oficiais (modelos)", n, custody["labels_test"], 0, "preds/*_test.npz")
    check(block, "rótulos de validação iguais aos da divisão (modelos)", n, custody["labels_val"], 0, "preds/*_val.npz")
    check(block, "temperaturas do .npz iguais às do .pth (modelos)", n, custody["temps"], 0, "preds e .pth")
    check(block, "maior diferença de logit, float32 contra float16", 0.0, custody["logit"], 0.1, "preds/*_test.npz")
    check(block, "maior diferença de acurácia por saída, em pp", 0.0, custody["acc"], 0.06, "preds/*_test.npz")
    summary = {"maior_diferenca_logit": custody["logit"], "maior_diferenca_acc_pp": custody["acc"],
               "predicoes_diferentes": custody["flips"], "predicoes_total": custody["total"]}
    pd.DataFrame([summary]).to_csv(os.path.join(OUT_DIR, "custodia_logits.csv"), index=False)

    base = pd.read_csv(os.path.join(RESULTS_DIR, "replicas_baseline.csv"))
    for label, arch, csv_label in (("b0", "", "b0"), ("b0 do zero", "scratch-", "b0 sem pré-treino")):
        accs, correct = [], []
        for s in SEEDS:
            model, ck = load_model(os.path.join(SAVE_DIR, f"{tag(arch, s, 0, 'equal')}.pth"), device)
            ok = forward(model, data.x_test, ck, device)[:, -1].argmax(1) == data.y_test
            correct.append(ok)
            accs.append(100 * ok.mean())
            z = base[(base.config == csv_label) & (base.selecao == "last") & (base.semente == s)]
            check("Checkpoints e logits", f"{label}, treino {s}, acurácia", float(z.acc.iloc[0]), accs[-1], 0.06, "replicas_baseline.csv")
        z = base[(base.config == csv_label) & (base.selecao == "last")].sort_values("semente")
        baseline[label] = {"acc": z.acc.values, "forward": np.array(accs), "correct": np.array(correct)}
    for sel in ("acc", "loss"):
        accs = []
        for s in SEEDS:
            model, ck = load_model(os.path.join(SAVE_DIR, f"{tag('', s, 0, 'equal', sel)}.pth"), device)
            accs.append(100 * (forward(model, data.x_test, ck, device)[:, -1].argmax(1) == data.y_test).mean())
            z = base[(base.config == "b0") & (base.selecao == sel) & (base.semente == s)]
            check("Checkpoints e logits", f"b0 por {sel}, treino {s}, acurácia", float(z.acc.iloc[0]), accs[-1], 0.06, "replicas_baseline.csv")
            check("Checkpoints e logits", f"b0 por {sel}, treino {s}, época", int(z.epoca.iloc[0]), int(ck["epoch"]), 0, "replicas_baseline.csv")
    return calib, baseline, pd.DataFrame(gaps)


def numeric_noise(data, device):
    if device.type != "cuda":
        return
    t = tag("", 1, 3, "linspace")
    model, ck = load_model(os.path.join(SAVE_DIR, f"{t}.pth"), device)
    images = data.x_test
    previous = torch.backends.cudnn.allow_tf32
    rows = []
    for allow in (True, False):
        torch.backends.cudnn.allow_tf32 = allow
        a = forward(model, images, ck, device, batch=128)
        b = forward(model, images, ck, device, batch=500)
        rows.append({"tf32": allow, "maior_diferenca_logit_128_500": float(np.abs(a - b).max()),
                     "predicoes_diferentes": int((a.argmax(2) != b.argmax(2)).sum()),
                     "acc_final_128": 100 * (a[:, -1].argmax(1) == data.y_test).mean(),
                     "acc_final_500": 100 * (b[:, -1].argmax(1) == data.y_test).mean()})
    torch.backends.cudnn.allow_tf32 = previous
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "ruido_numerico.csv"), index=False)


class Tables:
    def __init__(self):
        self.ops, self.curves, self.exit_acc = {}, {}, {}
        self.temps, self.ece = {}, {}
        for label, arch, n, w in CONFIGS:
            self.exit_acc[label] = {sel: np.array([self._exit_accs(tag(arch, s, n, w, sel)) for s in SEEDS]) for sel in SELECTIONS}
            per_mode = {m: [] for m in MODES}
            curve = {m: [] for m in MODES}
            ece_mode = {m: [] for m in MODES}
            tb, to = [], []
            for s in SEEDS:
                t = tag(arch, s, n, w)
                dt, dv = load_preds(t, "test"), load_preds(t, "val")
                tb.append(dt["T_branches"])
                to.append(dt["T_overall"])
                for mode in MODES:
                    T = mode_temperature(dt, mode)
                    pt, pv = softmax(dt["logits"], T), softmax(dv["logits"], T)
                    p_tar = choose_threshold(pv, dv["labels"], dv["macs"])
                    r = run_cascade(pt, dt["labels"], p_tar, dt["macs"])
                    r["p_tar"] = p_tar
                    r["val_acc"] = 100 * run_cascade(pv, dv["labels"], p_tar, dv["macs"])["correct"].mean()
                    r["val_final"] = 100 * (pv[:, -1].argmax(1) == dv["labels"]).mean()
                    r["fractions"] = [100 * np.mean(r["exit"] == i) for i in range(n + 1)]
                    r["labels"] = dt["labels"]
                    per_mode[mode].append(r)
                    pts = []
                    for p in P_TARS:
                        c = run_cascade(pt, dt["labels"], p, dt["macs"])
                        v = run_cascade(pv, dv["labels"], p, dv["macs"])
                        pts.append({"p_tar": p, "acc": c["acc"], "macs": c["macs"], "frac_edge": c["frac_edge"],
                                    "acc_edge": c["acc_edge"], "acc_cloud": c["acc_cloud"],
                                    "val_acc": 100 * v["correct"].mean(), "val_macs": v["macs"],
                                    "fractions": [100 * np.mean(c["exit"] == i) for i in range(n + 1)]})
                    curve[mode].append(pts)
                    ece_mode[mode].append([ece(pt[:, e].max(1), pt[:, e].argmax(1) == dt["labels"]) for e in range(n + 1)])
            self.ops[label] = per_mode
            self.curves[label] = curve
            self.ece[label] = {m: np.array(v) for m, v in ece_mode.items()}
            self.temps[label] = (np.array(tb), np.array(to))
        self.macs = {label: load_preds(tag(arch, 1, n, w), "test")["macs"] / 1e6 for label, arch, n, w in CONFIGS}

    @staticmethod
    def _exit_accs(t):
        z = np.load(os.path.join(PREDS_DIR, f"{t}_test.npz"))
        return 100 * (z["logits"].argmax(2) == z["labels"][:, None]).mean(0)

    def op(self, label, metric, mode="overall"):
        return np.array([r[metric] for r in self.ops[label][mode]])

    def curve_mean(self, label, metric, p, mode="overall"):
        i = P_TARS.index(p)
        return np.array([c[i][metric] for c in self.curves[label][mode]])

    def budget(self, label, b, mode="overall", on_validation=False):
        vals = []
        for pts in self.curves[label][mode]:
            if on_validation:
                ok = [q for q in pts if q["val_macs"] <= b]
                vals.append(max(ok, key=lambda q: (q["val_acc"], -q["p_tar"]))["acc"] if ok else np.nan)
            else:
                ok = [q["acc"] for q in pts if q["macs"] <= b]
                vals.append(max(ok) if ok else np.nan)
        return np.array(vals)


def compare_csv(name, rows, keys, cols, tol):
    csv_df = pd.read_csv(os.path.join(RESULTS_DIR, name))
    for k in keys:
        csv_df[k] = csv_df[k].astype(str)
    indexed = csv_df.set_index(keys)
    n, bad, worst = 0, 0, 0.0
    for row in rows:
        key = tuple(str(row[k]) for k in keys)
        key = key[0] if len(key) == 1 else key
        if key not in indexed.index:
            continue
        rec = indexed.loc[key]
        for c in cols:
            if c not in row or c not in rec or pd.isna(rec[c]) or pd.isna(row[c]):
                continue
            n += 1
            d = abs(float(rec[c]) - float(row[c]))
            worst = max(worst, d)
            bad += int(d > tol)
    report.append({"bloco": "Recálculo dos CSVs", "item": name, "esperado": n, "obtido": n - bad,
                   "tolerancia": tol, "status": "OK" if bad == 0 and n > 0 else "DIVERGE",
                   "fonte": f"{n} células, maior diferença {worst:.4f}"})


def recompute_csvs(tb, baseline):
    rows = []
    for label, arch, n, w in CONFIGS:
        for sel in SELECTIONS:
            arr = tb.exit_acc[label][sel]
            row = {"config": label, "selecao": sel, "media_saidas_mean": arr.mean(1).mean()}
            for e in range(arr.shape[1]):
                name = "final" if e == arr.shape[1] - 1 else f"saida{e + 1}"
                row[f"{name}_mean"], row[f"{name}_std"] = arr[:, e].mean(), arr[:, e].std(ddof=1)
            rows.append(row)
    cols = [f"saida{i}_{x}" for i in range(1, 6) for x in ("mean", "std")] + ["final_mean", "final_std", "media_saidas_mean"]
    compare_csv("replicas_exits.csv", rows, ["config", "selecao"], cols, 0.0011)

    rows = []
    for label, arch, n, w in CONFIGS:
        for mode in MODES:
            row = {"config": label, "mode": mode}
            for m in ("acc", "macs", "frac_edge", "acc_edge", "acc_cloud"):
                v = tb.op(label, m, mode)
                row[f"{m}_mean"], row[f"{m}_std"] = v.mean(), v.std(ddof=1)
            rows.append(row)
    cols = [f"{m}_{x}" for m in ("acc", "macs", "frac_edge", "acc_edge", "acc_cloud") for x in ("mean", "std")]
    compare_csv("replicas_operating_points.csv", rows, ["config", "mode"], cols, 0.02)

    rows = []
    for label, arch, n, w in CONFIGS:
        for mode in MODES:
            for p in P_TARS:
                row = {"config": label, "mode": mode, "p_tar": p}
                for m in ("acc", "macs", "frac_edge", "acc_edge"):
                    v = tb.curve_mean(label, m, p, mode)
                    row[f"{m}_mean"] = np.nanmean(v) if np.isfinite(v).any() else np.nan
                rows.append(row)
    compare_csv("replicas_curves.csv", rows, ["config", "mode", "p_tar"], [f"{m}_mean" for m in ("acc", "macs", "frac_edge", "acc_edge")], 0.02)

    rows = []
    for label, arch, n, w in CONFIGS:
        for mode in MODES:
            for b in BUDGETS:
                v = tb.budget(label, b, mode)
                ok = v[np.isfinite(v)]
                rows.append({"config": label, "mode": mode, "orcamento_M": b,
                             "acc_mean": ok.mean() if len(ok) else np.nan, "sementes_que_alcancam": len(ok)})
    compare_csv("replicas_budget.csv", rows, ["config", "mode", "orcamento_M"], ["acc_mean", "sementes_que_alcancam"], 0.02)

    rows = []
    for label, arch, n, w in CONFIGS:
        for mode in MODES:
            arr = tb.ece[label][mode]
            row = {"config": label, "mode": mode}
            for e in range(arr.shape[1]):
                name = "final" if e == arr.shape[1] - 1 else f"saida{e + 1}"
                row[f"{name}_mean"], row[f"{name}_std"] = arr[:, e].mean(), arr[:, e].std(ddof=1)
            rows.append(row)
    cols = [f"saida{i}_{x}" for i in range(1, 6) for x in ("mean", "std")] + ["final_mean", "final_std"]
    compare_csv("replicas_ece.csv", rows, ["config", "mode"], cols, 0.02)

    rows = [{"config": label, "T_overall_mean": tb.temps[label][1].mean(), "T_overall_std": tb.temps[label][1].std(ddof=1)}
            for label, *_ in CONFIGS]
    compare_csv("replicas_temperatures.csv", rows, ["config"], ["T_overall_mean", "T_overall_std"], 0.0011)

    rows = []
    for label, arch, n, w in CONFIGS:
        fixed, cost = [], []
        for i, s in enumerate(SEEDS):
            cum = tb.macs[label]
            k = int(np.argmax(cum >= tb.op(label, "macs")[i] - 1e-9))
            fixed.append(tb.exit_acc[label]["last"][i, k])
            cost.append(cum[k])
        d = paired(tb.op(label, "acc"), fixed)
        rows.append({"comparacao": f"{label}: cascata − saída fixa", "delta_mean": d["mean"], "delta_std": d["sd"],
                     "ic95_inf": d["lo"], "ic95_sup": d["hi"], "fixa_acc_mean": np.mean(fixed), "fixa_macs_mean": np.mean(cost),
                     "cascata_acc_mean": tb.op(label, "acc").mean(), "cascata_macs_mean": tb.op(label, "macs").mean()})
    tb.fixed_rows = rows
    compare_csv("replicas_fixed_exit.csv", rows, ["comparacao"], ["delta_mean", "delta_std", "ic95_inf", "ic95_sup", "fixa_acc_mean", "fixa_macs_mean", "cascata_acc_mean", "cascata_macs_mean"], 0.02)

    all_mcnemar = []
    for label, arch, n, w in CONFIGS:
        for i, s in enumerate(SEEDS):
            a = tb.ops[label]["overall"][i]["correct"]
            for other in ("none", "branches"):
                b = tb.ops[label][other][i]["correct"]
                na, nb, p = mcnemar_exact(a, b)
                all_mcnemar.append({"tag": tag(arch, s, n, w), "comparacao": f"overall vs {other}",
                                    "delta": 100 * (a.mean() - b.mean()), "n_a": na, "n_b": nb, "p_value": p})
    adj = holm([r["p_value"] for r in all_mcnemar])
    for r, h in zip(all_mcnemar, adj):
        r["p_holm"] = h
        r["significant"] = int(h < 0.05)
    tb.mcnemar = all_mcnemar
    compare_csv("stats_comparisons.csv", all_mcnemar, ["tag", "comparacao"], ["delta", "n_a", "n_b", "p_holm", "significant"], 0.021)

    pairs = []

    def add(name, a, b=None):
        d = paired(a, b)
        pairs.append({"comparacao": name, "metrica": "acc", "delta_mean": d["mean"], "delta_std": d["sd"], "ic95_inf": d["lo"],
                      "ic95_sup": d["hi"], "positivos": d["pos"]})

    for n in (2, 3, 4, 5):
        add(f"b{n}: linspace − equal", tb.op(f"b{n} linspace", "acc"), tb.op(f"b{n} equal", "acc"))
    for w in ("equal", "linspace"):
        for n in (3, 4, 5):
            add(f"b{n} − b2 ({w})", tb.op(f"b{n} {w}", "acc"), tb.op(f"b2 {w}", "acc"))
    add("b3: inv_linspace − equal", tb.op("b3 inv_linspace", "acc"), tb.op("b3 equal", "acc"))
    add("b3: inv_linspace − linspace", tb.op("b3 inv_linspace", "acc"), tb.op("b3 linspace", "acc"))
    add("v3b − b3 equal", tb.op("v3b", "acc"), tb.op("b3 equal", "acc"))
    for label, *_ in CONFIGS:
        add(f"{label}: cascata − b0", tb.op(label, "acc"), baseline["b0"]["acc"])
        add(f"{label}: saída final − b0", tb.exit_acc[label]["last"][:, -1], baseline["b0"]["acc"])
        add(f"{label}: overall − none", tb.op(label, "acc"), tb.op(label, "acc", "none"))
        add(f"{label}: overall − branches", tb.op(label, "acc"), tb.op(label, "acc", "branches"))
    add("b0 − b0 sem pré-treino", baseline["b0"]["acc"], baseline["b0 do zero"]["acc"])
    for n in (2, 3, 4, 5):
        for b in BUDGETS:
            x, y = tb.budget(f"b{n} linspace", b), tb.budget(f"b{n} equal", b)
            if np.isfinite(x).all() and np.isfinite(y).all():
                add(f"b{n}: linspace − equal até {b} M MACs", x, y)
    csv_df = pd.read_csv(os.path.join(RESULTS_DIR, "replicas_comparisons.csv"))
    csv_df = csv_df[csv_df.metrica == "acc"]
    names = set(csv_df.comparacao)
    used = [r for r in pairs if r["comparacao"] in names]
    compare_csv("replicas_comparisons.csv", used, ["comparacao", "metrica"],
                ["delta_mean", "delta_std", "ic95_inf", "ic95_sup", "positivos"], 0.002)

    rows = []
    for label, arch, n, w in CONFIGS:
        for s in SEEDS:
            for sel in SELECTIONS:
                t = tag(arch, s, n, w, sel)
                dt, dv = load_preds(t, "test"), load_preds(t, "val")
                for mode in MODES:
                    T = mode_temperature(dt, mode)
                    p_tar = choose_threshold(softmax(dv["logits"], T), dv["labels"], dv["macs"])
                    r = run_cascade(softmax(dt["logits"], T), dt["labels"], p_tar, dt["macs"])
                    rows.append({"tag": t, "mode": mode, "p_tar": p_tar, "acc": r["acc"], "macs": r["macs"], "frac_edge": r["frac_edge"],
                                 "acc_edge": r["acc_edge"], "acc_cloud": r["acc_cloud"]})
    compare_csv("stats_operating_points.csv", rows, ["tag", "mode"], ["p_tar", "acc", "macs", "frac_edge", "acc_edge", "acc_cloud"], 0.0006)

    n_cells, bad, worst = 0, 0, 0.0
    for label, arch, n, w in CONFIGS:
        for i, s in enumerate(SEEDS):
            t = tag(arch, s, n, w)
            for mode in MODES:
                found = [f for f in glob.glob(os.path.join(RESULTS_DIR, f"cascade_{t}_{mode}_2*.csv"))]
                if not found:
                    continue
                c = pd.read_csv(max(found))
                for j, q in enumerate(tb.curves[label][mode][i]):
                    for col, key in (("acc_global_%", "acc"), ("macs_mean_M", "macs"), ("frac_edge_%", "frac_edge")):
                        n_cells += 1
                        d = abs(float(c[col].iloc[j]) - q[key])
                        worst = max(worst, d)
                        bad += int(d > 0.06)
    report.append({"bloco": "Recálculo dos CSVs", "item": "cascade_*.csv da inferência original (float32)", "esperado": n_cells,
                   "obtido": n_cells - bad, "tolerancia": 0.06, "status": "OK" if bad == 0 and n_cells else "DIVERGE",
                   "fonte": f"{n_cells} células, maior diferença {worst:.4f}"})


def readme_table(lines, start):
    rows = []
    for i, line in enumerate(lines):
        if line.replace("`", "").startswith(start):
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip().replace("`", "") for c in lines[j].strip().strip("|").split("|")])
                j += 1
            return rows
    raise KeyError(start)


def numbers(text):
    return re.findall(r"[−+-]?\d+(?:\.\d+)?", text.replace("¹", ""))


def check_readme_tables(tb, baseline):
    lines = open("README.md", encoding="utf-8").read().split("\n")

    profile = pd.read_csv(os.path.join(RESULTS_DIR, "model_profile.csv")).set_index("arquitetura")
    for r in readme_table(lines, "| Modelo | Posições das saídas"):
        label = f"{r[0]} equal"
        for e, v in enumerate(numbers(r[2])):
            claim("1", f"{r[0]}, MACs acumulados na saída {e + 1}", v, tb.macs[label][e])
        for e, v in enumerate(numbers(r[3])):
            acc = [float(x) for x in numbers(str(profile.loc[r[0], "params_acum_M"]))]
            claim("1", f"{r[0]}, parâmetros acumulados na saída {e + 1}", v, acc[e])

    for r in readme_table(lines, "| Modelo | Pesos | Saída 1 "):
        label = "b0" if r[0] == "b0" else f"{r[0]} {r[1]}"
        cells = r[2:]
        for e, cell in enumerate(cells):
            if not cell:
                continue
            m, s = numbers(cell)[:2]
            if label == "b0":
                obs = baseline["b0"]["acc"]
                claim("2", "b0, média", m, obs.mean())
                claim("2", "b0, desvio", s, obs.std(ddof=1))
                continue
            arr = tb.exit_acc[label]["last"]
            idx = arr.shape[1] - 1 if e == 5 else e
            claim("2", f"{label}, saída {e + 1 if e < 5 else 'final'}, média", m, arr[:, idx].mean())
            claim("2", f"{label}, saída {e + 1 if e < 5 else 'final'}, desvio", s, arr[:, idx].std(ddof=1))

    for r in readme_table(lines, "| Modelo | Pesos | T por saída"):
        label = f"{r[0]} {r[1]}"
        tb_arr, to = tb.temps[label]
        for e, v in enumerate(numbers(r[2])):
            claim("3", f"{label}, T da saída {e + 1}", v, tb_arr[:, e].mean())
        claim("3", f"{label}, T overall", r[3], to.mean())

    guarantee = readme_table(lines, "| p_tar | Sem calibração ")
    key = {1: "none", 2: "overall", 3: "branches"}
    for r in guarantee:
        p = float(r[0])
        for c, mode in key.items():
            mean, worst = numbers(r[c])[:2]
            vals = np.concatenate([tb.curve_mean(lb, "acc_edge", p, mode) for lb in GRID])
            claim("3", f"acerto na borda, p_tar {p}, {mode}, média", mean, np.nanmean(vals))
            claim("3", f"acerto na borda, p_tar {p}, {mode}, pior", worst, np.nanmin(vals))

    start = None
    for i, line in enumerate(lines):
        if line.replace("`", "").startswith("| p_tar | Sem calibração ") and "/" in lines[i + 2]:
            start = i
    j = start + 2
    while lines[j].startswith("|"):
        r = [c.strip().replace("`", "") for c in lines[j].strip().strip("|").split("|")]
        p = float(r[0])
        for c, mode in key.items():
            frac, acc = numbers(r[c])[:2]
            fr = np.concatenate([100 - tb.curve_mean(lb, "frac_edge", p, mode) for lb in GRID])
            ac = np.concatenate([tb.curve_mean(lb, "acc_cloud", p, mode) for lb in GRID])
            claim("3", f"fração na nuvem, p_tar {p}, {mode}", frac, fr.mean())
            claim("3", f"acerto na nuvem, p_tar {p}, {mode}", acc, np.nanmean(ac))
        j += 1

    for r in readme_table(lines, "| Modelo | Calibração | Saída 1 "):
        label = f"{r[0]} linspace"
        arr = tb.ece[label][r[1]].mean(0)
        for e, cell in enumerate(r[2:]):
            if cell:
                idx = len(arr) - 1 if e == 5 else e
                claim("3", f"ECE {label}, {r[1]}, saída {e + 1 if e < 5 else 'final'}", cell, arr[idx])

    for r in readme_table(lines, "| Modelo | Limiar | Acurácia "):
        if r[0] == "b0":
            continue
        label = r[0]
        for s, v in zip(numbers(r[1])[:5], tb.op(label, "p_tar")):
            check("README 5", f"{label}, limiar por treino", float(s), v, 1e-6, "README.md")
        m, sd = numbers(r[2])[:2]
        claim("5", f"{label}, acurácia, média", m, tb.op(label, "acc").mean())
        claim("5", f"{label}, acurácia, desvio", sd, tb.op(label, "acc").std(ddof=1))
        m, sd = numbers(r[3])[:2]
        claim("5", f"{label}, MACs, média", m, tb.op(label, "macs").mean())
        claim("5", f"{label}, MACs, desvio", sd, tb.op(label, "macs").std(ddof=1))
        claim("5", f"{label}, % do b0", numbers(r[4])[0], 100 * tb.op(label, "macs").mean() / tb.macs["b2 equal"][-1])
        m, sd = numbers(r[5])[:2]
        claim("5", f"{label}, na borda, média", m, tb.op(label, "frac_edge").mean())
        claim("5", f"{label}, na borda, desvio", sd, tb.op(label, "frac_edge").std(ddof=1))
        claim("5", f"{label}, acerto na borda", numbers(r[6])[0], tb.op(label, "acc_edge").mean())
        claim("5", f"{label}, acerto na nuvem", numbers(r[7])[0], tb.op(label, "acc_cloud").mean())

    for r in readme_table(lines, "| Modelo | Pesos | até 12 M "):
        label = f"{r[0]} {r[1]}"
        for b, cell in zip((12, 14, 16, 18), r[2:]):
            v = tb.budget(label, b)
            ok = v[np.isfinite(v)]
            if not cell:
                check("README 5", f"{label}, até {b} M, sem operação", 0, len(ok), 0, "README.md")
            else:
                claim("5", f"{label}, até {b} M", numbers(cell)[0], ok.mean())

    fixed = {r["comparacao"].split(":")[0]: r for r in tb.fixed_rows}
    for r in readme_table(lines, "| Modelo | Saída fixa | Acurácia"):
        f = fixed[r[0]]
        claim("5", f"{r[0]}, acurácia da saída fixa", r[2], f["fixa_acc_mean"])
        claim("5", f"{r[0]}, MACs da saída fixa", numbers(r[3])[0], f["fixa_macs_mean"])
        claim("5", f"{r[0]}, acurácia da cascata", r[4], f["cascata_acc_mean"])
        claim("5", f"{r[0]}, MACs da cascata", numbers(r[5])[0], f["cascata_macs_mean"])
        d, lo, hi = numbers(r[6])[:3]
        claim("5", f"{r[0]}, cascata − saída fixa", d, f["delta_mean"])
        claim("5", f"{r[0]}, IC inferior", lo, f["ic95_inf"])
        claim("5", f"{r[0]}, IC superior", hi, f["ic95_sup"])


def selection_rows(tb):
    rows = []
    for label, arch, n, w in CONFIGS:
        for i, s in enumerate(SEEDS):
            rec = {"config": label, "semente": s}
            for sel in SELECTIONS:
                ck = torch.load(os.path.join(SAVE_DIR, f"{tag(arch, s, n, w, sel)}.pth"), map_location="cpu", weights_only=False)
                rec[f"epoca_{sel}"] = ck["epoch"]
                rec[f"final_{sel}"] = tb.exit_acc[label][sel][i, -1]
            h = pd.read_csv(os.path.join(SAVE_DIR, "history", f"mobilenet_{arch}r{s}_b{n}_{w}.csv"))
            rec["min_final"] = int(h.loc[h["val_loss_Final"].idxmin(), "epoch"])
            rows.append(rec)
    return pd.DataFrame(rows)


def check_selection(tb, baseline, device, data):
    sel = selection_rows(tb)
    tb.selection = sel
    lines = open("README.md", encoding="utf-8").read().split("\n")
    sel["acc_loss"] = sel.final_acc - sel.final_loss
    sel["last_acc"] = sel.final_last - sel.final_acc
    stored = pd.read_csv(os.path.join(RESULTS_DIR, "replicas_selection.csv"))
    base = pd.read_csv(os.path.join(RESULTS_DIR, "replicas_baseline.csv"))
    b0 = base[base.config == "b0"].pivot(index="semente", columns="selecao", values="acc")
    b0_epochs = base[base.config == "b0"].pivot(index="semente", columns="selecao", values="epoca")
    for r in readme_table(lines, "| Configuração | Época, por loss"):
        label = r[0]
        if label == "b0":
            lo, hi = numbers(r[1])[:2]
            check("README 6", "b0, menor época por loss", float(lo), b0_epochs["loss"].min(), 0, "README.md")
            check("README 6", "b0, maior época por loss", float(hi), b0_epochs["loss"].max(), 0, "README.md")
            lo, hi = numbers(r[2])[:2]
            check("README 6", "b0, menor época por acurácia", float(lo), b0_epochs["acc"].min(), 0, "README.md")
            check("README 6", "b0, maior época por acurácia", float(hi), b0_epochs["acc"].max(), 0, "README.md")
            claim("6", "b0, por acurácia − por loss", numbers(r[3])[0], (b0["acc"] - b0["loss"]).mean())
            claim("6", "b0, última − por acurácia", numbers(r[4])[0], (b0["last"] - b0["acc"]).mean())
            continue
        g = sel[sel.config == label]
        check("Recálculo dos CSVs", f"replicas_selection.csv, {label}, épocas e acurácias", 0.0,
              float(np.abs(g[["epoca_loss", "epoca_acc", "final_last", "final_acc", "final_loss"]].values
                           - stored[stored.config == label][["epoca_loss", "epoca_acc", "final_last", "final_acc", "final_loss"]].values).max()),
              0.0011, "replicas_selection.csv")
        lo, hi = numbers(r[1])[:2]
        check("README 6", f"{label}, menor época por loss", float(lo), g.epoca_loss.min(), 0, "README.md")
        check("README 6", f"{label}, maior época por loss", float(hi), g.epoca_loss.max(), 0, "README.md")
        lo, hi = numbers(r[2])[:2]
        check("README 6", f"{label}, menor época por acurácia", float(lo), g.epoca_acc.min(), 0, "README.md")
        check("README 6", f"{label}, maior época por acurácia", float(hi), g.epoca_acc.max(), 0, "README.md")
        m, sd = numbers(r[3])[:2]
        claim("6", f"{label}, por acurácia − por loss, média", m, g.acc_loss.mean())
        claim("6", f"{label}, por acurácia − por loss, desvio", sd, g.acc_loss.std(ddof=1))
        m, sd = numbers(r[4])[:2]
        claim("6", f"{label}, última − por acurácia, média", m, g.last_acc.mean())
        claim("6", f"{label}, última − por acurácia, desvio", sd, g.last_acc.std(ddof=1))
    means = sel.groupby("config").last_acc.mean()
    claim("6", "última − por acurácia, menor", "−0.04", means.min())
    claim("6", "última − por acurácia, maior", "+0.07", means.max())
    means = sel.groupby("config").acc_loss.mean()
    claim("6", "por acurácia − por loss, menor", "0.14", means.min())
    claim("6", "por acurácia − por loss, maior (b0)", "2.60", (b0["acc"] - b0["loss"]).mean())
    claim("6", "correlação época da loss × ganho", "−0.84", np.corrcoef(sel.epoca_loss, sel.acc_loss)[0, 1])
    claim("6", "mínimo da loss final, treinos em 12 a 27", "47", int(sel.min_final.between(12, 27).sum()))
    claim("6", "mínimo da loss final, época mais tardia", "49", int(sel.min_final.max()))
    h = pd.read_csv(os.path.join(SAVE_DIR, "history", "mobilenet_r1_b3_linspace.csv"))
    k = h["val_loss_Final"].idxmin()
    claim("6", "figura, época do mínimo", "20", int(h.loc[k, "epoch"]))
    claim("6", "figura, acurácia no mínimo", "91.1", float(h.loc[k, "val_acc_Final"]))
    claim("6", "figura, acurácia na época 200", "93.4", float(h["val_acc_Final"].iloc[-1]))
    claim("6", "figura, aumento da loss em %", "31", 100 * (h["val_loss_Final"].iloc[-1] / h.loc[k, "val_loss_Final"] - 1))


def check_prose(tb, baseline, data):
    op, ex = tb.op, tb.exit_acc
    b0 = baseline["b0"]["acc"]
    b0c = baseline["b0 do zero"]["acc"]
    full = tb.macs["b2 equal"][-1]

    def fixed_090(metric, label=CHOSEN):
        return tb.curve_mean(label, metric, 0.90)

    claim("intro", "configuração escolhida, acurácia", "91.48", fixed_090("acc").mean())
    claim("intro", "b0, acurácia", "90.90", b0.mean(), 0.01)
    claim("intro", "configuração escolhida, % dos MACs", "62", 100 * fixed_090("macs").mean() / full)
    claim("intro", "configuração escolhida, na borda", "87.9", fixed_090("frac_edge").mean())

    d = np.array([ex[f"b{n} equal"]["last"][:, 0].mean() - ex[f"b{n} linspace"]["last"][:, 0].mean() for n in (2, 3, 4, 5)])
    claim("2", "primeira saída, equal − linspace, menor", "7.2", d.min())
    claim("2", "primeira saída, equal − linspace, maior", "8.7", d.max())
    d = np.array([ex[f"b{n} linspace"]["last"][:, -1].mean() - ex[f"b{n} equal"]["last"][:, -1].mean() for n in (2, 3, 4, 5)])
    claim("2", "saída final, linspace − equal, menor", "0.33", d.min())
    claim("2", "saída final, linspace − equal, maior", "0.78", d.max())
    p = paired(ex["b3 linspace"]["last"][:, -1], b0)
    claim("2", "saída final b3 linspace − b0", "+0.71", p["mean"], 0.02)
    claim("2", "IC inferior", "+0.16", p["lo"], 0.02)
    claim("2", "IC superior", "+1.27", p["hi"], 0.02)
    p = paired(ex["b4 equal"]["last"][:, -1], b0)
    claim("2", "saída final b4 equal − b0", "−0.42", p["mean"], 0.02)
    claim("2", "IC inferior", "−0.80", p["lo"], 0.02)
    claim("2", "IC superior", "−0.04", p["hi"], 0.02)
    claim("2", "saída final inv_linspace − b0", "−1.07", paired(ex["b3 inv_linspace"]["last"][:, -1], b0)["mean"], 0.02)
    claim("2", "b0 do zero, média", "74.32", b0c.mean(), 0.02)
    claim("2", "b0 do zero, desvio", "0.68", b0c.std(ddof=1), 0.02)
    claim("2", "b0 − b0 do zero", "16.6", (b0 - b0c).mean(), 0.02)

    to = np.array([tb.temps[lb][1].std(ddof=1) for lb, *_ in CONFIGS if lb in GRID])
    claim("3", "desvio de T overall, menor", "0.02", to.min())
    claim("3", "desvio de T overall, maior", "0.05", to.max())
    t_exits = [tb.temps[lb][0].mean(0) for lb in GRID]
    t_overall = [tb.temps[lb][1].mean() for lb in GRID]
    claim("3", "T da primeira saída, menor", "1.04", min(t[0] for t in t_exits))
    claim("3", "T da primeira saída, maior", "1.18", max(t[0] for t in t_exits))
    claim("3", "T da última saída antecipada, menor", "2.31", min(t[-2] for t in t_exits))
    claim("3", "T da última saída antecipada, maior", "2.68", max(t[-2] for t in t_exits))
    claim("3", "T da saída final, menor", "2.36", min(t[-1] for t in t_exits))
    claim("3", "T da saída final, maior", "2.49", max(t[-1] for t in t_exits))
    claim("3", "T overall, menor", "1.55", min(t_overall))
    claim("3", "T overall, maior", "1.79", max(t_overall))
    claim("3", "b5 equal em 0.50, sem calibração", "72.6", tb.curve_mean("b5 equal", "acc", 0.5, "none").mean())
    claim("3", "b5 equal em 0.50, overall", "83.7", tb.curve_mean("b5 equal", "acc", 0.5).mean())
    claim("3", "b5 equal em 0.50, MACs sem calibração", "7.6", tb.curve_mean("b5 equal", "macs", 0.5, "none").mean())
    claim("3", "b5 equal em 0.50, MACs overall", "9.9", tb.curve_mean("b5 equal", "macs", 0.5).mean())
    claim("3", "b2 equal em 0.50, sem calibração", "84.2", tb.curve_mean("b2 equal", "acc", 0.5, "none").mean())
    claim("3", "b2 equal em 0.50, overall", "87.4", tb.curve_mean("b2 equal", "acc", 0.5).mean())
    claim("3", "b2 equal em 0.50, MACs sem calibração", "10.6", tb.curve_mean("b2 equal", "macs", 0.5, "none").mean())
    claim("3", "b2 equal em 0.50, MACs overall", "12.0", tb.curve_mean("b2 equal", "macs", 0.5).mean())

    def mode_gap(a, b, budgets):
        diffs = [(tb.budget(lb, q, a) - tb.budget(lb, q, b)).mean() for lb, *_ in CONFIGS if lb != "v3b" for q in budgets]
        return np.nanmin(diffs), np.nanmax(diffs)

    lo, hi = mode_gap("overall", "none", (16, 18, 20))
    claim("3", "overall − none, até 16, 18 ou 20 M, menor", "−0.12", lo)
    claim("3", "overall − none, até 16, 18 ou 20 M, maior", "+0.06", hi)
    lo, hi = mode_gap("overall", "none", (12, 14))
    claim("3", "overall − none, até 12 ou 14 M, menor", "−0.35", lo)
    claim("3", "overall − none, até 12 ou 14 M, maior", "+0.39", hi)
    lo, hi = mode_gap("branches", "none", (12, 14, 16, 18, 20))
    claim("3", "branches − none, até 12 a 20 M, menor", "−1.71", lo)
    claim("3", "branches − none, até 12 a 20 M, maior", "−0.19", hi)
    labels = [c[0] for c in CONFIGS]
    d = [paired(op(lb, "acc"), op(lb, "acc", "none")) for lb in labels]
    claim("3", "overall − none, menor", "−0.04", min(x["mean"] for x in d))
    claim("3", "overall − none, maior", "+0.06", max(x["mean"] for x in d))
    check("README 3", "overall − none, IC que exclui zero", 0, sum(x["lo"] > 0 or x["hi"] < 0 for x in d), 0, "README.md")
    d = [paired(op(lb, "acc"), op(lb, "acc", "branches")) for lb in labels]
    claim("8", "overall − branches, menor", "0.00", min(x["mean"] for x in d))
    claim("8", "overall − branches, maior", "+0.47", max(x["mean"] for x in d))
    check("README 8", "overall − branches, IC acima de zero", 7, sum(x["lo"] > 0 for x in d), 0, "README.md")
    check("README 8", "overall − branches, IC abaixo de zero", 0, sum(x["hi"] < 0 for x in d), 0, "README.md")

    def grid_op(metric, mode):
        return np.mean([op(lb, metric, mode).mean() for lb in GRID])

    claim("3", "branches, MACs médios da grade", "19.4", grid_op("macs", "branches"))
    claim("3", "branches, fração na borda da grade", "61.8", grid_op("frac_edge", "branches"))
    claim("3", "overall, MACs médios da grade", "16.6", grid_op("macs", "overall"))
    claim("3", "overall, fração na borda da grade", "88.2", grid_op("frac_edge", "overall"))

    def worst_model(p, mode):
        return min(np.nanmin(tb.curve_mean(lb, "acc_edge", p, mode)) for lb in GRID)

    def limit(mode):
        good = 0.0
        for p in P_TARS:
            if worst_model(p, mode) < 100 * p:
                break
            good = p
        return good

    claim("3", "garantia sem calibração até", "0.90", limit("none"))
    claim("3", "garantia overall até", "0.96", limit("overall"))
    claim("3", "garantia branches até", "0.99", limit("branches"))
    below = sum(int((tb.curve_mean(lb, "acc_edge", 0.97) < 97).sum()) for lb in GRID)
    claim("3", "overall em 0.97, modelos abaixo", "3", below)
    nocloud50 = sum(int(np.isnan(tb.curve_mean(lb, "acc_cloud", 0.5, "none")).sum()) for lb in GRID)
    nocloud55 = sum(int(np.isnan(tb.curve_mean(lb, "acc_cloud", 0.55, "none")).sum()) for lb in GRID)
    claim("3", "sem nuvem em 0.50", "5", nocloud50)
    claim("3", "sem nuvem em 0.55", "1", nocloud55)
    ratios = []
    for p in P_TARS:
        base = np.mean([100 - tb.curve_mean(lb, "frac_edge", p, "none").mean() for lb in GRID])
        for mode in ("overall", "branches"):
            ratios.append(np.mean([100 - tb.curve_mean(lb, "frac_edge", p, mode).mean() for lb in GRID]) / base)
    claim("3", "razão de envio à nuvem, menor", "1.9", min(ratios))
    claim("3", "razão de envio à nuvem, maior", "9.4", max(ratios))
    clouds = [np.nanmean(np.concatenate([tb.curve_mean(lb, "acc_cloud", p, mode) for lb in GRID])) for p in P_TARS for mode in MODES]
    claim("3", "acerto na nuvem, menor", "37", min(clouds))
    claim("3", "acerto na nuvem, maior", "80", max(clouds))
    shallow = [tb.ece[f"b{n} linspace"]["none"][:, 0].mean() for n in (3, 5)]
    claim("3", "ECE saída rasa sem calibração, menor", "1.2", min(shallow))
    claim("3", "ECE saída rasa sem calibração, maior", "3.2", max(shallow))
    shallow = [tb.ece[f"b{n} linspace"]["overall"][:, 0].mean() for n in (3, 5)]
    claim("3", "ECE saída rasa overall, menor", "9.9", min(shallow))
    claim("3", "ECE saída rasa overall, maior", "15.1", max(shallow))
    per_exit = [tb.ece[f"b{n} linspace"]["branches"].mean(0) for n in (3, 5)]
    claim("3", "ECE branches, menor", "0.8", min(x.min() for x in per_exit))
    claim("3", "ECE branches, maior", "1.6", max(x.max() for x in per_exit))
    for mode, text in (("none", "4.90"), ("overall", "6.74"), ("branches", "1.16")):
        claim("3", f"ECE médio da grade, {mode}", text, np.concatenate([tb.ece[lb][mode].mean(1) for lb in GRID]).mean())

    v = [op(lb, "frac_edge").mean() for lb in GRID]
    claim("5", "na borda, menor", "84", min(v))
    claim("5", "na borda, maior", "90", max(v))
    v = [op(lb, "acc_edge").mean() for lb in GRID]
    claim("5", "acerto na borda, menor", "94.5", min(v))
    claim("5", "acerto na borda, maior", "96.4", max(v))
    v = [100 * op(lb, "macs").mean() / full for lb in GRID]
    claim("5", "custo, menor", "58", min(v))
    claim("5", "custo, maior", "72", max(v))
    v = [op(lb, "acc_cloud").mean() for lb in GRID]
    claim("5", "acerto na nuvem, menor", "52.6", min(v))
    claim("5", "acerto na nuvem, maior", "62.2", max(v))
    v = [op(lb, "acc").mean() for lb in GRID]
    claim("9", "cascata, acurácia, menor", "90.37", min(v))
    claim("9", "cascata, acurácia, maior", "91.44", max(v))
    p = paired(op("b3 linspace", "acc"), b0)
    claim("5", "cascata b3 linspace − b0", "+0.54", p["mean"], 0.02)
    claim("5", "IC inferior", "+0.004", p["lo"], 0.02)
    claim("5", "IC superior", "+1.08", p["hi"], 0.02)
    p = paired(op("b4 equal", "acc"), b0)
    claim("5", "cascata b4 equal − b0", "−0.53", p["mean"], 0.02)
    claim("5", "IC inferior", "−0.88", p["lo"], 0.02)
    claim("5", "IC superior", "−0.18", p["hi"], 0.02)
    claim("5", "cascata inv_linspace − b0", "−1.21", paired(op("b3 inv_linspace", "acc"), b0)["mean"], 0.02)
    within = sum(paired(op(lb, "acc"), b0)["lo"] <= 0 <= paired(op(lb, "acc"), b0)["hi"] for lb in GRID)
    claim("9", "configurações da grade dentro do ruído contra o b0", "6", within)
    claim("5", "b2 linspace, desvio da fração na borda", "5.5", op("b2 linspace", "frac_edge").std(ddof=1))
    claim("5", "b2 linspace, limiar mínimo", "0.80", op("b2 linspace", "p_tar").min())
    claim("5", "b2 linspace, limiar máximo", "0.96", op("b2 linspace", "p_tar").max())
    claim("5", "b2 linspace, 0.80 a 0.96, ganho de acurácia", "0.25", (tb.curve_mean("b2 linspace", "acc", 0.96) - tb.curve_mean("b2 linspace", "acc", 0.80)).mean())
    claim("5", "b2 linspace, 0.80 a 0.96, queda na borda", "11.6", (tb.curve_mean("b2 linspace", "frac_edge", 0.80) - tb.curve_mean("b2 linspace", "frac_edge", 0.96)).mean())

    def budget_diff(n, b):
        return paired(tb.budget(f"b{n} linspace", b), tb.budget(f"b{n} equal", b))

    gains = {lb: np.nanmean(tb.budget(lb, 20)) - np.nanmean(tb.budget(lb, 16)) for lb in GRID}
    claim("5", "ganho de 16 a 20 M, maior fora do b2 linspace", "0.28", max(x for lb, x in gains.items() if lb != "b2 linspace"))
    claim("5", "ganho de 16 a 20 M, b2 linspace", "1.28", gains["b2 linspace"])
    p = budget_diff(2, 14)
    claim("5", "b2 linspace − equal, 14 M", "−2.37", p["mean"])
    claim("5", "IC inferior", "−3.23", p["lo"])
    claim("5", "IC superior", "−1.51", p["hi"])
    claim("5", "b4 linspace − equal, 12 M", "−1.25", budget_diff(4, 12)["mean"])
    claim("5", "b5 linspace − equal, 12 M", "−1.67", budget_diff(5, 12)["mean"])
    p = budget_diff(3, 16)
    claim("5", "b3 linspace − equal, 16 M", "+0.65", p["mean"])
    claim("5", "IC inferior", "+0.35", p["lo"])
    claim("5", "IC superior", "+0.96", p["hi"])
    claim("5", "b4 linspace − equal, 18 M", "+0.39", budget_diff(4, 18)["mean"])
    p = budget_diff(2, 18)
    claim("5", "b2 linspace − equal, 18 M", "+0.34", p["mean"])
    claim("5", "IC inferior", "−0.10", p["lo"])
    claim("5", "IC superior", "+0.79", p["hi"])
    lows = [min(tb.curve_mean(f"b{n} linspace", "macs", q).mean() for q in P_TARS) for n in (2, 3, 4, 5)]
    claim("5", "menor custo do linspace, menor", "10.8", min(lows))
    claim("5", "menor custo do linspace, maior", "13.1", max(lows))
    check("README 5", "equal acerta mais com até 14 M (tamanhos, de 4)", 4, sum(int(budget_diff(n, 14)["mean"] < 0) for n in (2, 3, 4, 5)), 0, "README.md, seção 5")
    check("README 5", "linspace acerta mais com até 16 M (b3, b4 e b5, de 3)", 3, sum(int(budget_diff(n, 16)["mean"] > 0) for n in (3, 4, 5)), 0, "README.md, seção 5")
    check("README 5", "equal acerta mais no b2 com até 16 M", 1, int(budget_diff(2, 16)["mean"] < 0), 0, "README.md, seção 5")
    check("README 9", "linspace acerta mais com até 18 M (tamanhos, de 4)", 4, sum(int(budget_diff(n, 18)["mean"] > 0) for n in (2, 3, 4, 5)), 0, "README.md, seção 9")
    claim("9", "achado 3, maior vantagem do equal", "2.4", -budget_diff(2, 14)["mean"])
    claim("9", "achado 3, maior vantagem do linspace", "0.7", max(budget_diff(n, b)["mean"] for n in (2, 3, 4, 5) for b in (16, 18)))
    claim("9", "achado 5, inv_linspace − linspace", "−1.75", paired(op("b3 inv_linspace", "acc"), op("b3 linspace", "acc"))["mean"])

    def cost_cut(r):
        return 100 * (1 - r["cascata_macs_mean"] / r["fixa_macs_mean"])

    cheaper = [cost_cut(r) for r in tb.fixed_rows]
    claim("5", "cascata mais barata que a saída fixa, menor", "8", min(cheaper))
    claim("5", "cascata mais barata que a saída fixa, maior", "40", max(cheaper))
    big = [r["delta_mean"] for r in tb.fixed_rows if r["comparacao"][:2] in ("b4", "b5")]
    claim("5", "cascata − saída fixa, b4 e b5, menor", "0.27", min(big))
    claim("5", "cascata − saída fixa, b4 e b5, maior", "0.65", max(big))
    below = [r["comparacao"].split(":")[0] for r in tb.fixed_rows if r["ic95_sup"] < 0]
    check("README 5", "cascata abaixo da saída fixa com IC fora do zero", "v3b", " ".join(below), 0, "README.md")
    low = [r["ic95_inf"] for r in tb.fixed_rows if r["comparacao"][:2] in ("b4", "b5")]
    claim("8", "cascata − saída fixa, b4 e b5, menor limite inferior", "+0.10", min(low))
    claim("8", "cascata − saída fixa, b4 e b5, maior limite inferior", "+0.39", max(low))
    c45 = [cost_cut(r) for r in tb.fixed_rows if r["comparacao"][:2] in ("b4", "b5")]
    claim("8", "cascata, b4 e b5, redução de custo, menor", "8", min(c45))
    claim("8", "cascata, b4 e b5, redução de custo, maior", "19", max(c45))
    fixed_by_config = {r["comparacao"].split(":")[0]: r for r in tb.fixed_rows}
    r = fixed_by_config["b2 equal"]
    claim("5", "cascata − saída fixa, b2 equal", "0.31", r["delta_mean"])
    claim("8", "cascata − saída fixa, b2 equal, IC inferior", "+0.03", r["ic95_inf"])
    claim("8", "cascata − saída fixa, b2 equal, IC superior", "+0.58", r["ic95_sup"])
    claim("8", "cascata, b2 equal, redução de custo", "14", cost_cut(r))
    rest = [fixed_by_config[k] for k in ("b2 linspace", "b3 equal", "b3 linspace", "b3 inv_linspace")]
    claim("8", "cascata, b2 linspace e b3, redução de custo, menor", "14", min(cost_cut(r) for r in rest))
    claim("8", "cascata, b2 linspace e b3, redução de custo, maior", "22", max(cost_cut(r) for r in rest))
    claim("8", "cascata − saída fixa, b2 linspace e b3, menor", "−0.18", min(r["delta_mean"] for r in rest))
    claim("8", "cascata − saída fixa, b2 linspace e b3, maior", "+0.17", max(r["delta_mean"] for r in rest))
    check("README 8", "cascata − saída fixa, b2 linspace e b3, IC contém zero", len(rest), sum(r["ic95_inf"] <= 0 <= r["ic95_sup"] for r in rest), 0, "README.md")
    r = fixed_by_config["v3b"]
    claim("5", "cascata − saída fixa, v3b", "−0.16", r["delta_mean"])
    claim("8", "cascata − saída fixa, v3b, IC inferior", "−0.30", r["ic95_inf"])
    claim("8", "cascata − saída fixa, v3b, IC superior", "−0.02", r["ic95_sup"])
    claim("8", "cascata, v3b, redução de custo", "40", cost_cut(r))

    def final_rule(probs, labels, p_tar):
        conf, pred = probs.max(axis=2), probs.argmax(axis=2)
        above = conf >= p_tar
        idx = np.where(above.any(axis=1), above.argmax(axis=1), conf.shape[1] - 1)
        return pred[np.arange(len(labels)), idx] == labels

    fallback = []
    for lb, arch, n, w in CONFIGS:
        for i, s in enumerate(SEEDS):
            t = tag(arch, s, n, w)
            dt, dv = load_preds(t, "test"), load_preds(t, "val")
            pt, pv = softmax(dt["logits"], dt["T_overall"]), softmax(dv["logits"], dv["T_overall"])
            target = (pv[:, -1].argmax(1) == dv["labels"]).mean()
            accs = [(final_rule(pv, dv["labels"], q).mean(), q) for q in P_TARS]
            reach = [q for a, q in accs if a >= target]
            best = max(a for a, _ in accs)
            q = min(reach) if reach else min(q for a, q in accs if a == best)
            fallback.append(tb.ops[lb]["overall"][i]["acc"] - 100 * final_rule(pt, dt["labels"], q).mean())
    claim("4", "saída mais confiante − saída final, média", "−0.03", float(np.mean(fallback)))
    claim("4", "saída mais confiante melhor que a final, modelos", "21", int((np.array(fallback) > 0).sum()))
    stuck = [(lb, i) for lb, *_ in CONFIGS for i in range(len(SEEDS))
             if max(q["val_acc"] for q in tb.curves[lb]["overall"][i]) < tb.ops[lb]["overall"][i]["val_final"]]
    claim("4", "modelos sem limiar que alcança a saída final", "14", len(stuck))
    level = sum(all(q["val_acc"] == tb.ops[lb]["overall"][i]["val_acc"] for q in tb.curves[lb]["overall"][i] if q["p_tar"] >= tb.ops[lb]["overall"][i]["p_tar"])
                for lb, i in stuck)
    claim("4", "desses, acurácia igual do limiar escolhido até 0.99", "13", level)

    g = [tb.curve_mean(lb, "acc", 0.90).mean() - tb.curve_mean(lb, "acc", 0.85).mean() for lb in GRID]
    claim("5", "ganho de 0.85 a 0.90, menor", "0.04", min(g))
    claim("5", "ganho de 0.85 a 0.90, maior", "0.15", max(g))
    th = np.concatenate([op(lb, "p_tar") for lb in GRID])
    claim("5", "limiar em 0.85 ou 0.90", "21", int(np.isin(th, [0.85, 0.90]).sum()))
    claim("5", "limiar em 0.75 ou 0.80", "9", int(np.isin(th, [0.75, 0.80]).sum()))
    claim("5", "limiar de 0.95 a 0.97", "10", int(((th >= 0.95) & (th <= 0.97)).sum()))
    claim("8", "limiar mínimo", "0.75", th.min())
    claim("8", "limiar máximo", "0.97", th.max())
    claim("8", "limiar mediano", "0.90", float(np.median(th)))
    claim("8", "maior faixa de limiares em uma configuração", "0.20", max(op(lb, "p_tar").max() - op(lb, "p_tar").min() for lb in GRID))
    g = [max(tb.curve_mean(lb, "acc", q).mean() for q in P_TARS if q > 0.90) - tb.curve_mean(lb, "acc", 0.90).mean() for lb in GRID]
    claim("5", "ganho máximo depois de 0.90", "0.07", max(g))

    first = [np.mean([r["fractions"][0] for r in tb.ops[lb]["overall"]]) for lb in GRID if not lb.startswith("b2")]
    claim("5", "primeira saída, b3 a b5, menor", "0.1", min(first))
    claim("5", "primeira saída, b3 a b5, maior", "5.6", max(first))
    claim("5", "primeira saída, b2 equal", "39", np.mean([r["fractions"][0] for r in tb.ops["b2 equal"]["overall"]]))
    most, cost = [], []
    for lb in GRID:
        fr = np.mean([r["fractions"] for r in tb.ops[lb]["overall"]], axis=0)
        k = int(np.argmax(fr[:-1]))
        most.append(fr[k])
        cost.append(tb.macs[lb][k])
    claim("5", "saída mais usada, menor fração", "41", min(most))
    claim("5", "saída mais usada, maior fração", "72", max(most))
    claim("5", "saída mais usada, menor custo", "14.2", min(cost))
    claim("5", "saída mais usada, maior custo", "19.1", max(cost))
    claim("5", "saída mais usada, menor % da rede", "53", 100 * min(cost) / full)
    claim("5", "saída mais usada, maior % da rede", "72", 100 * max(cost) / full)
    b4 = [np.mean([r["fractions"][1] for r in tb.ops[lb]["overall"]]) for lb in ("b4 equal", "b4 linspace")]
    claim("5", "b4, segunda saída, menor", "30", min(b4))
    claim("5", "b4, segunda saída, maior", "36", max(b4))
    claim("5", "b4, custo da segunda saída", "10.8", tb.macs["b4 equal"][1])

    names = ["avião", "automóvel", "pássaro", "gato", "veado", "cachorro", "sapo", "cavalo", "navio", "caminhão"]
    per = {}
    for i, s in enumerate(SEEDS):
        r = tb.ops["b3 linspace"]["overall"][i]
        last = 3
        acc, cloud = [], []
        for c in range(10):
            m = r["labels"] == c
            acc.append(100 * r["correct"][m].mean())
            cloud.append(100 * (r["exit"][m] == last).mean())
        per[s] = (np.array(acc), np.array(cloud))
    cat, dog, bird, auto, truck, ship = 3, 5, 2, 1, 9, 8
    claim("5", "gato na nuvem, menor", "12", min(per[s][1][cat] for s in SEEDS))
    claim("5", "gato na nuvem, maior", "29", max(per[s][1][cat] for s in SEEDS))
    claim("5", "gato, acurácia, menor", "80.0", min(per[s][0][cat] for s in SEEDS))
    claim("5", "gato, acurácia, maior", "81.0", max(per[s][0][cat] for s in SEEDS))
    claim("5", "gato é a primeira na nuvem", "5", sum(int(np.argmax(per[s][1]) == cat) for s in SEEDS))
    claim("5", "gato é a menor acurácia", "5", sum(int(np.argmin(per[s][0]) == cat) for s in SEEDS))
    claim("5", "cachorro em segundo na nuvem", "5", sum(int(np.argsort(-per[s][1])[1] == dog) for s in SEEDS))
    claim("5", "cachorro em segundo na acurácia", "5", sum(int(np.argsort(per[s][0])[1] == dog) for s in SEEDS))
    claim("5", "pássaro em terceiro na acurácia", "5", sum(int(np.argsort(per[s][0])[2] == bird) for s in SEEDS))
    claim("5", "pássaro em terceiro na nuvem", "4", sum(int(np.argsort(-per[s][1])[2] == bird) for s in SEEDS))
    claim("5", "automóvel é a que menos vai à nuvem", "5", sum(int(np.argmin(per[s][1]) == auto) for s in SEEDS))
    claim("5", "caminhão entre as três que menos vão", "4", sum(int(truck in np.argsort(per[s][1])[:3]) for s in SEEDS))
    claim("5", "navio entre as três que menos vão", "4", sum(int(ship in np.argsort(per[s][1])[:3]) for s in SEEDS))

    claim("5", "b3 linspace, validação", "92.43", op(CHOSEN, "val_acc").mean())
    claim("5", "b3 linspace, teste", "91.44", op(CHOSEN, "acc").mean())
    claim("5", "b2 linspace, validação", "92.31", op("b2 linspace", "val_acc").mean())
    claim("5", "b4 linspace, validação", "91.84", op("b4 linspace", "val_acc").mean())
    claim("5", "b5 linspace, validação", "91.86", op("b5 linspace", "val_acc").mean())
    v = [op(f"b{n} equal", "val_acc").mean() for n in (2, 3, 4, 5)]
    claim("5", "configurações equal, validação, menor", "91.23", min(v))
    claim("5", "configurações equal, validação, maior", "91.44", max(v))
    val_final = np.array([r["val_final"] for r in tb.ops[CHOSEN]["overall"]])
    claim("5", "cascata − final na validação em 0.85", "−0.03", (tb.curve_mean(CHOSEN, "val_acc", 0.85) - val_final).mean())
    claim("5", "cascata − final na validação em 0.90", "+0.03", (tb.curve_mean(CHOSEN, "val_acc", 0.90) - val_final).mean())
    claim("5", "teste em 0.90, MACs", "16.6", fixed_090("macs").mean())
    claim("5", "teste em 0.90, menor acerto na borda", "96.0", fixed_090("acc_edge").min())
    claim("5", "teste em 0.90, maior acerto na borda", "96.3", fixed_090("acc_edge").max())
    claim("5", "0.95 − 0.90, acurácia", "0.03", (tb.curve_mean(CHOSEN, "acc", 0.95) - fixed_090("acc")).mean())
    claim("5", "nuvem em 0.90", "12.1", 100 - fixed_090("frac_edge").mean())
    claim("5", "nuvem em 0.95", "16.6", 100 - tb.curve_mean(CHOSEN, "frac_edge", 0.95).mean())
    claim("5", "treino 1 escolhe 0.90", "0.90", op(CHOSEN, "p_tar")[0])
    p = paired(op(CHOSEN, "acc"), op(CHOSEN, "acc", "none"))
    check("README 5", "configuração escolhida, overall − none, IC contém zero", 1, int(p["lo"] <= 0 <= p["hi"]), 0, "README.md")
    claim("5", "configuração escolhida, overall − branches", "0.37", paired(op(CHOSEN, "acc"), op(CHOSEN, "acc", "branches"))["mean"])

    claim("6", "v3b, acurácia, média", "93.02", op("v3b", "acc").mean())
    claim("6", "v3b, acurácia, desvio", "0.42", op("v3b", "acc").std(ddof=1))
    p = paired(op("v3b", "acc"), op("b3 equal", "acc"))
    claim("6", "v3b − b3 equal", "+2.31", p["mean"])
    claim("8", "v3b − b3 equal, desvio", "0.19", p["sd"])
    claim("6", "IC inferior", "+2.07", p["lo"])
    claim("6", "IC superior", "+2.55", p["hi"])
    check("README 6", "v3b − b3 equal, treinos positivos", 5, p["pos"], 0, "README.md")
    claim("6", "v3b − b0", "2.11", paired(op("v3b", "acc"), b0)["mean"], 0.02)
    claim("6", "v3b ÷ b3 equal, custo", "3.48", (op("v3b", "macs") / op("b3 equal", "macs")).mean())
    claim("6", "v3b, MACs", "56.5", op("v3b", "macs").mean())
    claim("6", "b3 equal, MACs", "16.3", op("b3 equal", "macs").mean())
    claim("6", "v3b ÷ b0, custo", "2.1", op("v3b", "macs").mean() / full)
    claim("6", "v3b, primeira saída, média", "91.98", ex["v3b"]["last"][:, 0].mean())
    claim("6", "v3b, primeira saída, desvio", "0.39", ex["v3b"]["last"][:, 0].std(ddof=1))
    claim("6", "v3b, MACs da primeira saída", "42.8", tb.macs["v3b"][0])

    sig = [r for r in tb.mcnemar if r["significant"]]
    claim("8", "McNemar, testes", "100", len(tb.mcnemar))
    check("README 8", "McNemar, significativos, overall contra none", 0, sum(r["comparacao"] == "overall vs none" for r in sig), 0, "README.md")
    check("README 8", "McNemar, significativos, overall contra branches", 11, sum(r["comparacao"] == "overall vs branches" for r in sig), 0, "README.md")
    claim("8", "McNemar, menor diferença", "0.40", min(r["delta"] for r in sig))
    claim("8", "McNemar, maior diferença", "0.92", max(r["delta"] for r in sig))

    rows = {"b3 linspace − equal": (op("b3 linspace", "acc"), op("b3 equal", "acc"), "+0.74", "0.21", "+0.48", "+1.00", 5),
            "b2 linspace − equal": (op("b2 linspace", "acc"), op("b2 equal", "acc"), "+0.63", "0.44", "+0.08", "+1.18", 5),
            "b4 linspace − equal": (op("b4 linspace", "acc"), op("b4 equal", "acc"), "+0.51", "0.31", "+0.13", "+0.89", 5),
            "b5 linspace − equal": (op("b5 linspace", "acc"), op("b5 equal", "acc"), "+0.35", "0.37", "−0.11", "+0.81", 4),
            "b3 inv_linspace − equal": (op("b3 inv_linspace", "acc"), op("b3 equal", "acc"), "−1.01", "0.26", "−1.33", "−0.69", 0)}
    for name, (a, b, m, sd, lo, hi, pos) in rows.items():
        p = paired(a, b)
        claim("8", f"{name}, média", m, p["mean"])
        claim("8", f"{name}, desvio", sd, p["sd"])
        claim("8", f"{name}, IC inferior", lo, p["lo"])
        claim("8", f"{name}, IC superior", hi, p["hi"])
        check("README 8", f"{name}, treinos positivos", pos, p["pos"], 0, "README.md")
    claim("8", "b2 linspace − equal, MACs", "2.7", paired(op("b2 linspace", "macs"), op("b2 equal", "macs"))["mean"])
    claim("8", "b4 linspace − equal, MACs", "1.0", paired(op("b4 linspace", "macs"), op("b4 equal", "macs"))["mean"])
    for n, m, pos in ((3, "+0.19", 4), (4, "−0.14", 1), (5, "+0.09", 3)):
        p = paired(op(f"b{n} equal", "acc"), op("b2 equal", "acc"))
        claim("8", f"b{n} − b2 equal", m, p["mean"])
        check("README 8", f"b{n} − b2 equal, treinos positivos", pos, p["pos"], 0, "README.md")
        check("README 8", f"b{n} − b2 equal, IC contém zero", 1, int(p["lo"] <= 0 <= p["hi"]), 0, "README.md")
    p = paired(b0, b0c)
    claim("8", "b0 − b0 do zero", "+16.58", p["mean"], 0.02)
    claim("8", "desvio", "0.13", p["sd"], 0.02)
    claim("8", "IC inferior", "+16.42", p["lo"], 0.02)
    claim("8", "IC superior", "+16.75", p["hi"], 0.02)

    sds = [ex[lb]["last"][:, -1].std(ddof=1) for lb in GRID]
    claim("8", "desvio da saída final, menor", "0.23", min(sds))
    claim("8", "desvio da saída final, maior", "0.45", max(sds))
    sds = [op(lb, "acc").std(ddof=1) for lb in GRID]
    claim("8", "desvio da cascata, menor", "0.18", min(sds))
    claim("8", "desvio da cascata, maior", "0.47", max(sds))
    claim("8", "desvio do b0", "0.56", b0.std(ddof=1), 0.01)
    claim("8", "desvio binomial em 91%", "0.29", 100 * math.sqrt(0.91 * 0.09 / 10000))
    sds = [op(lb, "macs").std(ddof=1) for lb in GRID]
    claim("8", "desvio dos MACs, menor", "0.7", min(sds))
    claim("8", "desvio dos MACs, maior", "1.5", max(sds))
    sds = [op(lb, "frac_edge").std(ddof=1) for lb in GRID]
    claim("8", "desvio da fração na borda, menor", "2.9", min(sds))
    claim("8", "desvio da fração na borda, maior", "5.5", max(sds))
    sds = [tb.curve_mean(lb, "macs", 0.90).std(ddof=1) for lb in GRID]
    claim("8", "limiar 0.90, desvio dos MACs, menor", "0.1", min(sds))
    claim("8", "limiar 0.90, desvio dos MACs, maior", "0.3", max(sds))
    sds = [tb.curve_mean(lb, "frac_edge", 0.90).std(ddof=1) for lb in GRID]
    claim("8", "limiar 0.90, desvio da borda, menor", "0.4", min(sds))
    claim("8", "limiar 0.90, desvio da borda, maior", "1.0", max(sds))
    sds = [tb.curve_mean(lb, "acc", 0.90).std(ddof=1) for lb in GRID]
    claim("8", "limiar 0.90, desvio da acurácia, menor", "0.21", min(sds))
    claim("8", "limiar 0.90, desvio da acurácia, maior", "0.40", max(sds))
    a, b = op("b3 equal", "acc"), op("b3 linspace", "acc")
    claim("8", "b3 equal, desvio", "0.38", a.std(ddof=1))
    claim("8", "b3 linspace, desvio", "0.39", b.std(ddof=1))
    claim("8", "desvio se independentes", "0.54", math.hypot(a.std(ddof=1), b.std(ddof=1)))
    claim("8", "redução pelo pareamento", "2.6", math.hypot(a.std(ddof=1), b.std(ddof=1)) / (b - a).std(ddof=1))
    c = op("v3b", "acc")
    claim("8", "redução pelo pareamento, v3b", "2.9", math.hypot(c.std(ddof=1), a.std(ddof=1)) / (c - a).std(ddof=1))
    c = op("b2 linspace", "acc")
    e = op("b2 equal", "acc")
    check("README 8", "pareamento não reduz o desvio no b2", 1, int((c - e).std(ddof=1) >= math.hypot(c.std(ddof=1), e.std(ddof=1))), 0, "README.md")

    gaps = np.array([tb.ops[lb]["overall"][i]["acc"] - ex[lb]["last"][i, -1] for lb, *_ in CONFIGS for i in range(len(SEEDS))])
    claim("10", "modelos abaixo da saída final", "34", int((gaps < 0).sum()))
    claim("10", "cascata − final, 50 modelos, média", "−0.08", gaps.mean())
    half = 2.0096 * gaps.std(ddof=1) / math.sqrt(len(gaps))
    claim("10", "IC inferior", "−0.13", gaps.mean() - half)
    claim("10", "IC superior", "−0.03", gaps.mean() + half)
    claim("10", "em imagens", "7.8", -100 * gaps.mean(), 0.02)
    p = paired(fixed_090("acc"), ex[CHOSEN]["last"][:, -1])
    claim("10", "configuração escolhida − final", "−0.14", p["mean"])
    claim("10", "IC inferior", "−0.23", p["lo"])
    claim("10", "IC superior", "−0.05", p["hi"])
    check("README 10", "abaixo da final em todos os treinos", 5, p["neg"], 0, "README.md")
    f = fixed_090("frac_edge")
    claim("10", "fração na borda em 0.90, menor", "86.9", f.min())
    claim("10", "fração na borda em 0.90, maior", "88.8", f.max())
    v = op("b2 linspace", "frac_edge")
    claim("10", "b2 linspace, variação da borda", "13", v.max() - v.min())

    p = paired(op("b3 linspace", "acc"), b0)
    check("README 8", "cascata b3 linspace − b0, treinos positivos", 4, p["pos"], 0, "README.md")
    check("README 8", "cascata b4 equal − b0, treinos positivos", 0, paired(op("b4 equal", "acc"), b0)["pos"], 0, "README.md")
    log = "logs/pilot_v5_comparacao.csv"
    if os.path.exists(log):
        pilot = pd.read_csv(log)
        eq = pilot[(pilot.config == "b3 equal") & (pilot.selecao == "acc")].iloc[0]
        li = pilot[(pilot.config == "b3 linspace") & (pilot.selecao == "acc")].iloc[0]
        claim("10", "piloto, primeira saída, equal", "1.8", eq.S1_antiga - eq.S1_nova)
        claim("10", "piloto, primeira saída, linspace", "3.2", li.S1_antiga - li.S1_nova)
        claim("10", "piloto, saída final, equal", "0.4", eq.delta_final)
        claim("10", "piloto, saída final, linspace", "0.6", li.delta_final)
    logs = glob.glob("logs/retrain_v5_2*.log")
    if logs:
        found = [m for f in logs for m in re.findall(r"OK: TREINO b(\d+) (\S+) (\S+) \(semente \d+, divisão \d+\) \((\d+) min\)", open(f, errors="ignore").read())]
        by_config = {}
        for n, w, v, minutes in found:
            by_config.setdefault((n, w, v.rsplit("r", 1)[0]), []).append(int(minutes))
        means = [np.mean(v) for v in by_config.values()]
        claim("11", "tempo por treino, média por configuração, menor (min)", "38", min(means))
        claim("11", "tempo por treino, média por configuração, maior (min)", "57", max(means))
        claim("11", "tempo total de treino (h)", "44", sum(int(m[3]) for m in found) / 60)

    stored = pd.read_csv(os.path.join(RESULTS_DIR, "per_class.csv"))
    names = ["avião", "automóvel", "pássaro", "gato", "veado", "cachorro", "sapo", "cavalo", "navio", "caminhão"]
    n_cells, worst = 0, 0.0
    for i, s in enumerate(SEEDS):
        r = tb.ops["b3 linspace"]["overall"][i]
        for c, name in enumerate(names):
            q = stored[(stored.tag == tag("", s, 3, "linspace")) & (stored.classe == name)].iloc[0]
            m = r["labels"] == c
            worst = max(worst, abs(q.acc - 100 * r["correct"][m].mean()), abs(q.frac_cloud - 100 * (r["exit"][m] == 3).mean()))
            n_cells += 2
    report.append({"bloco": "Recálculo dos CSVs", "item": "per_class.csv", "esperado": n_cells, "obtido": n_cells if worst <= 0.006 else 0,
                   "tolerancia": 0.006, "status": "OK" if worst <= 0.006 else "DIVERGE", "fonte": f"{n_cells} células, maior diferença {worst:.4f}"})


def count_macs(model, x):
    total = {"conv_linear": 0.0, "bn": 0.0}
    shapes = []

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            h, w = out.shape[2:]
            total["conv_linear"] += m.in_channels // m.groups * m.out_channels * m.kernel_size[0] * m.kernel_size[1] * h * w
        elif isinstance(m, nn.Linear):
            total["conv_linear"] += m.in_features * m.out_features
        elif isinstance(m, nn.BatchNorm2d):
            total["bn"] += 4 * inp[0].numel()

    hooks = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    with torch.no_grad():
        y = model(x)
    for h in hooks:
        h.remove()
    return total, y


def independent_profile(data, tb):
    rows = []
    architectures = [("b2", 2, ()), ("b3", 3, ()), ("b4", 4, ()), ("b5", 5, ()), ("v3b", 3, (7, 14))]
    profile = pd.read_csv(os.path.join(RESULTS_DIR, "payload.csv"))
    for name, n, extra in architectures:
        model = MobileNetV2EarlyExit(n_branches=n, pretrained=False, extra_stride1_blocks=extra).eval()
        stored = model.profile_exit_macs()
        x = torch.zeros(1, 3, 32, 32)
        back_conv, back_bn, heads = 0.0, 0.0, 0.0
        for i in range(n):
            t, x = count_macs(model.stages[i], x)
            back_conv += t["conv_linear"]
            back_bn += t["bn"]
            th, _ = count_macs(model.exits[i], x)
            heads += th["conv_linear"] + th["bn"]
            rows.append({"arquitetura": name, "saida": i + 1, "bloco": model.exit_positions[i], "thop_M": stored[i] / 1e6,
                         "conv_linear_M": (back_conv + th["conv_linear"]) / 1e6, "bn_M": (back_bn + th["bn"]) / 1e6,
                         "formato": "x".join(str(d) for d in x.shape[1:]), "kb_float32": x.numel() * 4 / 1024})
            check("Modelo", f"{name}, formato na saída {i + 1}", profile[(profile.arquitetura == ("v3b_b3" if name == "v3b" else name)) & (profile.saida == i + 1)].formato.iloc[0], rows[-1]["formato"], 0, "payload.csv")
        t, x = count_macs(model.stages[-1], x)
        final = back_conv + t["conv_linear"] + model.last_channel * 10
        rows.append({"arquitetura": name, "saida": "final", "bloco": "", "thop_M": stored[-1] / 1e6,
                     "conv_linear_M": final / 1e6, "bn_M": (back_bn + t["bn"]) / 1e6,
                     "formato": "x".join(str(d) for d in x.shape[1:]), "kb_float32": x.numel() * 4 / 1024,
                     "cabecas_anteriores_M": heads / 1e6})
        check("Modelo", f"{name}, thop = Conv2d + Linear + BatchNorm (M)", stored[-1] / 1e6, (final + back_bn + t["bn"]) / 1e6, 0.02, "contagem por hooks")
        check("Modelo", f"{name}, posições", " ".join(str(p) for p in {"b2": [5, 13], "b3": [3, 10, 14], "b4": [3, 6, 12, 15], "b5": [2, 5, 10, 13, 16], "v3b": [13, 16, 17]}[name]), " ".join(str(p) for p in model.exit_positions), 0, "README.md")
    for name, extra, expected in (("padrão", (), {2: [5, 13], 3: [3, 10, 14], 4: [3, 6, 12, 15], 5: [2, 5, 10, 13, 16]}),
                                  ("v3b", (7, 14), {3: [13, 16, 17]})):
        whole = MobileNetV2EarlyExit(n_branches=0, pretrained=False, extra_stride1_blocks=extra).eval()
        x = torch.zeros(1, 3, 32, 32)
        cost, sides = [], []
        for layer in whole.stages[0]:
            t, x = count_macs(layer, x)
            cost.append(t["conv_linear"] + t["bn"])
            sides.append(x.shape[-1])
        cum = np.cumsum(cost)
        for n, positions in expected.items():
            rule = [int(np.argmax(cum >= cum[-1] * i / (n + 1))) for i in range(1, n + 1)]
            check("Modelo", f"{name}, b{n}, posições pela regra i/(N+1) dos MACs", " ".join(map(str, positions)), " ".join(map(str, rule)), 0, "contagem por hooks")
        if not extra:
            claim("1", "blocos finais com mapa 2×2", "5", sum(side == 2 for side in sides))
    b0 = MobileNetV2EarlyExit(n_branches=0, pretrained=False).eval()
    params = sum(p.numel() for p in b0.parameters())
    claim("1", "parâmetros do b0 (M)", "2.24", params / 1e6)
    claim("1", "pesos em float32 (MB)", "8.5", params * 4 / 2 ** 20)
    b2 = MobileNetV2EarlyExit(n_branches=2, pretrained=False)
    b5 = MobileNetV2EarlyExit(n_branches=5, pretrained=False)
    claim("1", "cabeças do b2 (k)", "1.6", sum(p.numel() for p in b2.exits.parameters()) / 1e3)
    claim("1", "cabeças do b5 (k)", "4.6", sum(p.numel() for p in b5.exits.parameters()) / 1e3)
    sizes = []
    hooks = [m.register_forward_hook(lambda _m, _i, o: sizes.append(o.numel())) for m in b0.modules() if not list(m.children())]
    with torch.no_grad():
        b0(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    claim("1", "maior ativação (KB)", "384", max(sizes) * 4 / 1024)
    png = []
    for i in range(1000):
        buf = io.BytesIO()
        data.pil_test[i][0].save(buf, format="PNG")
        png.append(len(buf.getvalue()))
    claim("1", "PNG médio de 1000 imagens (KB)", "2.2", float(np.mean(png)) / 1024)
    claim("1", "imagem crua (KB)", "3.0", 32 * 32 * 3 / 1024)
    v3 = MobileNetV2EarlyExit(n_branches=3, pretrained=False, extra_stride1_blocks=(7, 14)).eval()
    claim("1", "custo do backbone da v3b (M)", "151.6", v3.profile_exit_macs()[-1] / 1e6, 0.05)
    claim("1", "custo do b0 (M)", "26.6", MobileNetV2EarlyExit(n_branches=0, pretrained=False).eval().profile_exit_macs()[-1] / 1e6)
    profile_df = pd.DataFrame(rows)
    profile_df.to_csv(os.path.join(OUT_DIR, "macs_independente.csv"), index=False)
    final_map = profile_df[profile_df.saida == "final"].set_index("arquitetura").formato
    check("README 1", "mapa final do b3", "1280x2x2", final_map["b3"], 0, "README.md")
    check("README 1", "mapa final da v3b", "1280x8x8", final_map["v3b"], 0, "README.md")
    kb = profile_df[(profile_df.arquitetura == "v3b") & (profile_df.saida != "final")].kb_float32
    claim("6", "v3b, mapa enviado, menor (KB)", "24", kb.min())
    claim("6", "v3b, mapa enviado, maior (KB)", "80", kb.max())
    lines = open("README.md", encoding="utf-8").read().split("\n")
    payload_rows = readme_table(lines, "| Corte depois do bloco")
    seen = {}
    for _, row in profile_df[profile_df.saida != "final"].iterrows():
        if row.arquitetura != "v3b":
            seen[int(row.bloco)] = row.kb_float32
    pay = pd.read_csv(os.path.join(RESULTS_DIR, "payload.csv"))
    for r in payload_rows:
        block = int(numbers(r[0])[0])
        q = pay[(pay.bloco == block) & (pay.arquitetura != "v3b_b3")].iloc[0]
        check("README 1", f"formato no corte do bloco {block}", r[2].replace("×", "x"), q.formato, 0, "README.md")
        claim("1", f"bloco {block}, float32", numbers(r[3])[0], q.fp32_KB)
        claim("1", f"bloco {block}, float16", numbers(r[4])[0], q.fp16_KB, 0.05)
        claim("1", f"bloco {block}, int8", numbers(r[5])[0], q.int8_KB, 0.05)
    shallow = pay[(pay.bloco <= 6) & (pay.arquitetura != "v3b_b3")].fp32_KB
    claim("1", "cortes rasos ÷ imagem crua, menor", "2.7", shallow.min() / 3.0)
    claim("1", "cortes rasos ÷ imagem crua, maior", "8", shallow.max() / 3.0)
    png_kb = float(np.mean(png)) / 1024
    claim("1", "cortes rasos ÷ PNG, menor", "3.6", shallow.min() / png_kb)
    claim("1", "cortes rasos ÷ PNG, maior", "11", shallow.max() / png_kb)

    relative = []
    arch_of = {f"b{n} {w}": f"b{n}" for n in (2, 3, 4, 5) for w in ("equal", "linspace", "inv_linspace")}
    arch_of["v3b"] = "v3b"
    for label, *_ in CONFIGS:
        table = profile_df[profile_df.arquitetura == arch_of[label]]
        fractions = np.mean([r["fractions"] for r in tb.ops[label]["overall"]], axis=0) / 100
        ref_t, ref_c = tb.macs["b2 equal"][-1], profile_df[(profile_df.arquitetura == "b2") & (profile_df.saida == "final")].conv_linear_M.iloc[0]
        relative.append({"config": label, "thop_pct": 100 * float((fractions * table.thop_M.values).sum()) / ref_t,
                         "conv_linear_pct": 100 * float((fractions * table.conv_linear_M.values).sum()) / ref_c})
    pd.DataFrame(relative).to_csv(os.path.join(OUT_DIR, "custo_relativo.csv"), index=False)


def calibration_sensitivity(tb, calib, device):
    rows, temps, guarantee, nll_curve = [], [], [], []
    for label, arch, n, w in CONFIGS:
        for i, s in enumerate(SEEDS):
            t = tag(arch, s, n, w)
            dt, dv = load_preds(t, "test"), load_preds(t, "val")
            z, y = calib[(label, s)]
            star_b = np.array([best_temperature(z[:, e], y) for e in range(z.shape[1])])
            flat = z.transpose(1, 0, 2).reshape(-1, 10)
            ys = np.tile(y, z.shape[1])
            star_o = best_temperature(flat, ys)
            if label == CHOSEN and s == 1:
                for e in range(z.shape[1]):
                    zz = z[:, e].astype(np.float64)
                    for grid_t in np.arange(0.8, 3.51, 0.02):
                        nll_curve.append({"saida": e + 1, "T": round(float(grid_t), 2), "nll": nll(zz, y, grid_t),
                                          "T_gravada": dt["T_branches"][e], "T_otima": star_b[e]})
            rec = {"config": label, "semente": s, "T_overall_gravada": dt["T_overall"], "T_overall_otima": star_o,
                   "nll_overall_gravada": nll(flat.astype(np.float64), ys, dt["T_overall"]), "nll_overall_otima": nll(flat.astype(np.float64), ys, star_o),
                   "T_overall_lbfgs_busca": lbfgs_line_search(flat, ys, device)}
            nb_g, nb_o = [], []
            for e in range(z.shape[1]):
                name = "final" if e == z.shape[1] - 1 else f"s{e + 1}"
                rec[f"T_{name}_gravada"] = dt["T_branches"][e]
                rec[f"T_{name}_otima"] = star_b[e]
                rec[f"T_{name}_lbfgs_busca"] = lbfgs_line_search(z[:, e], y, device)
                nb_g.append(nll(z[:, e].astype(np.float64), y, dt["T_branches"][e]))
                nb_o.append(nll(z[:, e].astype(np.float64), y, star_b[e]))
            rec["nll_branches_gravada"], rec["nll_branches_otima"] = float(np.mean(nb_g)), float(np.mean(nb_o))
            temps.append(rec)
            variants = {"sem calibração": 1.0, "overall gravada": dt["T_overall"], "overall ótima": star_o,
                        "branches gravada": dt["T_branches"], "branches ótima": star_b}
            for name, T in variants.items():
                pt, pv = softmax(dt["logits"], T), softmax(dv["logits"], T)
                p_tar = choose_threshold(pv, dv["labels"], dv["macs"])
                r = run_cascade(pt, dt["labels"], p_tar, dt["macs"])
                eces = [ece(pt[:, e].max(1), pt[:, e].argmax(1) == dt["labels"]) for e in range(n + 1)]
                rows.append({"config": label, "semente": s, "calibracao": name, "p_tar": p_tar, "acc": r["acc"], "macs": r["macs"],
                             "frac_edge": r["frac_edge"], "acc_edge": r["acc_edge"], "ece_primeira": eces[0], "ece_final": eces[-1], "ece_media": float(np.mean(eces))})
                for p in P_TARS:
                    q = run_cascade(pt, dt["labels"], p, dt["macs"])
                    guarantee.append({"config": label, "semente": s, "calibracao": name, "p_tar": p, "acc": q["acc"], "macs": q["macs"], "acc_edge": q["acc_edge"]})
            del calib[(label, s)]
    df_t, df_r, df_g = pd.DataFrame(temps), pd.DataFrame(rows), pd.DataFrame(guarantee)
    pd.DataFrame(nll_curve).to_csv(os.path.join(OUT_DIR, "curva_nll.csv"), index=False)
    df_t.to_csv(os.path.join(OUT_DIR, "temperaturas_convergidas.csv"), index=False)
    df_r.to_csv(os.path.join(OUT_DIR, "sensibilidade_calibracao.csv"), index=False)
    df_g.to_csv(os.path.join(OUT_DIR, "curvas_calibracao.csv"), index=False)
    block = "Calibração"
    gap = (df_t["T_final_otima"] - df_t["T_final_gravada"]).abs()
    check(block, "T da saída final minimiza a NLL (maior diferença em T)", 0.0, float(gap.max()), 0.05, "temperaturas_convergidas.csv")
    gap = (df_t["T_overall_otima"] - df_t["T_overall_gravada"]).abs()
    check(block, "T overall minimiza a NLL (maior diferença em T)", 0.0, float(gap.max()), 0.05, "temperaturas_convergidas.csv")
    searched = [c for c in df_t.columns if c.endswith("_lbfgs_busca")]
    gap = max(float((df_t[c] - df_t[c.replace("_lbfgs_busca", "_otima")]).abs().max()) for c in searched)
    check(block, "LBFGS com busca em linha chega ao mínimo, em todas as saídas (maior diferença em T)", 0.0, gap, 0.01, "temperaturas_convergidas.csv")


def strength_of_evidence(tb, baseline):
    corr = {lb: np.array([r["correct"] for r in tb.ops[lb]["overall"]]) for lb, *_ in CONFIGS}
    corr["b0"] = baseline["b0"]["correct"]
    corr["b0 do zero"] = baseline["b0 do zero"]["correct"]
    final = {lb: None for lb, *_ in CONFIGS}
    for lb, arch, n, w in CONFIGS:
        rows_ = []
        for s in SEEDS:
            d = load_preds(tag(arch, s, n, w), "test")
            rows_.append(d["logits"][:, -1].argmax(1) == d["labels"])
        final[lb] = np.array(rows_)
    d90 = []
    for s in SEEDS:
        d = load_preds(tag("", s, 3, "linspace"), "test")
        d90.append(run_cascade(softmax(d["logits"], d["T_overall"]), d["labels"], 0.90, d["macs"])["correct"])
    d90 = np.array(d90)

    def fixed_exit_correct(label, arch, n, w):
        out = []
        for i, s in enumerate(SEEDS):
            cum = tb.macs[label]
            k = int(np.argmax(cum >= tb.op(label, "macs")[i] - 1e-9))
            d = load_preds(tag(arch, s, n, w), "test")
            out.append(d["logits"][:, k].argmax(1) == d["labels"])
        return np.array(out)

    items = [
        ("Pesos do ImageNet", "b0 − b0 do zero", corr["b0"], corr["b0 do zero"]),
        ("Mais resolução", "v3b − b3 equal", corr["v3b"], corr["b3 equal"]),
        ("Pesos da loss", "b3 linspace − equal", corr["b3 linspace"], corr["b3 equal"]),
        ("Pesos da loss", "b2 linspace − equal", corr["b2 linspace"], corr["b2 equal"]),
        ("Pesos da loss", "b4 linspace − equal", corr["b4 linspace"], corr["b4 equal"]),
        ("Pesos da loss", "b5 linspace − equal", corr["b5 linspace"], corr["b5 equal"]),
        ("Pesos da loss", "b3 inv_linspace − equal", corr["b3 inv_linspace"], corr["b3 equal"]),
        ("Número de saídas", "b3 − b2 (equal)", corr["b3 equal"], corr["b2 equal"]),
        ("Número de saídas", "b4 − b2 (equal)", corr["b4 equal"], corr["b2 equal"]),
        ("Número de saídas", "b5 − b2 (equal)", corr["b5 equal"], corr["b2 equal"]),
        ("Cascata contra b0", "b3 linspace − b0", corr["b3 linspace"], corr["b0"]),
        ("Cascata contra b0", "b4 equal − b0", corr["b4 equal"], corr["b0"]),
        ("Cascata contra b0", "b3 inv_linspace − b0", corr["b3 inv_linspace"], corr["b0"]),
        ("Saída final contra b0", "final b3 linspace − b0", final["b3 linspace"], corr["b0"]),
        ("Saída final contra b0", "final b4 equal − b0", final["b4 equal"], corr["b0"]),
        ("Configuração escolhida", "b3 linspace em 0.90 − b0", d90, corr["b0"]),
        ("Configuração escolhida", "b3 linspace em 0.90 − final", d90, final["b3 linspace"]),
    ]
    for lb, arch, n, w in CONFIGS:
        if lb.startswith(("b4", "b5")):
            items.append(("Cascata contra saída fixa", f"{lb}: cascata − saída fixa", corr[lb], fixed_exit_correct(lb, arch, n, w)))
    rows = []
    for family, name, a, b in items:
        seed_a, seed_b = 100 * a.mean(1), 100 * b.mean(1)
        p = paired(seed_a, seed_b)
        per_image = 100 * (a.astype(float) - b.astype(float)).mean(0)
        se_img = per_image.std(ddof=1) / math.sqrt(a.shape[1])
        half_total = math.hypot(p["half"], 1.96 * se_img)
        rows.append({"familia": family, "comparacao": name, "diferenca": p["mean"], "desvio": p["sd"], "ic_inf": p["lo"], "ic_sup": p["hi"],
                     "mesmo_sinal": max(p["pos"], p["neg"]), "p_t": p["p"], "se_imagens": se_img,
                     "ic_total_inf": p["mean"] - half_total, "ic_total_sup": p["mean"] + half_total})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_t.values)

    def grade(r):
        excl_t = r.ic_inf > 0 or r.ic_sup < 0
        excl_total = r.ic_total_inf > 0 or r.ic_total_sup < 0
        if not excl_t:
            return "sem diferença demonstrada"
        if excl_total and r.p_holm < 0.05 and r.mesmo_sinal == 5:
            return "forte"
        if excl_total or r.p_holm < 0.05:
            return "moderada"
        return "fraca"

    df["forca"] = df.apply(grade, axis=1)
    df.to_csv(os.path.join(OUT_DIR, "forca_evidencia.csv"), index=False)

    rows = []
    for n in (2, 3, 4, 5):
        for b in (12, 14, 16, 18):
            for kind, flag in (("teste", False), ("validação", True)):
                x, y = tb.budget(f"b{n} linspace", b, on_validation=flag), tb.budget(f"b{n} equal", b, on_validation=flag)
                if np.isfinite(x).all() and np.isfinite(y).all():
                    p = paired(x, y)
                    rows.append({"n": n, "orcamento": b, "limiar_escolhido_em": kind, "diferenca": p["mean"], "ic_inf": p["lo"], "ic_sup": p["hi"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "orcamento_validacao.csv"), index=False)


def chosen_configuration(tb, baseline):
    rows = []
    for i, s in enumerate(SEEDS):
        d = load_preds(tag("", s, 3, "linspace"), "test")
        v = load_preds(tag("", s, 3, "linspace"), "val")
        p = softmax(d["logits"], d["T_overall"])
        r = run_cascade(p, d["labels"], 0.90, d["macs"])
        pv = softmax(v["logits"], v["T_overall"])
        rv = run_cascade(pv, v["labels"], 0.90, v["macs"])
        row = {"treino": s, "acc": r["acc"], "macs": r["macs"], "pct_b0": 100 * r["macs"] * 1e6 / d["macs"][-1], "frac_edge": r["frac_edge"],
               "acc_edge": r["acc_edge"], "acc_cloud": r["acc_cloud"], "acc_final": 100 * (p[:, -1].argmax(1) == d["labels"]).mean(),
               "acc_b0": baseline["b0"]["acc"][i], "val_acc": 100 * rv["correct"].mean(), "val_final": 100 * (pv[:, -1].argmax(1) == v["labels"]).mean(),
               "limiar_do_treino": tb.op(CHOSEN, "p_tar")[i], "acc_no_limiar_do_treino": tb.op(CHOSEN, "acc")[i]}
        for e in range(4):
            row[f"saida{e + 1}"] = 100 * (r["exit"] == e).mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "configuracao_escolhida.csv"), index=False)


def near_duplicates(data, device):
    rows = []
    xt = data.x_train.float().reshape(len(data.x_train), -1) / 255
    xe = data.x_test.float().reshape(len(data.x_test), -1) / 255

    def distances(q, r):
        out = []
        r = r.to(device)
        for i in range(0, len(q), 500):
            out.append(torch.cdist(q[i:i + 500].to(device), r).min(1).values.cpu())
        return torch.cat(out).numpy()

    for s in SEEDS:
        tr, vs, vc = data.split(41 + s)
        ref = xt[tr]
        for name, q in (("val_select", xt[vs]), ("val_calib", xt[vc]), ("teste", xe)):
            d = distances(q, ref)
            rows.append({"semente": s, "conjunto": name, "fracao_l2_abaixo_4": 100 * (d < 4).mean(),
                         "fracao_l2_abaixo_5": 100 * (d < 5).mean(), "mediana_l2": float(np.median(d))})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "quase_duplicatas.csv"), index=False)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    data = Data()

    print("[1/7] Integridade dos arquivos e metadados")
    integrity(device)
    print("[2/7] Divisões dos dados e cadeia de custódia (passagem pelos checkpoints)")
    calib, baseline, gaps = splits_and_custody(data, device)
    gaps.to_csv(os.path.join(OUT_DIR, "validacao_vs_teste.csv"), index=False)
    numeric_noise(data, device)
    print("[3/7] Recálculo das tabelas a partir dos logits")
    tb = Tables()
    recompute_csvs(tb, baseline)
    print("[4/7] Comparação com os números do README")
    check_readme_tables(tb, baseline)
    check_selection(tb, baseline, device, data)
    check_prose(tb, baseline, data)
    print("[5/7] Contagem independente de MACs, parâmetros e tamanhos")
    independent_profile(data, tb)
    print("[6/7] Convergência e sensibilidade da calibração")
    calibration_sensitivity(tb, calib, device)
    print("[7/7] Força da evidência e quase duplicatas")
    strength_of_evidence(tb, baseline)
    chosen_configuration(tb, baseline)
    near_duplicates(data, device)

    df = pd.DataFrame(report)
    out = os.path.join(OUT_DIR, "verificacao.csv")
    df.to_csv(out, index=False)
    print()
    summary = df.groupby("bloco", sort=False).status.value_counts().unstack(fill_value=0)
    print(summary.to_string())
    bad = df[df.status == "DIVERGE"]
    print(f"\n{len(df)} verificações, {len(bad)} divergências ({(time.time() - t0) / 60:.1f} min). Detalhes em {out}")
    for _, r in bad.iterrows():
        print(f"  DIVERGE [{r.bloco}] {r['item']}: esperado {r.esperado}, obtido {r.obtido}")


if __name__ == "__main__":
    main()
