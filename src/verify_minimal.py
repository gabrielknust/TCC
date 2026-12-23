import numpy as np

P_TAR = 0.90
ROW = ("{}: acurácia {:.2f}  MACs {:.2f} M  borda {:.1f}%  "
       "acerto borda {:.1f}%  acerto nuvem {:.1f}%")
runs = []

for seed in range(1, 6):
    z = np.load(f"results_v5/preds/mobilenet_r{seed}-last_b3_linspace_best_test.npz")
    labels, macs = z["labels"], z["cum_macs"]
    scaled = z["logits"].astype(np.float32) / float(z["temperature_overall"])
    probs = np.exp(scaled - scaled.max(axis=2, keepdims=True))
    probs /= probs.sum(axis=2, keepdims=True)
    conf, pred = probs.max(axis=2), probs.argmax(axis=2)

    above = conf >= P_TAR
    stopped = above.any(axis=1)
    last = conf.shape[1] - 1
    exit_idx = np.where(stopped, above.argmax(axis=1), last)
    used = np.where(stopped, exit_idx, conf.argmax(axis=1))

    correct = pred[np.arange(len(labels)), used] == labels
    edge = exit_idx < last
    runs.append([100 * correct.mean(), macs[exit_idx].mean() / 1e6, 100 * edge.mean(),
                 100 * correct[edge].mean(), 100 * correct[~edge].mean()])
    print(ROW.format(f"treino {seed}", *runs[-1]))

print(ROW.format("média   ", *np.mean(runs, axis=0)))
