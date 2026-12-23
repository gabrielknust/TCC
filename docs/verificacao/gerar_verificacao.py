import os
import re
import shutil
import subprocess
from datetime import date

import numpy as np
import pandas as pd

from src.plots import INK_2, MUTED, SURFACE, legend, new_fig

RESULTS = "results_v5"
VERIF = os.path.join(RESULTS, "verificacao")
HERE = os.path.join("docs", "verificacao")
GRID = [f"b{n} {w}" for n in (2, 3, 4, 5) for w in ("equal", "linspace")]
ALL = GRID + ["b3 inv_linspace", "v3b"]
SERIES = {1: ("saída 1", "#2a78d6"), 2: ("saída 2", "#eb6834"), 3: ("saída 3", "#1baf7a"), 4: ("saída final", "#eda100")}
CALIB = ["sem calibração", "overall gravada", "overall ótima", "branches gravada", "branches ótima"]
CALIB_LABEL = {"sem calibração": "sem calibração", "overall gravada": "overall, gravada", "overall ótima": "overall, ótima",
               "branches gravada": "branches, gravada", "branches ótima": "branches, ótima"}


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def sig(x, d=2):
    return f"{x:+.{d}f}".replace(".", ",").replace("-", "−")


def pm(m, s, d=2):
    return f"{num(m, d)} ± {num(s, d)}"


def ci(lo, hi, d=2):
    return f"{sig(lo, d)} a {sig(hi, d)}"


def rd(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def vd(name):
    return pd.read_csv(os.path.join(VERIF, name))


def loc(path, needle):
    for i, line in enumerate(open(path, encoding="utf-8"), 1):
        if needle in line:
            return f"\\arq{{{path}:{i}}}"
    raise KeyError((path, needle))


def rows(items):
    return "\n".join(" & ".join(str(c) for c in r) + "\\\\" for r in items)


def table_used():
    items = [
        ("Conjunto de dados", "CIFAR-10: 50 mil imagens de treino e 10 mil de teste, $32 \\times 32$, 10 classes", loc("src/data.py", "def test_dataset")),
        ("Divisão por treino", "40 mil de treino, 5 mil em \\texttt{val\\_select} (escolha do limiar) e 5 mil em \\texttt{val\\_calib} (temperatura), com divisão própria em cada treino (\\texttt{SPLIT\\_SEED} = 41 + treino)", loc("src/data.py", "TRAIN_FRACTION =") + "; " + loc("run_retrain_v5.sh", "local split=") + "; metadado \\texttt{split\\_seed}"),
        ("Aumento de dados", "Recorte aleatório com preenchimento de 4 pixels e espelhamento horizontal, só no treino", loc("src/data.py", "def random_crop_flip")),
        ("Normalização", "Médias e desvios do ImageNet", loc("src/data.py", "IMAGENET_MEAN =") + "; metadado \\texttt{norm\\_mean}"),
        ("Rede", "MobileNetV2 do \\texttt{torchvision} com pesos \\texttt{IMAGENET1K\\_V1}. O primeiro conv passa a ter stride 1 e é reinicializado", loc("src/model.py", 'weights = "IMAGENET1K_V1"') + "; " + loc("src/model.py", "backbone.features[0][0] = nn.Conv2d(")),
        ("Saídas antecipadas", "2 a 5 (b2 a b5), posicionadas em frações iguais dos MACs acumulados. Cabeça: BatchNorm, pooling global e camada linear", loc("src/model.py", "def _linear_flop_positions") + "; " + loc("src/model.py", "class ExitHead")),
        ("Variante v3b", "b3 com stride 1 também nos blocos 7 e 14, mapa final de $8 \\times 8$ no lugar de $2 \\times 2$", loc("run_retrain_v5.sh", 'run_config 3 equal "s7-14')),
        ("Pesos da perda", "Soma ponderada da entropia cruzada das saídas. \\texttt{equal}: 1 em todas. \\texttt{linspace}: de 0,15 a 1 com a profundidade. \\texttt{inv\\_linspace}: de 1 a 0,15", loc("src/train.py", "def get_loss_weights")),
        ("Otimização", "Adam, weight decay 0,00005, lote de 128. Fase 1: 5 épocas com o backbone congelado, taxa de 0,001. Fase 2: rede inteira, taxa de 0,0001 com cosseno até zero na época 200", loc("src/train.py", "WARMUP_EPOCHS =") + "; " + loc("src/train.py", "CosineAnnealingLR") + "; \\arq{saved_model_v5/history/}"),
        ("Calibração", "Escala de temperatura: \\texttt{none}, \\texttt{overall} (uma temperatura) e \\texttt{branches} (uma por saída), com LBFGS em \\texttt{val\\_calib}, partindo de 1,5, taxa de 0,01 e 50 iterações", loc("src/calibrate.py", "def fit_temperature") + "; " + loc("src/calibrate.py", "LBFGS_LR =")),
        ("Cascata", "A amostra encerra na primeira saída com confiança igual ou maior que o limiar. Se nenhuma atinge, vai até a saída final, e a classe é a da saída mais confiante", loc("src/stats.py", "def cascade")),
        ("Limiares", "De 0,50 a 0,95 em passos de 0,05, mais 0,96, 0,97, 0,98 e 0,99", loc("src/stats.py", "P_TAR_LIST =")),
        ("Custo", "$E[\\mathrm{MACs}] = \\Sigma_i\\, f_i \\cdot \\mathrm{MACs}_i$, com $f_i$ a fração de amostras que sai na saída $i$ e $\\mathrm{MACs}_i$ o custo acumulado até ela", loc("src/model.py", "def profile_exit_macs")),
        ("Estatística", "Diferença pareada por treino com IC95\\% por \\textit{t} (4 graus de liberdade) e teste exato de McNemar dentro do mesmo modelo, com correção de Holm", loc("src/replicas.py", "def compare") + "; " + loc("src/stats.py", "def mcnemar")),
        ("Ambiente", "NVIDIA RTX 3070, 4 vCPUs, Python 3.14.2, PyTorch 2.9.1, CUDA 12.8. Treinos de 38 a 57 min em média por configuração", "\\arq{requirements.txt}; metadado \\texttt{torch\\_version}"),
    ]
    return rows(items)


def main():
    ops, exits, comps, fixed = rd("replicas_operating_points.csv"), rd("replicas_exits.csv"), rd("replicas_comparisons.csv"), rd("replicas_fixed_exit.csv")
    base, payload, selection, times = rd("replicas_baseline.csv"), rd("payload.csv"), rd("replicas_selection.csv"), rd("replicas_times.csv")
    points = rd("stats_operating_points.csv")
    check, force, sens, temps, curves = vd("verificacao.csv"), vd("forca_evidencia.csv"), vd("sensibilidade_calibracao.csv"), vd("temperaturas_convergidas.csv"), vd("curvas_calibracao.csv")
    orc, macs, relative, gaps, dups, noise, custody, chosen, nll = (vd("orcamento_validacao.csv"), vd("macs_independente.csv"), vd("custo_relativo.csv"), vd("validacao_vs_teste.csv"),
                                                                    vd("quase_duplicatas.csv"), vd("ruido_numerico.csv"), vd("custodia_logits.csv"), vd("configuracao_escolhida.csv"), vd("curva_nll.csv"))
    readme = re.sub(r"\s+", " ", open("README.md", encoding="utf-8").read())
    V = {"data": date.today().strftime("%d/%m/%Y"), "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()}

    def comp(name, metric="acc"):
        return comps[(comps.comparacao == name) & (comps.metrica == metric)].iloc[0]

    def op(config, mode="overall"):
        return ops[(ops.config == config) & (ops["mode"] == mode)].iloc[0]

    def forca(name):
        return force[force.comparacao == name].iloc[0]

    def obtained(item):
        return float(check[check["item"] == item].obtido.iloc[0])

    thousands = lambda n: f"{n:,}".replace(",", ".")
    assert int((check.status == "DIVERGE").sum()) == 7
    V["n_total"], V["n_ok"], V["n_div"] = thousands(len(check)), thousands(int((check.status == "OK").sum())), int((check.status == "DIVERGE").sum())

    ch = chosen.mean(numeric_only=True)
    V.update(ch_acc=num(ch.acc), ch_pct=num(ch.pct_b0, 0), ch_edge=num(ch.frac_edge, 1), ch_s1=num(ch.saida1, 1), ch_s2=num(ch.saida2, 1), ch_s3=num(ch.saida3, 1), ch_s4=num(ch.saida4, 1))
    f = forca("b3 linspace em 0.90 − b0")
    V.update(ch_vs_b0=num(f.diferenca), ch_vs_b0_ci=ci(f.ic_inf, f.ic_sup), ch_low_total=sig(f.ic_total_inf))
    f = forca("b3 linspace em 0.90 − final")
    V.update(ch_vs_final=sig(f.diferenca), ch_vs_final_ci=ci(f.ic_inf, f.ic_sup))
    assert (chosen.acc < chosen.acc_final).all() and (chosen.val_acc.mean() > chosen.val_final.mean())

    b3l = temps[temps.config == "b3 linspace"].mean(numeric_only=True)
    V.update(tf_g=num(b3l.T_final_gravada), tf_o=num(b3l.T_final_otima))
    searched = [c for c in temps.columns if c.endswith("_lbfgs_busca")]
    assert max((temps[c] - temps[c.replace("_lbfgs_busca", "_otima")]).abs().max() for c in searched) < 0.01

    grid_sens = sens[sens.config.isin(GRID)]
    grid_curves = curves[curves.config.isin(GRID)]
    budget16, limit = {}, {}
    for cal in CALIB:
        g = grid_curves[grid_curves.calibracao == cal]
        vals = []
        for _, h in g.groupby(["config", "semente"]):
            ok = h[h.macs <= 16]
            vals.append(ok.acc.max() if len(ok) else np.nan)
        budget16[cal] = np.nanmean(vals)
        good = None
        for p in sorted(g.p_tar.unique()):
            if g[g.p_tar == p].acc_edge.min() < 100 * p:
                break
            good = p
        limit[cal] = good
    V["br_drop"] = num(budget16["branches gravada"] - budget16["branches ótima"])
    V.update(lim_none=num(limit["sem calibração"]), lim_ov_g=num(limit["overall gravada"]), lim_ov_o=num(limit["overall ótima"]), lim_br_g=num(limit["branches gravada"]), lim_br_o=num(limit["branches ótima"]))
    mean_sens = grid_sens.groupby("calibracao").mean(numeric_only=True)
    tab = []
    for cal in CALIB:
        m = mean_sens.loc[cal]
        tab.append((CALIB_LABEL[cal], num(m.ece_primeira), num(m.ece_final), num(m.ece_media), num(limit[cal]), num(m.acc), num(m.macs), num(m.frac_edge, 1), num(budget16[cal])))
    V["tab_sens"] = rows(tab)
    V.update(ece_b_g=num(mean_sens.loc["branches gravada"].ece_media), ece_b_o=num(mean_sens.loc["branches ótima"].ece_media), edge_b_g=num(mean_sens.loc["branches gravada"].frac_edge, 1), edge_b_o=num(mean_sens.loc["branches ótima"].frac_edge, 1),
             macs_b_g=num(mean_sens.loc["branches gravada"].macs), macs_b_o=num(mean_sens.loc["branches ótima"].macs), acc_b_g=num(mean_sens.loc["branches gravada"].acc), acc_b_o=num(mean_sens.loc["branches ótima"].acc),
             ece_o_o=num(mean_sens.loc["overall ótima"].ece_media), ece_none=num(mean_sens.loc["sem calibração"].ece_media))
    s3l = sens[sens.config == "b3 linspace"].groupby("calibracao").acc.mean()
    V.update(ch_ov_g=num(s3l["overall gravada"]), ch_ov_o=num(s3l["overall ótima"]))
    V["tab_temps"] = rows([
        ("Gravada", num(b3l.T_s1_gravada), num(b3l.T_s2_gravada), num(b3l.T_s3_gravada), num(b3l.T_final_gravada), num(b3l.T_overall_gravada)),
        ("Que minimiza a NLL", num(b3l.T_s1_otima), num(b3l.T_s2_otima), num(b3l.T_s3_otima), num(b3l.T_final_otima), num(b3l.T_overall_otima)),
    ])

    b0_row = ops[ops.config == "b0"].iloc[0]
    tab = [("b0", "", "", "", "", "", pm(b0_row.acc_mean, b0_row.acc_std))]
    for c in ALL:
        e = exits[(exits.config == c) & (exits.selecao == "last")].iloc[0]
        cells = [pm(e[f"saida{i}_mean"], e[f"saida{i}_std"]) if pd.notna(e.get(f"saida{i}_mean")) else "" for i in range(1, 6)]
        tab.append((c.replace("inv_linspace", "inv\\_linspace"), *cells, pm(e.final_mean, e.final_std)))
    V["tab_saidas"] = rows(tab)
    get_e = lambda c: exits[(exits.config == c) & (exits.selecao == "last")].iloc[0]
    d = [get_e(f"b{n} equal").saida1_mean - get_e(f"b{n} linspace").saida1_mean for n in (2, 3, 4, 5)]
    V.update(eq_s1_lo=num(min(d), 1), eq_s1_hi=num(max(d), 1))
    d = [get_e(f"b{n} linspace").final_mean - get_e(f"b{n} equal").final_mean for n in (2, 3, 4, 5)]
    V.update(li_f_lo=num(min(d)), li_f_hi=num(max(d)))
    b0z = ops[ops.config == "b0 sem pré-treino"].iloc[0]
    V.update(b0z=pm(b0z.acc_mean, b0z.acc_std), b0z_d=num(comp("b0 − b0 sem pré-treino").delta_mean), b0_acc=num(b0_row.acc_mean))

    tab = [("b0", "", pm(b0_row.acc_mean, b0_row.acc_std), num(b0_row.macs_mean, 1), "100", "0", "", "")]
    for c in ALL:
        r = op(c)
        lim = [float(x) for x in r.p_tar.split(" / ")]
        tab.append((c.replace("inv_linspace", "inv\\_linspace"), f"{num(min(lim))} a {num(max(lim))}", pm(r.acc_mean, r.acc_std), pm(r.macs_mean, r.macs_std, 1), num(r.macs_rel_b0, 0), pm(r.frac_edge_mean, r.frac_edge_std, 1), num(r.acc_edge_mean, 1), num(r.acc_cloud_mean, 1)))
    V["tab_ops"] = rows(tab)
    g = ops[ops.config.isin(GRID) & (ops["mode"] == "overall")]
    V.update(g_acc_lo=num(g.acc_mean.min()), g_acc_hi=num(g.acc_mean.max()), g_pct_lo=num(g.macs_rel_b0.min(), 0), g_pct_hi=num(g.macs_rel_b0.max(), 0), g_edge_lo=num(g.frac_edge_mean.min(), 0), g_edge_hi=num(g.frac_edge_mean.max(), 0),
             g_ae_lo=num(g.acc_edge_mean.min(), 1), g_ae_hi=num(g.acc_edge_mean.max(), 1), g_ac_lo=num(g.acc_cloud_mean.min(), 1), g_ac_hi=num(g.acc_cloud_mean.max(), 1), sd_lo=num(g.acc_std.min()), sd_hi=num(g.acc_std.max()))
    V.update(val_b3l=num(obtained("b3 linspace, validação")), val_085=sig(obtained("cascata − final na validação em 0.85")), val_090=sig(obtained("cascata − final na validação em 0.90")))

    tab = [(int(r.treino), num(r.acc), num(r.macs), num(r.pct_b0, 0), num(r.frac_edge, 1), num(r.acc_edge, 1), num(r.acc_final), num(r.acc_b0)) for r in chosen.itertuples()]
    tab.append(("\\midrule Média", num(ch.acc), num(ch.macs), num(ch.pct_b0, 0), num(ch.frac_edge, 1), num(ch.acc_edge, 1), num(ch.acc_final), num(ch.acc_b0)))
    V["tab_escolhida"] = rows(tab)

    grade = {"forte": "forte", "moderada": "moderada", "fraca": "fraca", "sem diferença demonstrada": "sem diferença"}
    lines, last = [], None
    for r in force.itertuples():
        if last is not None and r.familia != last:
            lines.append("\\midrule")
        last = r.familia
        name = r.comparacao.replace("inv_linspace", "inv\\_linspace").replace("0.90", "0,90").replace("saída fixa", "fixa")
        holm = "<0,001" if r.p_holm < 0.001 else num(r.p_holm, 3 if r.p_holm < 0.01 else 2)
        lines.append(" & ".join((name, sig(r.diferenca), ci(r.ic_inf, r.ic_sup), f"{r.mesmo_sinal} de 5", holm, ci(r.ic_total_inf, r.ic_total_sup), grade[r.forca])) + "\\\\")
    V["tab_forca"] = "\n".join(lines)
    V["n_forca"] = len(force)

    test, val = orc[orc.limiar_escolhido_em == "teste"], orc[orc.limiar_escolhido_em == "validação"]
    excl = lambda t: {(r.n, r.orcamento, np.sign(r.diferenca)) for r in t.itertuples() if r.ic_inf > 0 or r.ic_sup < 0}
    assert excl(test) == excl(val)
    V.update(orc_n=len(excl(test)), orc_total=len(test))
    tab = []
    for n in (2, 3, 4, 5):
        cells = [f"b{n}"]
        for b in (12, 14, 16, 18):
            r = test[(test.n == n) & (test.orcamento == b)]
            if not len(r):
                cells.append("")
                continue
            r = r.iloc[0]
            text = f"{sig(r.diferenca)} ({ci(r.ic_inf, r.ic_sup)})"
            cells.append(f"\\textbf{{{text}}}" if r.ic_inf > 0 or r.ic_sup < 0 else text)
        tab.append(cells)
    V["tab_orcamento"] = rows(tab)

    tab = []
    for c in ALL:
        r = fixed[fixed.comparacao == f"{c}: cascata − saída fixa"].iloc[0]
        tab.append((c.replace("inv_linspace", "inv\\_linspace"), f"{num(r.fixa_acc_mean)}; {num(r.fixa_macs_mean, 1)}", f"{num(r.cascata_acc_mean)}; {num(r.cascata_macs_mean, 1)}", sig(r.delta_mean), ci(r.ic95_inf, r.ic95_sup), num(100 * (1 - r.cascata_macs_mean / r.fixa_macs_mean), 0)))
    V["tab_fixa"] = rows(tab)

    d = [comp(f"{c}: overall − none").delta_mean for c in ALL]
    V.update(ov_none_lo=sig(min(d)), ov_none_hi=sig(max(d)))
    r = comp("v3b − b3 equal")
    V.update(v3b_acc=pm(op("v3b").acc_mean, op("v3b").acc_std), v3b_d=num(r.delta_mean), v3b_ci=ci(r.ic95_inf, r.ic95_sup), v3b_x=num(comp("v3b ÷ b3 equal", "macs").delta_mean))
    means = selection.groupby("config")[["delta_final_last_acc", "delta_final_acc_loss"]].mean()
    b0_sel = base[base.config == "b0"].pivot(index="semente", columns="selecao", values="acc")
    V.update(sel_la_lo=sig(means.delta_final_last_acc.min()), sel_la_hi=sig(means.delta_final_last_acc.max()), sel_al_lo=num(means.delta_final_acc_loss.min()), sel_al_hi=num((b0_sel["acc"] - b0_sel["loss"]).mean()))

    groups = [("2 e 3", 3), ("5 e 6", 5), ("10", 10), ("12 e 13", 12), ("14, 15 e 16", 14)]
    tab = []
    for name, block in groups:
        r = payload[(payload.bloco == block) & (payload.arquitetura != "v3b_b3")].iloc[0]
        tab.append((name, r.formato.replace("x", " $\\times$ "), num(r.fp32_KB, 1), num(r.fp16_KB, 2), num(r.int8_KB, 1)))
    V["tab_payload"] = rows(tab)
    V.update(img_raw=num(payload.imagem_crua_KB.iloc[0], 1), img_png=num(payload.imagem_png_KB.iloc[0]))

    v = points[points.tag.str.contains(r"r\d-last_b2_linspace") & (points["mode"] == "overall")].frac_edge
    V.update(edge_var=num(v.max() - v.min(), 0), edge_lo=num(chosen.frac_edge.min(), 1), edge_hi=num(chosen.frac_edge.max(), 1))

    labels = {"Integridade": "Arquivos, históricos de treino, logs e metadados dos checkpoints",
              "Dados": "Divisões por semente e rótulos de teste",
              "Checkpoints e logits": "Nova passagem dos checkpoints pelas imagens, contra os logits gravados e o b0",
              "Recálculo dos CSVs": "CSVs consolidados e da inferência original, a partir dos logits",
              "README": "Números das tabelas e do texto do README",
              "Modelo": "MACs, posições das saídas e formatos, por contagem própria",
              "Calibração": "Se a temperatura gravada minimiza a NLL"}
    grouped = check.assign(bloco=check.bloco.str.replace(r"^README.*", "README", regex=True))
    tab = []
    for name, text in labels.items():
        g = grouped[grouped.bloco == name]
        tab.append((name, text, len(g), int((g.status == "OK").sum()), int((g.status == "DIVERGE").sum())))
    V["tab_blocos"] = rows(tab)
    cells = check[check.bloco == "Recálculo dos CSVs"].fonte.str.extract(r"(\d+) células").dropna()[0].astype(int).sum()
    V["n_celulas"] = f"{cells:,}".replace(",", ".")

    for text in ("minimizando a NLL em `val_calib`", "de 0.34 a 0.78 pp", "A partir de 16 M, o `linspace` acerta mais", "Em todos os modelos a acurácia sobe rápido até cerca de 14 M MACs e estabiliza perto de 16 M", "de 0.14 a 2.59 pp"):
        assert text in readme, text
    budget = rd("replicas_budget.csv")
    bud = lambda c, b: budget[(budget.config == c) & (budget["mode"] == "overall") & (budget.orcamento_M == b)].acc_mean.iloc[0]
    V["tab_div"] = rows([
        ("``$T$ é otimizada com LBFGS [...], minimizando a NLL em \\texttt{val\\_calib}'' (seção 3)", f"O otimizador termina antes do mínimo. Na saída final do b3 \\texttt{{linspace}}, $T$ gravada de {num(b3l.T_final_gravada)} e ótima de {num(b3l.T_final_otima)}. Na v3b, a diferença chega a {num((temps.T_overall_otima - temps.T_overall_gravada).abs().max())} em \\texttt{{overall}}", "Seção 4.3. É o único ponto que muda conclusões"),
        ("``Em todos os modelos a acurácia [...] estabiliza perto de 16 M'' (seção 5)", f"Vale em 7 das 8 configurações. O b2 \\texttt{{linspace}} ainda ganha {num(bud('b2 linspace', 20) - bud('b2 linspace', 16))} pp de 16 a 20 M", "Ajustar a frase"),
        ("``A partir de 16 M, o \\texttt{linspace} acerta mais'' (seção 5)", f"No b2, com 16 M, o \\texttt{{equal}} acerta mais ({num(bud('b2 equal', 16))}\\% contra {num(bud('b2 linspace', 16))}\\%). A frase vale no b3, no b4 e no b5 e, no b2, a partir de 18 M", "Ajustar a frase"),
        ("``de 0.34 a 0.78 pp'' (seção 2)", f"O menor valor é {num(min(get_e(f'b{n} linspace').final_mean - get_e(f'b{n} equal').final_mean for n in (2, 3, 4, 5)), 3)}, que arredonda para 0,33", "Arredondamento"),
        ("``+2.59'' e ``de 0.14 a 2.59 pp'' (seção 6)", f"O valor é {num((b0_sel['acc'] - b0_sel['loss']).mean(), 3)}, que arredonda para 2,60", "Arredondamento"),
    ])

    final = macs[macs.saida == "final"].set_index("arquitetura")
    deep = macs[(macs.arquitetura == "b5") & (macs.saida == "5")].thop_M.iloc[0]
    rel = relative.set_index("config").loc["b3 linspace"]
    V.update(thop_b0=num(final.loc["b2"].thop_M), bn_b0=num(final.loc["b2"].bn_M), conv_b0=num(final.loc["b2"].conv_linear_M), rel_thop=num(rel.thop_pct, 1), rel_conv=num(rel.conv_linear_pct, 1),
             heads_max=num(final.loc["b5"].cabecas_anteriores_M), deep_pct=num(100 * deep / final.loc["b5"].thop_M, 0))
    assert abs(final.loc["b2"].conv_linear_M + final.loc["b2"].bn_M - final.loc["b2"].thop_M) < 0.02
    c = custody.iloc[0]
    V.update(cust_logit=num(c.maior_diferenca_logit), cust_acc=num(c.maior_diferenca_acc_pp), cust_flips=int(c.predicoes_diferentes), cust_total=f"{num(c.predicoes_total / 1e6, 1)} milhões")
    on, off = noise[noise.tf32].iloc[0], noise[~noise.tf32].iloc[0]
    V.update(tf_on=num(on.maior_diferenca_logit_128_500), tf_off=num(off.maior_diferenca_logit_128_500, 5))
    g = gaps.groupby("config").mean(numeric_only=True)
    V.update(gap_s_lo=num((g.val_select - g.teste).min()), gap_s_hi=num((g.val_select - g.teste).max()), gap_c_lo=num((g.val_calib - g.teste).min()), gap_c_hi=num((g.val_calib - g.teste).max()))
    dup = dups.groupby("conjunto").fracao_l2_abaixo_5.mean()
    V.update(dup_s=num(dup["val_select"], 1), dup_c=num(dup["val_calib"], 1), dup_t=num(dup["teste"], 1))

    V["tempo_treino"] = num(times[times.config == "b3 linspace"].min_mean.iloc[0], 0)
    e = get_e("b3 linspace")
    half = 2.776445 * e.final_std * np.sqrt(1.2)
    V.update(pred_lo=num(e.final_mean - half), pred_hi=num(e.final_mean + half))

    pairs = []
    for s in range(1, 6):
        a = points[(points.tag == f"mobilenet_r{s}-last_b3_linspace_best") & (points["mode"] == "overall")].acc.iloc[0]
        b = base[(base.config == "b0") & (base.selecao == "last") & (base.semente == s)].acc.iloc[0]
        pairs.append((s, a, b, a - b))
    V["tab_exemplo"] = rows([(s, num(a), num(b), sig(d)) for s, a, b, d in pairs])
    dd = np.array([p[3] for p in pairs])
    half = 2.776445 * dd.std(ddof=1) / np.sqrt(5)
    V.update(ex_mean=sig(dd.mean(), 3), ex_sd=num(dd.std(ddof=1), 3), ex_half=num(half, 3), ex_lo=sig(dd.mean() - half), ex_hi=sig(dd.mean() + half))
    ref = comp("b3 linspace: cascata − b0")
    assert abs(dd.mean() - ref.delta_mean) < 0.002 and abs(dd.mean() - half - ref.ic95_inf) < 0.002

    F = lambda n: forca(n).forca
    assert F("b0 − b0 do zero") == "forte" and F("v3b − b3 equal") == "forte"
    for name in ("b0 − b0 sem pré-treino", "b3: linspace − equal", "b3: inv_linspace − equal", "b3 − b2 (equal)", "b3 linspace: saída final − b0", "b3 linspace: overall − none", "v3b − b3 equal"):
        assert len(comps[comps.comparacao == name]), name
    evid = [
        ("Pesos do ImageNet", f"{sig(comp('b0 − b0 sem pré-treino').delta_mean)} pp no b0 (IC95\\% de {ci(comp('b0 − b0 sem pré-treino').ic95_inf, comp('b0 − b0 sem pré-treino').ic95_sup)})", "\\arq{replicas_comparisons.csv}; ``b0 − b0 sem pré-treino''. \\arq{replicas_baseline.csv}; acurácia por treino", f"{F('b0 − b0 do zero').capitalize()}. O b0 do zero usa a receita de ajuste fino"),
        ("Cascata acerta perto do b0 com menos custo", f"{V['g_acc_lo']}\\% a {V['g_acc_hi']}\\% contra {V['b0_acc']}\\%, com {V['g_pct_lo']}\\% a {V['g_pct_hi']}\\% do custo", "\\arq{replicas_operating_points.csv}; \\texttt{mode} = \\texttt{overall}. \\arq{replicas_comparisons.csv}; ``...: cascata − b0''", f"Sem diferença demonstrada em 6 das 8 configurações, b3 \\texttt{{linspace}} {F('b3 linspace − b0')} ({sig(forca('b3 linspace − b0').diferenca)}), b4 \\texttt{{equal}} {F('b4 equal − b0')} ({sig(forca('b4 equal − b0').diferenca)})"),
        ("Configuração escolhida", f"{V['ch_acc']}\\%, {num(ch.macs, 1)} M MACs ({V['ch_pct']}\\% do b0), {V['ch_edge']}\\% na borda", "\\arq{verificacao/configuracao_escolhida.csv}. \\arq{src/verify_minimal.py}", f"Contra o b0, sem diferença demonstrada. Contra a própria saída final, {V['ch_vs_final']} pp, {F('b3 linspace em 0.90 − final')}"),
        ("Cascata contra saída fixa", f"{num(min(100 * (1 - fixed.cascata_macs_mean / fixed.fixa_macs_mean)), 0)}\\% a {num(max(100 * (1 - fixed.cascata_macs_mean / fixed.fixa_macs_mean)), 0)}\\% menos custo. No b4 e no b5, de {sig(fixed[fixed.comparacao.str[:2].isin(['b4', 'b5'])].delta_mean.min())} a {sig(fixed[fixed.comparacao.str[:2].isin(['b4', 'b5'])].delta_mean.max())} pp", "\\arq{replicas_fixed_exit.csv}; ``...: cascata − saída fixa''", f"b5 \\texttt{{linspace}} {F('b5 linspace: cascata − saída fixa')}, demais do b4 e do b5 moderada. b2, b3 e v3b empatam em acurácia"),
        ("\\texttt{linspace} contra \\texttt{equal} no ponto de operação", f"b3 {sig(comp('b3: linspace − equal').delta_mean)}, b2 {sig(comp('b2: linspace − equal').delta_mean)}, b4 {sig(comp('b4: linspace − equal').delta_mean)}, b5 {sig(comp('b5: linspace − equal').delta_mean)} pp", "\\arq{replicas_comparisons.csv}; ``bN: linspace − equal'', \\texttt{metrica} = \\texttt{acc}", f"b3 {F('b3 linspace − equal')}, b2 {F('b2 linspace − equal')}, b4 e b5 sem diferença demonstrada"),
        ("\\texttt{linspace} contra \\texttt{equal} por orçamento", f"\\texttt{{equal}} até {sig(comp('b2: linspace − equal até 14 M MACs').delta_mean)} pp com 14 M, \\texttt{{linspace}} até {sig(comp('b3: linspace − equal até 18 M MACs').delta_mean)} pp com 18 M", "\\arq{verificacao/orcamento_validacao.csv}. \\arq{replicas_budget.csv}; \\texttt{mode} = \\texttt{overall}", "Confirmado só nas células em negrito da Tabela~\\ref{tab:orcamento}"),
        ("Mais peso nas saídas rasas piora a cascata", f"\\texttt{{inv\\_linspace}} − \\texttt{{equal}}: {sig(comp('b3: inv_linspace − equal').delta_mean)} pp no b3", "\\arq{replicas_comparisons.csv}; ``b3: inv\\_linspace − equal''", f"{F('b3 inv_linspace − equal').capitalize()}. Avaliado só no b3"),
        ("Número de saídas não muda a acurácia", f"b3, b4 e b5 contra b2: {sig(comp('b3 − b2 (equal)').delta_mean)}, {sig(comp('b4 − b2 (equal)').delta_mean)}, {sig(comp('b5 − b2 (equal)').delta_mean)} pp", "\\arq{replicas_comparisons.csv}; ``bN − b2 (equal)''", "Sem diferença demonstrada, o que não prova igualdade"),
        ("Saída final contra o b0", f"b3 \\texttt{{linspace}} {sig(comp('b3 linspace: saída final − b0').delta_mean)} pp, b4 \\texttt{{equal}} {sig(comp('b4 equal: saída final − b0').delta_mean)} pp", "\\arq{replicas_comparisons.csv}; ``...: saída final − b0''", f"{F('final b3 linspace − b0').capitalize()} e {F('final b4 equal − b0')}"),
        ("Calibração no ponto de operação", f"\\texttt{{overall}} − \\texttt{{none}}: de {V['ov_none_lo']} a {V['ov_none_hi']} pp", "\\arq{replicas_comparisons.csv}; ``...: overall − none''. \\arq{stats_comparisons.csv}; McNemar", "Sem diferença demonstrada. Vale para \\texttt{overall}. Com \\texttt{branches} e $T$ ótima, deixa de valer (seção 4.3)"),
        ("Garantia do limiar", f"Até {V['lim_none']} sem calibração, {V['lim_ov_g']} com \\texttt{{overall}} e {V['lim_br_g']} com \\texttt{{branches}}", "\\arq{verificacao/curvas_calibracao.csv}; coluna \\texttt{acc\\_edge}, por \\texttt{calibracao} e \\texttt{p\\_tar}", f"Com $T$ ótima, {V['lim_ov_o']} e {V['lim_br_o']}"),
        ("Escolha do modelo pela loss", f"Perde de {V['sel_al_lo']} a {V['sel_al_hi']} pp. Mínimo da loss final nas épocas 12 a 27 em 47 de 50 treinos", "\\arq{replicas_selection.csv}; \\texttt{delta\\_final\\_acc\\_loss}, \\texttt{minimo\\_val\\_loss}. \\arq{saved_model_v5/history/}", "Medida direta, sem teste de hipótese"),
        ("Mais resolução", f"v3b: {sig(comp('v3b − b3 equal').delta_mean)} pp, {V['v3b_x']} vezes o custo", "\\arq{replicas_comparisons.csv}; ``v3b − b3 equal'', ``v3b ÷ b3 equal''", f"{F('v3b − b3 equal').capitalize()}. Resolução e custo crescem juntos"),
        ("Dificuldade por classe", "Gato e cachorro vão mais à nuvem nos 5 treinos", "\\arq{per_class.csv}; colunas \\texttt{frac\\_cloud}, \\texttt{acc}", "Descritivo, só no b3 \\texttt{linspace}"),
        ("Tamanho do mapa enviado", f"Menor que a imagem crua só a partir do bloco 14 em float32 (2,5 contra {V['img_raw']} KB)", "\\arq{payload.csv}", "Contagem direta. Sem medição de rede"),
    ]
    V["tab_evidencias"] = rows(evid)
    V["tab_usado"] = table_used()

    run = lambda *args: subprocess.run(["uv", "run", "--offline", "python", "-m", *args], capture_output=True, text=True, check=True).stdout.strip()
    V["saida_minima"] = run("src.verify_minimal")
    V["saida_par"] = run("src.compare_configs", "b3 linspace", "b0")
    item = lambda name: float(check[check["item"] == name].obtido.iloc[0])
    V.update(lim_below=int(item("modelos abaixo da saída final")), lim_mean=sig(item("cascata − final, 50 modelos, média")), lim_img=num(item("em imagens"), 1))
    pilot = pd.read_csv("logs/pilot_v5_comparacao.csv")
    pe, pl = pilot[(pilot.config == "b3 equal") & (pilot.selecao == "acc")].iloc[0], pilot[(pilot.config == "b3 linspace") & (pilot.selecao == "acc")].iloc[0]
    V.update(pil_s1e=num(pe.S1_antiga - pe.S1_nova, 1), pil_s1l=num(pl.S1_antiga - pl.S1_nova, 1), pil_fe=num(pe.delta_final, 1), pil_fl=num(pl.delta_final, 1))

    fig, axes = new_fig(1, 1, w=6.2, h=3.3)
    ax = axes[0][0]
    for e, (name, color) in SERIES.items():
        g = nll[nll.saida == e].sort_values("T")
        low = g.nll.min()
        ax.plot(g["T"], g.nll - low, lw=2, color=color, label=name)
        tg, to = g.T_gravada.iloc[0], g.T_otima.iloc[0]
        yg = np.interp(tg, g["T"], g.nll - low)
        yo = np.interp(to, g["T"], g.nll - low)
        ax.scatter([tg], [yg], s=70, facecolor=SURFACE, edgecolor=color, linewidth=2, zorder=4)
        ax.scatter([to], [yo], s=70, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=5)
        right = g[g["T"] > to]
        level = 0.0105 if e == 3 else 0.03
        x_label = float(np.interp(level, right.nll - low, right["T"]))
        ax.annotate(name, (x_label, level), textcoords="offset points", xytext=(6, -1), fontsize=8, color=INK_2, va="center")
    ax.axvline(1.5, color=MUTED, lw=1, ls="--", zorder=1)
    ax.annotate("início do ajuste, T = 1,5", (1.5, 0.0385), textcoords="offset points", xytext=(5, 0), fontsize=8, color=INK_2, va="center")
    ax.scatter([], [], s=70, facecolor=SURFACE, edgecolor=MUTED, linewidth=2, label="T gravada")
    ax.scatter([], [], s=70, color=MUTED, edgecolor=SURFACE, linewidth=1.5, label="T que minimiza a NLL")
    ax.set_xlim(0.85, 3.2)
    ax.set_ylim(-0.002, 0.04)
    ax.set_xlabel("temperatura T", fontsize=9)
    ax.set_ylabel("NLL acima do mínimo da saída", fontsize=9)
    legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=6, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figuras"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figuras", "convergencia_temperatura.png"), dpi=200, facecolor=SURFACE)

    text = open(os.path.join(HERE, "modelo.tex"), encoding="utf-8").read()
    missing = set(re.findall(r"@@(\w+)@@", text)) - set(V)
    assert not missing, missing
    text = re.sub(r"@@(\w+)@@", lambda m: str(V[m.group(1)]), text)
    with open(os.path.join(HERE, "verificacao.tex"), "w", encoding="utf-8") as fh:
        fh.write(text)
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "verificacao.tex"], cwd=HERE, check=True, capture_output=True)
    shutil.copy(os.path.join(HERE, "verificacao.pdf"), os.path.join("docs", "verificacao_resultados.pdf"))
    print("docs/verificacao_resultados.pdf")


if __name__ == "__main__":
    main()
