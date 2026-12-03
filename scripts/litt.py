import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, minimize
import sys; sys.path.insert(0, os.path.dirname(__file__))
from features import load
from model import prep, fit, evaluate

d = load(os.environ.get("TURF_CSV", "data/historique_pmu.csv"))
d = d[d.discipline.isin(["PLAT", "ATTELE", "MONTE"]) & d.p_cote_direct.notna()].copy()
d["lp"] = np.log(d.p_cote_direct)
d["fam"] = np.where(d.discipline == "PLAT", "PLAT", "TROT")


def softmax_by(u, races):
    u = u - pd.Series(u).groupby(races).transform("max").values
    e = np.exp(u)
    return e / pd.Series(e).groupby(races).transform("sum").values


def ll_win(p, y):
    return -np.log(np.clip(p[y == 1], 1e-9, 1)).mean()


print("=== 1. Biais favori-outsider : p_corrige proportionnel a p_marche^alpha ===")
for fam, g in d.groupby("fam"):
    r, y, lp = g.race.values, g.win.values, g.lp.values
    res = minimize_scalar(lambda a: ll_win(softmax_by(a * lp, r), y), bounds=(0.5, 2), method="bounded")
    print(f"{fam}: alpha optimal {res.x:.2f} (1 = pas de biais ; >1 = favoris sous-joues) | logloss {ll_win(softmax_by(lp, r), y):.4f} -> {res.fun:.4f}")

print("\n=== 2. Methode Benter en deux etapes (modele fondamental puis combinaison avec le marche) ===")
cols_base = ["form_decay", "reg", "car_place", "rel_gains", "age_rel"]
for fam, g in d.groupby("fam"):
    cols = cols_base + (["rel_weight", "draw_rel"] if fam == "PLAT" else [])
    dates = sorted(g.date.unique())
    c1, c2 = dates[int(len(dates) * 0.4)], dates[int(len(dates) * 0.65)]
    a, b, t = g[g.date < c1], g[(g.date >= c1) & (g.date < c2)], g[g.date >= c2]
    beta, _ = fit(a, cols)  # stage 1: fundamental model only
    def fund(df):
        return prep(df, cols) @ beta
    # stage 2: logit on [log p_mkt, fundamental score]
    def nll2(w, df):
        u = w[0] * df.lp.values + w[1] * fund(df)
        return ll_win(softmax_by(u, df.race.values), df.win.values)
    w = minimize(lambda w: nll2(w, b), [1.0, 0.0], method="Nelder-Mead").x
    p_m = softmax_by(t.lp.values, t.race.values)
    p_c = softmax_by(w[0] * t.lp.values + w[1] * fund(t), t.race.values)
    tt = t.assign(pm=p_m, pc=p_c)
    hit_m = tt.loc[tt.groupby("race").pm.idxmax()].win.mean()
    hit_c = tt.loc[tt.groupby("race").pc.idxmax()].win.mean()
    # value bets: model prob * odds > 1.1
    vb = tt[tt.pc * tt.cote_direct > 1.10]
    roi = (vb.win * vb.cote_direct).sum() / max(len(vb), 1) - 1
    print(f"{fam}: poids marche {w[0]:.2f}, poids fondamental {w[1]:.2f} | test {t.race.nunique()} courses | logloss marche {ll_win(p_m, t.win.values):.4f} vs combine {ll_win(p_c, t.win.values):.4f} | 1er choix gagne {hit_m:.1%} -> {hit_c:.1%} | paris 'valeur' {len(vb)} : rendement {roi:+.1%} (cote affichee, approx.)")

print("\n=== 3. Harville vs Harville escompte (Lo & Bacon-Shone) pour le 2e ===")
rows = []
for race, g in d.groupby("race"):
    if (g.place_arrivee == 1).sum() != 1 or (g.place_arrivee == 2).sum() != 1:
        continue
    w_ = g[g.place_arrivee == 1].index[0]
    rest = g.drop(w_)
    rows.append((rest.p_cote_direct.values, (rest.place_arrivee == 2).values, g.fam.iloc[0]))


def ll2(lam, sel):
    s = 0
    for p, y, f in sel:
        q = p ** lam
        q = q / q.sum()
        s -= np.log(q[y][0])
    return s / len(sel)


for fam in ["PLAT", "TROT"]:
    sel = [r for r in rows if r[2] == fam]
    res = minimize_scalar(lambda l: ll2(l, sel), bounds=(0.3, 1.5), method="bounded")
    print(f"{fam}: {len(sel)} courses | lambda optimal {res.x:.2f} (Harville = 1) | logloss 2e {ll2(1, sel):.4f} -> {res.fun:.4f}")

print("\n=== 4. Rendement reel par tranche de cote (pari gagnant 1 EUR, cote affichee) ===")
for fam, g in d.groupby("fam"):
    b = pd.cut(g.cote_direct, [1, 3, 6, 10, 20, 50, 1000])
    t = g.groupby(b, observed=True).apply(lambda x: pd.Series({"n": len(x), "rendement": (x.win * x.cote_direct).sum() / len(x) - 1}))
    print(fam); print(t.round(3))
