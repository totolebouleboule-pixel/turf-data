import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))

from monte_carlo import simuler

CUT = "2026-06-01"
d = pd.read_pickle("d.pkl")
d = d[d.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())].copy()
d["drift"] = d.cote_direct / d.cote_reference - 1


def roi(x):
    return (x.win * x.cote_direct).sum() / max(len(x), 1) - 1


print("=== 1. Mouvement de cote matin -> départ (toute la période) ===")
for fam in ["PLAT", "TROT"]:
    f = d[d.fam == fam]
    b = pd.cut(f.drift, [-1, -0.4, -0.2, -0.05, 0.05, 0.2, 0.4, 1, 100])
    t = f.groupby(b, observed=True).apply(lambda x: pd.Series({
        "n": len(x), "gagne": x.win.mean(), "attendu_matin": x.p_cote_reference.mean(),
        "ratio": x.win.mean() / x.p_cote_reference.mean(), "rendement": roi(x)}), include_groups=False)
    print(fam); print(t.round(3).to_string())

print("\n=== 2. Stratégie réaliste du matin : choisir avec la cote du matin, payé à la cote finale (test) ===")
for fam in ["PLAT", "TROT"]:
    te = d[(d.fam == fam) & (d.date >= CUT)]
    p = te.p_cote_reference ** 1.11
    te = te.assign(pm=p / p.groupby(te.race).transform("sum"))
    for lo, hi in [(1, 3), (1, 5), (3, 8)]:
        sel = te[(te.cote_reference > lo) & (te.cote_reference <= hi)]
        fav = sel.loc[sel.groupby("race").pm.idxmax()] if len(sel) else sel
        print(f"{fam} favori du matin à cote {lo}-{hi} : {len(fav)} paris, gagne {fav.win.mean():.1%}, rendement {roi(fav):+.1%}")
    # filter: favourite of morning whose odds do not drift up > 25% (known only just before start)
    fav = te.loc[te.groupby("race").pm.idxmax()]
    keep = fav[fav.drift <= 0.25]
    print(f"{fam} favori du matin, joué seulement si sa cote ne monte pas de plus de 25 % : {len(keep)} paris, rendement {roi(keep):+.1%} (tous : {roi(fav):+.1%})")
    keep2 = fav[fav.drift <= -0.10]
    print(f"{fam} favori du matin dont la cote BAISSE d'au moins 10 % : {len(keep2)} paris, gagne {keep2.win.mean():.1%}, rendement {roi(keep2):+.1%}")

print("\n=== 3. Placé : Monte Carlo normal contre Harville (échantillon test) ===")
rng = np.random.default_rng(0)
for fam in ["PLAT", "TROT"]:
    te = d[(d.fam == fam) & (d.date >= CUT)]
    races = rng.choice(te.race.unique(), size=min(600, te.race.nunique()), replace=False)
    llh, llm, calib = [], [], []
    for r in races:
        g = te[te.race == r]
        k = len(g)
        if k < 5:
            continue
        p = g.p_cote_direct.values ** 1.11
        p = p / p.sum()
        npl = 3 if k >= 8 else 2
        placed = (g.place_arrivee.fillna(99).values <= npl)
        rm = simuler(p, n=8000, bruit="normal")["place"]
        rh = simuler(p, n=8000, bruit="gumbel")["place"]
        llm.append(-np.mean(np.log(np.where(placed, rm, 1 - rm).clip(1e-4))))
        llh.append(-np.mean(np.log(np.where(placed, rh, 1 - rh).clip(1e-4))))
    print(f"{fam} ({len(llm)} courses) : logloss placé Harville {np.mean(llh):.4f} | Monte Carlo normal {np.mean(llm):.4f}")
