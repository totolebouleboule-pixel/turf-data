import os
import numpy as np
import pandas as pd
import sys; sys.path.insert(0, os.path.dirname(__file__))
from features import load
from monte_carlo import simuler

d = load(os.environ.get("TURF_CSV", "data/historique_pmu.csv"))
d = d[d.discipline.isin(["PLAT", "ATTELE", "MONTE"]) & d.p_cote_direct.notna()].copy()
d["fam"] = np.where(d.discipline == "PLAT", "PLAT", "TROT")


def harville_pair(p, lam=1.0):
    k = len(p)
    q = p ** lam
    m = np.zeros((k, k))
    for i in range(k):
        den = q.sum() - q[i]
        for j in range(k):
            if i != j:
                m[i, j] = p[i] * q[j] / den
    return m + m.T  # unordered


out = []
for race, g in d.groupby("race"):
    if (g.place_arrivee == 1).sum() != 1 or (g.place_arrivee == 2).sum() != 1 or len(g) < 5:
        continue
    p = g.p_cote_direct.values ** 1.1
    p = p / p.sum()
    i1 = np.where(g.place_arrivee.values == 1)[0][0]
    i2 = np.where(g.place_arrivee.values == 2)[0][0]
    a, b = min(i1, i2), max(i1, i2)
    h = harville_pair(p)
    hd = harville_pair(p, 0.75)
    r = simuler(p, n=20000, bruit="normal")
    mc = r["couple_gagnant"]
    k = len(p)
    nbp = 3 if k >= 8 else 2
    placed = (g.place_arrivee.values <= nbp) & (g.place_arrivee.notna().values)
    # Harville place prob (top3) approx via gumbel MC = Plackett-Luce
    rg = simuler(p, n=20000, bruit="gumbel")
    out.append(dict(fam=g.fam.iloc[0],
                    ll_h=-np.log(h[a, b]), ll_hd=-np.log(hd[a, b]), ll_mc=-np.log(max(mc[a, b], 1e-5)),
                    ll_pl_mc=-np.mean(np.log(np.where(placed, r["place"], 1 - r["place"]).clip(1e-5))),
                    ll_pl_h=-np.mean(np.log(np.where(placed, rg["place"], 1 - rg["place"]).clip(1e-5)))))
o = pd.DataFrame(out)
print(o.groupby("fam").agg(courses=("ll_h", "size"),
                           couple_Harville=("ll_h", "mean"), couple_Harville_escompte=("ll_hd", "mean"),
                           couple_MonteCarlo_normal=("ll_mc", "mean"),
                           place_Harville=("ll_pl_h", "mean"), place_MonteCarlo_normal=("ll_pl_mc", "mean")).round(4).T)
print("(plus petit = meilleur)")
