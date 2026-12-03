"""Hypothèse nulle pour la recherche massive de règles (03/12/2026) : combien de règles seraient positives sur A et B si aucun avantage n existait ? Simule les gagnants selon les probabilités du marché. Usage : python scripts/exploration_hypothese_nulle.py"""
import runpy, numpy as np, pandas as pd, sys
sys.argv=["x"]
# réutilise les objets du script (données, règles) sans réimprimer : exécution puis simulation
ns = runpy.run_path("scripts/exploration_integration.py", run_name="not_main")
m, Rr, shape, isA = ns["m"], ns["Rr"], ns["shape"], ns["isA"]
flat = np.ravel_multi_index(ns["codes"], shape)
rng = np.random.default_rng(1)
race = pd.factorize(m.race)[0]
P = m.p.values; C = m.cote_direct.values
# hypothèse nulle « aucun avantage » : chaque course a un gagnant tiré selon les probabilités du marché
order = np.argsort(race, kind="stable"); starts = np.r_[0, np.flatnonzero(np.diff(race[order])) + 1]
counts = []
for rep in range(12):
    u = rng.random(race.max() + 1)
    cp = pd.Series(P[order]).groupby(race[order]).cumsum().values
    win = np.zeros(len(m)); 
    # gagnant = premier cheval dont la probabilité cumulée dépasse u
    ok = cp >= u[race[order]]
    first = pd.Series(ok).groupby(race[order]).idxmax().values
    win[order[first]] = 1
    ret = win * C
    SA = np.bincount(flat[isA], ret[isA], np.prod(shape)).reshape(shape)
    SB = np.bincount(flat[~isA], ret[~isA], np.prod(shape)).reshape(shape)
    ra = np.array([SA[s].sum() for s in Rr.regle]) / Rr.nA.values - 1
    rb = np.array([SB[s].sum() for s in Rr.regle]) / Rr.nB.values - 1
    counts.append(((ra > 0) & (rb > 0)).sum())
print("Hypothèse nulle (aucun avantage, mêmes règles, mêmes cotes) : règles positives sur A et B =", counts, "moyenne", np.mean(counts))
# piste « courses étrangères : le pot du PMU s'écarte du marché local »
for et in [1, 0]:
    x = m[m.etranger == et]
    b = pd.cut(x.drift, [-1, -.4, -.2, -.05, .05, .2, .5, 1, 100])
    t = x.groupby([b, x.date < "2026-06-01"], observed=True).apply(lambda g: pd.Series({"n": len(g), "ratio": g.win.sum() / g.p.sum(), "roi": (g.win * g.cote_direct).sum() / len(g) - 1}), include_groups=False).unstack()
    t.columns = [f"{a}_{'A' if b else 'B'}" for a, b in t.columns]
    print("\nCourses", "étrangères" if et else "françaises", ": réel / attendu et rendement selon le mouvement de cote (A puis B)")
    print(t[["n_A", "ratio_A", "roi_A", "n_B", "ratio_B", "roi_B"]].round(3).to_string())
