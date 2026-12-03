import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
exec(open("scripts/exp_grand_test.py").read().split("tr, te = d[")[0])
months = pd.date_range("2025-12-01", "2026-12-02", freq="MS").strftime("%Y-%m-%d").tolist() + ["2026-12-02"]
allv = []
for s, e in zip(months[:-1], months[1:]):
    tr = d[d.date < s]; te = d[(d.date >= s) & (d.date < e)]
    cols = SETS["depart"]
    gb = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.1, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(features(tr, cols), tr.win)
    t = te.assign(p=gb.predict_proba(features(te, cols))[:, 1]); t["p"] = t.p / t.groupby("race").p.transform("sum")
    t["mois"] = s[:7]; allv.append(t)
t = pd.concat(allv)
def roi(x): return (x.win * x.cote_direct).sum() / max(len(x), 1) - 1
print("Test mois par mois sur 12 mois (modèle ré-entraîné chaque mois, jamais sur le mois testé) :", t.race.nunique(), "courses")
for thr in [1.1, 1.2, 1.3, 1.5]:
    for cmax in [10, 20]:
        vb = t[(t.p * t.cote_direct > thr) & (t.cote_direct <= cmax)]
        bym = vb.groupby("mois").apply(lambda x: roi(x), include_groups=False)
        print(f"seuil {thr} cote<= {cmax}: {len(vb)} paris, gagne {vb.win.mean():.1%}, rendement {roi(vb):+.1%} | mois positifs {(bym > 0).sum()}/{len(bym)} | sans le meilleur gain : {((vb.win*vb.cote_direct).sum() - (vb.win*vb.cote_direct).max() - len(vb))/len(vb):+.1%}")
vb = t[(t.p * t.cote_direct > 1.2) & (t.cote_direct <= 20)]
print(vb.groupby("mois").apply(lambda x: pd.Series({"paris": len(x), "rendement": roi(x)}), include_groups=False).round(3).to_string())
print("par discipline :", vb.groupby("fam").apply(lambda x: f"{len(x)} paris {roi(x):+.1%}", include_groups=False).to_dict())
print("par tranche de cote :", vb.groupby(pd.cut(vb.cote_direct,[1,3,6,10,20]), observed=True).apply(lambda x: f"{len(x)} paris {roi(x):+.1%}", include_groups=False).to_dict())
t.to_pickle("annee_preds.pkl")
