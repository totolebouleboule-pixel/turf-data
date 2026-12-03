import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
exec(open("scripts/exp_grand_test.py").read().split("tr, te = d[")[0])  # reuse data prep & features()

d = d.sort_values("date")
weeks = pd.date_range("2026-09-08", "2026-12-02", freq="7D").strftime("%Y-%m-%d").tolist()
rows = []
for s, e in zip(weeks[:-1], weeks[1:]):
    tr = d[d.date < s]; te = d[(d.date >= s) & (d.date < e)]
    if te.race.nunique() < 50:
        continue
    for setname in ["matin", "depart"]:
        cols = SETS[setname]
        gb = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.1, min_samples_leaf=200,
                                            l2_regularization=1.0, random_state=0).fit(features(tr, cols), tr.win)
        p = gb.predict_proba(features(te, cols))[:, 1]
        t = te.assign(p=p)
        t["p"] = t.p / t.groupby("race").p.transform("sum")
        top = t.loc[t.groupby("race").p.idxmax()]
        ref = "p_cote_reference" if setname == "matin" else "p_cote_direct"
        topm = t.loc[t.groupby("race")[ref].idxmax()]
        ll = -np.log(t.loc[t.win == 1, "p"].clip(1e-9)).sum() / t.race.nunique()
        llm = -np.log((t.loc[t.win == 1, ref]).clip(1e-9)).sum() / t.race.nunique()
        # value bets: model p * odds paid > 1.2, odds <= 20
        odds = t.cote_direct
        vb = t[(t.p * (t.cote_reference if setname == "matin" else t.cote_direct) > 1.2) & (odds <= 20)]
        rows.append(dict(semaine=s, info=setname, courses=te.race.nunique(),
                         gagnants_modele=top.win.mean(), gagnants_cote=topm.win.mean(),
                         logloss_modele=ll, logloss_cote=llm,
                         paris_valeur=len(vb), gains_valeur=(vb.win * vb.cote_direct).sum() - len(vb)))
o = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(o.round(3).to_string(index=False))
for setname in ["matin", "depart"]:
    x = o[o["info"] == setname]
    print(f"\n[{setname}] 12 semaines : gagnants modèle {np.average(x.gagnants_modele, weights=x.courses):.1%} vs cote {np.average(x.gagnants_cote, weights=x.courses):.1%} | "
          f"logloss modèle {np.average(x.logloss_modele, weights=x.courses):.4f} vs cote {np.average(x.logloss_cote, weights=x.courses):.4f} | "
          f"semaines où le modèle bat la cote (logloss) : {(x.logloss_modele < x.logloss_cote).sum()}/{len(x)} | "
          f"paris valeur : {x.paris_valeur.sum()} paris, gain {x.gains_valeur.sum():+.1f} unités ({x.gains_valeur.sum() / max(x.paris_valeur.sum(), 1):+.1%})")
o.to_csv("./glissant.csv", index=False)

# schémas directeurs : importance des variables du modèle « matin » sur toute la période
tr = d[d.date < "2026-11-25"]; te = d[d.date >= "2026-11-25"]
cols = SETS["matin"]
gb = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.1, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
Xtr = features(tr, cols); gb.fit(Xtr, tr.win)
samp = tr.sample(60000, random_state=0)
imp = permutation_importance(gb, features(samp, cols), samp.win, scoring="neg_log_loss", n_repeats=3, random_state=0)
s = pd.Series(imp.importances_mean, index=Xtr.columns).sort_values(ascending=False)
print("\nSchémas directeurs (importance, modèle du matin) :")
print(s.head(15).round(5).to_string())
