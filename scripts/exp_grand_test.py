import sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
sys.path.insert(0, "/home/claude/big")

CUT = "2026-11-25"
d = pd.read_pickle("./d.pkl")
d = d[d.fam.isin(["PLAT", "TROT"])].copy()
d["has_ref"] = d.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())
d = d[d.has_ref].copy()
d["lp"] = np.log(d.p_cote_direct)
d["lpr"] = np.log(d.p_cote_reference)
d["drift_l"] = np.log(d.cote_direct / d.cote_reference)
d["is_plat"] = (d.fam == "PLAT").astype(int)
d["dist"] = d.distance
d["mkt_rank"] = d.groupby("race").cote_direct.rank()
d["ref_rank"] = d.groupby("race").cote_reference.rank()

BASE = ["form_decay", "reg", "last_top3", "last_win", "form_long", "car_win", "car_place", "rel_gains", "age_rel",
        "jock_rate", "ent_rate", "n_mus", "draw_rel", "rel_weight", "n", "is_plat", "dist", "age"]
SETS = {
    "matin": BASE + ["lpr", "ref_rank"],
    "depart": BASE + ["lpr", "ref_rank", "lp", "mkt_rank", "drift_l"],
}


def features(df, cols):
    X = df[cols].astype(float)
    num = [c for c in cols if c not in ("n", "is_plat", "dist", "age")]
    rel = X[num] - X[num].groupby(df.race.values).transform("mean")
    rel.columns = [c + "_r" for c in num]
    return pd.concat([X, rel], axis=1)


tr, te = d[d.date < CUT].copy(), d[d.date >= CUT].copy()
print(f"Apprentissage : {tr.race.nunique()} courses ({tr.date.min()} -> {tr.date.max()}) | Test dernière semaine : {te.race.nunique()} courses ({te.date.min()} -> {te.date.max()})")


def norm(df, s):
    s = pd.Series(np.clip(s, 1e-9, None), index=df.index)
    return s / s.groupby(df.race).transform("sum")


def scores(df, p, label):
    t = df.assign(p=np.asarray(p))
    top = t.loc[t.groupby("race").p.idxmax()]
    npl = np.where(top.n >= 8, 3, 2)
    placed = (top.place_arrivee.fillna(99).values <= npl)
    ll = -np.log(t.loc[t.win == 1, "p"].clip(1e-9)).sum() / t.race.nunique()
    gain = ((top.win * top.cote_direct).sum() - len(top)) / len(top)
    return dict(methode=label, courses=len(top), gagnants=f"{top.win.mean():.1%}", places=f"{placed.mean():.1%}",
                rendement_1er_choix=f"{gain:+.1%}", logloss=round(ll, 4))


res = []
# baselines
for nm, col, a in [("Cote du matin (corrigée)", "p_cote_reference", 1.11), ("Cote au départ (corrigée) = méthode actuelle", "p_cote_direct", 1.11)]:
    for lab, df in [("apprentissage", tr), ("derniere_semaine", te)]:
        res.append(dict(jeu=lab, **scores(df, norm(df, df[col] ** a), nm)))

models = {}
for setname, cols in SETS.items():
    Xtr, Xte = features(tr, cols), features(te, cols)
    # (1) high-capacity boosting: tries to fit the 2 years as well as possible
    for depth, it, lab in [(None, 2000, "très complexe (vise 100 % sur l'apprentissage)"), (6, 300, "régularisé")]:
        gb = HistGradientBoostingClassifier(max_iter=it, max_depth=depth, max_leaf_nodes=255 if depth is None else 31,
                                            learning_rate=0.1, min_samples_leaf=1 if depth is None else 200,
                                            l2_regularization=0.0 if depth is None else 1.0, early_stopping=False, random_state=0)
        gb.fit(Xtr, tr.win)
        models[(setname, lab)] = gb
        for jl, df, X in [("apprentissage", tr, Xtr), ("derniere_semaine", te, Xte)]:
            res.append(dict(jeu=jl, **scores(df, norm(df, gb.predict_proba(X)[:, 1]), f"Arbres {lab} [{setname}]")))
    # (2) pure memorisation 1-NN
    mu, sd = Xtr.mean(), Xtr.std() + 1e-9
    Ztr = ((Xtr - mu) / sd).fillna(0).values
    Zte = ((Xte - mu) / sd).fillna(0).values
    knn = KNeighborsClassifier(n_neighbors=1).fit(Ztr, tr.win.values)
    for jl, df, Z in [("apprentissage", tr, Ztr), ("derniere_semaine", te, Zte)]:
        pr = knn.predict_proba(Z)[:, 1] + 1e-3 * df.p_cote_direct.values
        res.append(dict(jeu=jl, **scores(df, norm(df, pr), f"Mémorisation 1 voisin [{setname}]")))

out = pd.DataFrame(res)
pd.set_option("display.width", 250)
print(out.sort_values(["jeu", "methode"]).to_string(index=False))
out.to_csv("./grand_test.csv", index=False)
import pickle
pickle.dump(models, open("./models.pkl", "wb"))
tr.to_pickle("./tr.pkl"); te.to_pickle("./te.pkl")
