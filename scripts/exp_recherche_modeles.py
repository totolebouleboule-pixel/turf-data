import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

d = pd.read_pickle("./d.pkl")
d = d[d.fam.isin(["PLAT", "TROT"])].copy()
d = d[d.groupby("race").cote_reference.transform(lambda x: (x.notna() & (x > 1)).all())].copy()

# ---------- nouvelles variables : historique de chaque cheval dans la base (strictement avant la course) ----------
d["dt"] = pd.to_datetime(d.date)
d["horse"] = d.nom + "_" + (d.dt.dt.year - d.age).astype(str)  # nom + année de naissance
d = d.sort_values(["horse", "dt"])
g = d.groupby("horse")
d["prev_cote"] = g.cote_direct.shift(1)
d["prev_place"] = g.place_arrivee.shift(1).fillna(15)
d["prev_win"] = g.win.shift(1)
d["prev_p"] = g.p_cote_direct.shift(1)
d["prev_dist"] = g.distance.shift(1)
d["prev_hippo"] = g.hippodrome.shift(1)
d["prev_jockey"] = g.jockey.shift(1)
d["prev_n"] = g.n.shift(1)
d["jours_repos"] = (d.dt - g.dt.shift(1)).dt.days
d["delta_dist"] = d.distance - d.prev_dist
d["meme_hippo"] = (d.hippodrome == d.prev_hippo).astype(float)
d["chg_jockey"] = (d.jockey != d.prev_jockey).astype(float)
# performance relative à la cote lors des courses précédentes (le cheval bat-il sa cote ?)
d["surperf"] = d.win - d.p_cote_direct
d["surperf_cum"] = g.surperf.transform(lambda s: s.shift(1).expanding().mean())
d["nb_courses_base"] = g.cumcount()
d["prev2_place"] = g.place_arrivee.shift(2).fillna(15)
d["prev_drift"] = g.apply(lambda x: np.log(x.cote_direct / x.cote_reference).shift(1), include_groups=False).reset_index(level=0, drop=True)
# même jockey + entraîneur
d["duo"] = d.jockey + "|" + d.entraineur
d = d.sort_values("dt")
for key, nm in [("duo", "duo_rate"), ("hippodrome", "hippo_fav_rate")]:
    day = d.groupby([key, "date"]).agg(w=("win", "sum"), s=("win", "size")).reset_index().sort_values([key, "date"])
    day["cw"] = day.groupby(key).w.cumsum() - day.w
    day["cs"] = day.groupby(key).s.cumsum() - day.s
    d = d.merge(day[[key, "date", "cw", "cs"]], on=[key, "date"], how="left")
    d[nm] = (d.cw + 1) / (d.cs + 10)
    d = d.drop(columns=["cw", "cs"])
d = d.sort_values(["race", "num"]).reset_index(drop=True)
d["lp"] = np.log(d.p_cote_direct)
d["lpr"] = np.log(d.p_cote_reference)
d["drift_l"] = np.log(d.cote_direct / d.cote_reference)
d["mkt_rank"] = d.groupby("race").cote_direct.rank()
d["ref_rank"] = d.groupby("race").cote_reference.rank()
d["is_plat"] = (d.fam == "PLAT").astype(int)
d["lprev_p"] = np.log(d.prev_p)
d.to_pickle("./d_plus.pkl")

BASE = ["form_decay", "reg", "last_top3", "last_win", "form_long", "car_win", "car_place", "rel_gains", "age_rel",
        "jock_rate", "ent_rate", "n_mus", "draw_rel", "rel_weight", "n", "is_plat", "distance", "age"]
NEW = ["lprev_p", "prev_place", "prev2_place", "jours_repos", "delta_dist", "meme_hippo", "chg_jockey", "surperf_cum",
       "nb_courses_base", "duo_rate", "prev_drift"]
MATIN = ["lpr", "ref_rank"]
DEPART = ["lp", "mkt_rank", "drift_l"]


def feats(df, cols):
    X = df[cols].astype(float)
    num = [c for c in cols if c not in ("n", "is_plat", "distance", "age")]
    rel = X[num] - X[num].groupby(df.race.values).transform("mean")
    rel.columns = [c + "_r" for c in num]
    return pd.concat([X, rel], axis=1)


VAL = ("2026-11-04", "2026-11-25")
TEST = ("2026-11-25", "2026-12-02")
tr = d[d.date < VAL[0]]; va = d[(d.date >= VAL[0]) & (d.date < VAL[1])]
trall = d[d.date < TEST[0]]; te = d[(d.date >= TEST[0]) & (d.date < TEST[1])]


def evalp(df, p):
    t = df.assign(p=np.clip(np.asarray(p), 1e-9, None))
    t["p"] = t.p / t.groupby("race").p.transform("sum")
    top = t.loc[t.groupby("race").p.idxmax()]
    npl = np.where(top.n >= 8, 3, 2)
    return dict(gagnants=top.win.mean(), places=(top.place_arrivee.fillna(99).values <= npl).mean(),
                logloss=-np.log(t.loc[t.win == 1, "p"]).sum() / t.race.nunique(),
                rendement=((top.win * top.cote_direct).sum() - len(top)) / len(top))


cands = {}
for tag, extra in [("matin", MATIN), ("depart", MATIN + DEPART)]:
    for fs_name, fs in [("base", BASE), ("base+historique cheval", BASE + NEW)]:
        cols = extra + fs
        for mname, mk in [
            ("arbres prudents", lambda: HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05, min_samples_leaf=300, l2_regularization=2.0, random_state=0)),
            ("arbres moyens", lambda: HistGradientBoostingClassifier(max_iter=500, max_depth=8, learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0, random_state=0)),
            ("arbres très complexes", lambda: HistGradientBoostingClassifier(max_iter=1500, max_depth=None, max_leaf_nodes=255, learning_rate=0.1, min_samples_leaf=5, l2_regularization=0.0, early_stopping=False, random_state=0)),
            ("régression logistique", lambda: LogisticRegression(C=0.1, max_iter=2000)),
        ]:
            cands[f"[{tag}] {fs_name} — {mname}"] = (cols, mk)

rows = []
for name, (cols, mk) in cands.items():
    Xtr = feats(tr, cols); Xva = feats(va, cols)
    if "logistique" in name:
        mu, sd = Xtr.mean(), Xtr.std() + 1e-9
        f = lambda X: ((X - mu) / sd).fillna(0)
        m = mk().fit(f(Xtr), tr.win); pv = m.predict_proba(f(Xva))[:, 1]
    else:
        m = mk().fit(Xtr, tr.win); pv = m.predict_proba(Xva)[:, 1]
    rv = evalp(va, pv)
    # refit on all data before last week, evaluate on last week
    Xall = feats(trall, cols); Xte = feats(te, cols)
    if "logistique" in name:
        mu, sd = Xall.mean(), Xall.std() + 1e-9
        f = lambda X: ((X - mu) / sd).fillna(0)
        m = mk().fit(f(Xall), trall.win); pt = m.predict_proba(f(Xte))[:, 1]; ptr = m.predict_proba(f(Xall))[:, 1]
    else:
        m = mk().fit(Xall, trall.win); pt = m.predict_proba(Xte)[:, 1]; ptr = m.predict_proba(Xall)[:, 1]
    rt = evalp(te, pt); ra = evalp(trall, ptr)
    rows.append(dict(modele=name, appris_gagnants=ra["gagnants"], val_gagnants=rv["gagnants"], val_logloss=rv["logloss"],
                     semaine_gagnants=rt["gagnants"], semaine_places=rt["places"], semaine_logloss=rt["logloss"], semaine_rendement=rt["rendement"]))
    print(rows[-1], flush=True)

for nm, col in [("[matin] cote du matin seule", "p_cote_reference"), ("[depart] cote au départ seule", "p_cote_direct")]:
    rv, rt = evalp(va, va[col] ** 1.11), evalp(te, te[col] ** 1.11)
    rows.append(dict(modele=nm, appris_gagnants=evalp(trall, trall[col]**1.11)["gagnants"], val_gagnants=rv["gagnants"], val_logloss=rv["logloss"],
                     semaine_gagnants=rt["gagnants"], semaine_places=rt["places"], semaine_logloss=rt["logloss"], semaine_rendement=rt["rendement"]))
o = pd.DataFrame(rows).sort_values("val_logloss")
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 70)
print(o.round(3).to_string(index=False))
o.to_csv("./recherche.csv", index=False)
print("courses : validation", va.race.nunique(), "| dernière semaine", te.race.nunique())
