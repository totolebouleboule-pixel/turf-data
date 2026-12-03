"""Apprentissage du modèle composite EXPÉRIMENTAL (03/12/2026).

Deux versions :
  - « honnête » : garde les pistes qui ont fonctionné sur A seulement (|z| >= 2 sur déc. 2024 -> mai 2026),
    apprend sur A, puis est jugée sur B (juin -> déc. 2026), jamais utilisée pour choisir.
  - « triche complète » : garde les pistes qui ont fonctionné sur toutes les données (|z| >= 2),
    apprend sur tout. Ses résultats sur A et B sont flatteurs par construction : seules les courses
    futures pourront la juger (suivi dans journal/composite_suivi.csv).
Sorties : config/modele_composite.json, config/composite_elo.csv.gz, journal/tests/modele_composite_2026-12-03.csv
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(__file__))
import features as F
import composite as C

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "journal/tests")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
CUT = "2026-06-01"
T0 = time.time()
pd.set_option("display.width", 250)


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
tmp = "/tmp/composite_all.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
d = d.sort_values(["date", "reunion", "course", "num"]).reset_index(drop=True)

# ------------------------------------------------------------- Elo séquentiel (avant chaque course)
ratings, counts = {}, {}
pre = np.full(len(d), 1500.0); prec = np.zeros(len(d))
names = d.nom.values; pos = d.place_arrivee.values.astype(float)
for idx in sorted(d.groupby("race", sort=False).indices.values(), key=lambda ix: ix[0]):
    nm = names[idx]; r = np.array([ratings.get(k, 1500.0) for k in nm]); pre[idx] = r
    prec[idx] = [counts.get(k, 0) for k in nm]
    if len(idx) < 2: continue
    pp = np.where(np.isnan(pos[idx]), 99.0, pos[idx])
    S = ((pp[:, None] < pp[None, :]) + 0.5 * (pp[:, None] == pp[None, :])).sum(1) - 0.5
    E = (1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))).sum(1) - 0.5
    for k, v in zip(nm, r + 64 * (S - E) / (len(idx) - 1)):
        ratings[k] = v; counts[k] = counts.get(k, 0) + 1
d["elo"] = pre; d["elo_n"] = prec
log("Elo calculé")

d = C.enrich(d, EXP)
log("variables calculées")
isA = (d.date < CUT).values; full = d.full.values
rfA = d[full & isA].groupby("race")[["r_Hn", "r_KL", "r_gap"]].first()
st = {"quintiles": {"Hn": rfA.r_Hn.quantile([.2, .4, .6, .8]).tolist(), "KL": rfA.r_KL.quantile([.2, .4, .6, .8]).tolist(),
                    "gap": rfA.r_gap.quantile([.2, .4, .6, .8]).tolist(),
                    "elo_z": d.loc[full & isA & d.elo_known.values, "elo_z"].quantile([.2, .4, .6, .8]).tolist()}}
R = d[full].groupby("race")[["r_" + c for c in C.PROFIL_COLS] + ["date"]].first()
RA = R[R.date < CUT].drop(columns="date").fillna(0)
mu, sd = RA.mean(), RA.std() + 1e-9
km = KMeans(8, n_init=5, random_state=0).fit((RA - mu) / sd)
st["kmeans"] = {"mu": mu.tolist(), "sd": sd.tolist(), "centres": km.cluster_centers_.tolist()}
H = C.masks(d, st)
log(f"{len(H)} hypothèses recalculées")

WIN = d.win.values.astype(float); P = d.p.values; COTE = d.cote_direct.values


def zs(m):
    W = WIN[m].sum(); E = P[m].sum(); V = (P[m] * (1 - P[m])).sum()
    return (W - E) / np.sqrt(V) if V > 0 else 0.0


Z = pd.DataFrame([{"hypothese": k, "nA": int((v & isA).sum()), "zA": zs(v & isA), "zB": zs(v & ~isA), "zAll": zs(v)} for k, v in H.items()])
sel1 = Z[(Z.zA.abs() >= 2) & (Z.nA >= 100)].hypothese.tolist()
sel2 = Z[(Z.zAll.abs() >= 2) & (Z.nA >= 100)].hypothese.tolist()
log(f"Version honnête : {len(sel1)} pistes retenues (|z| >= 2 sur A) ; triche complète : {len(sel2)} (|z| >= 2 sur tout)")

race = pd.factorize(d.race)[0]
rowsA = np.flatnonzero(full & isA); rowsB = np.flatnonzero(full & ~isA); rowsAll = np.flatnonzero(full)


def fit(X, rows, l2=1e-4):
    Xa = X[rows]; r = pd.factorize(race[rows])[0]; yy = WIN[rows]; Rn = r.max() + 1; win = yy == 1

    def f(b):
        u = Xa @ b; mx = np.full(Rn, -np.inf); np.maximum.at(mx, r, u); u = u - mx[r]
        e = np.exp(u); s = np.bincount(r, e, minlength=Rn)
        return (-(u[win] - np.log(s[r[win]])).sum() / Rn + l2 * b @ b,
                -(Xa[win].sum(0) - (e / s[r]) @ Xa) / Rn + 2 * l2 * b)
    b0 = np.zeros(X.shape[1]); b0[:3] = 1.0
    return minimize(f, b0, jac=True, method="L-BFGS-B").x


def score(rows, p, lab, jeu):
    t = d.iloc[rows][["race", "win", "cote_direct", "place_arrivee", "n"]].assign(p=p)
    top = t.loc[t.groupby("race").p.idxmax()]
    g = t.groupby(pd.cut(t.p, [0, .02, .05, .1, .15, .2, .3, .4, .5, .6, 1]), observed=True).agg(n=("win", "size"), w=("win", "mean"), pm=("p", "mean"))
    vb = t[(t.p * t.cote_direct >= 1.2) & (t.cote_direct <= 20)]
    return dict(jeu=jeu, modele=lab, courses=t.race.nunique(), gagnants_1er=round(top.win.mean(), 4),
                rendement_1er=round((top.win * top.cote_direct).mean() - 1, 4),
                logloss=round(-np.log(t.p[t.win == 1].clip(1e-9)).sum() / t.race.nunique(), 4),
                err_calib=round((g.n * (g.w - g.pm).abs()).sum() / g.n.sum(), 4),
                paris_valeur=len(vb), rendement_valeur=round((vb.win * vb.cote_direct).sum() / max(len(vb), 1) - 1, 4))


res = []
X0 = C.design(d, H, []); X1 = C.design(d, H, sel1); X2 = C.design(d, H, sel2)
b0 = fit(X0, rowsA); b1 = fit(X1, rowsA); b2 = fit(X2, rowsAll); b0all = fit(X0, rowsAll)
for rows, jeu in [(rowsA, "A (apprentissage)"), (rowsB, "B (6 derniers mois)")]:
    res.append(score(rows, P[rows], "Marché (cote au départ corrigée)", jeu))
    res.append(score(rows, C.predict(X0[rows], race[rows], b0), "Équation du départ (3 critères)", jeu))
    res.append(score(rows, C.predict(X1[rows], race[rows], b1), f"Composite honnête ({len(sel1)} pistes choisies sur A)", jeu))
    res.append(score(rows, C.predict(X2[rows], race[rows], b2), f"Composite triche ({len(sel2)} pistes, appris sur tout)", jeu))
o = pd.DataFrame(res)
print(o.to_string(index=False))
o.to_csv(os.path.join(OUT, "modele_composite_2026-12-03.csv"), index=False)
Z.assign(honnete=Z.hypothese.isin(sel1), triche=Z.hypothese.isin(sel2)).to_csv(os.path.join(OUT, "modele_composite_pistes_2026-12-03.csv"), index=False)

# validation mois par mois de la version honnête sur B (pistes figées, coefficients ré-appris chaque mois)
mois = sorted(d.loc[rowsB, "date"].str[:7].unique())
mm = []
for m in mois:
    tr = np.flatnonzero(full & (d.date < m + "-01").values); te = np.flatnonzero(full & (d.date.str[:7] == m).values)
    p0 = C.predict(X0[te], race[te], fit(X0, tr)); p1 = C.predict(X1[te], race[te], fit(X1, tr))
    y = WIN[te] == 1; nr = len(np.unique(race[te]))
    mm.append(dict(mois=m, courses=nr, ll_equation=-np.log(p0[y]).sum() / nr, ll_composite=-np.log(p1[y]).sum() / nr))
mm = pd.DataFrame(mm); mm["mieux"] = mm.ll_composite < mm.ll_equation
print(mm.round(4).to_string(index=False))
print(f"Composite honnête meilleur que l'équation : {mm.mieux.sum()} mois sur {len(mm)}")

cols1 = C.BASE + sel1; cols2 = C.BASE + sel2
json.dump({"statut": "EXPÉRIMENTAL, non validé : à afficher à côté de l'équation officielle, jamais à sa place. "
                     "La version « triche » ne peut être jugée que sur des courses postérieures au 01/12/2026.",
           "date_base": d.date.max(), "etat": st,
           "honnete": {"criteres": sel1, "coefficients": dict(zip(cols1, np.round(b1, 4).tolist())),
                       "test_B": o[(o.jeu.str.startswith("B")) & o.modele.str.startswith("Composite honnête")].iloc[0].to_dict()},
           "triche": {"criteres": sel2, "coefficients": dict(zip(cols2, np.round(b2, 4).tolist()))},
           "equation_base_toutes_donnees": dict(zip(C.BASE, np.round(b0all, 4).tolist()))},
          open(os.path.join(ROOT, "config/modele_composite.json"), "w"), ensure_ascii=False, indent=1)
pd.DataFrame({"nom": list(ratings), "elo": np.round(list(ratings.values()), 1), "n": [counts[k] for k in ratings]}).to_csv(
    os.path.join(ROOT, "config/composite_elo.csv.gz"), index=False)
print("\nCoefficients de la version triche (pistes) :")
print(pd.Series(b2[len(C.BASE):], index=sel2).round(3).sort_values().to_string())
log("terminé")
