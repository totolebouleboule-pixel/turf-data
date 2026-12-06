"""Recalibration hebdomadaire (dimanche) : mesure sur la période récente de chaque paramètre de config/reglages.json.

Données : data/*.csv.gz + data/quotidien/*.csv (dédoublonnées par date, réunion, course, numéro), partants seulement.
Découpage : test = 6 derniers mois (30 % les plus récents si moins d'un an), apprentissage = tout ce qui précède.
Pour chaque paramètre : valeur actuelle contre valeur ré-apprise sur l'apprentissage, jugées sur le test.
Met aussi à jour config/jockeys_12mois.csv et config/entraineurs_12mois.csv (12 mois glissants).
Usage : python scripts/recalibration_hebdo.py [--ecrire-tables]   (résultats : journal/tests/recalibration_hebdo_AAAA-MM-JJ.json)
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, os.path.dirname(__file__))
import features as F
import equation_depart_v2 as EQ2

ROOT = os.path.join(os.path.dirname(__file__), "..")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
MULT = REG["marche"]["multiplicateur_mouvement_cote_vs_proba_matin"]
LAM = REG["couple"]["lambda_harville"]
R = {}

fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
n_brut = len(raw)
raw = raw.drop_duplicates(["date", "reunion", "course", "num"], keep="last")
tmp = "/tmp/recal_hebdo.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
dmin, dmax = d.date.min(), d.date.max()
span = (pd.Timestamp(dmax) - pd.Timestamp(dmin)).days
if span >= 365:
    CUT = str((pd.Timestamp(dmax) - pd.DateOffset(months=6)).date())
else:
    ds = sorted(d.date.unique()); CUT = ds[int(len(ds) * 0.7)]
R["donnees"] = dict(lignes_brutes=n_brut, lignes_uniques=len(raw), partants_avec_arrivee=len(d), courses=d.race.nunique(),
                    du=dmin, au=dmax, coupure_test=CUT,
                    courses_par_famille=d.drop_duplicates("race").fam.value_counts().to_dict(),
                    courses_test=d[d.date >= CUT].race.nunique())
print(json.dumps(R["donnees"], ensure_ascii=False))

# ---------------------------------------------------------------- tables jockeys / entraîneurs 12 mois
debut12 = str((pd.Timestamp(dmax) - pd.DateOffset(months=12)).date())
w12 = d[d.date > debut12]
for who, fn in [("jockey", "jockeys"), ("entraineur", "entraineurs")]:
    t = w12.groupby([who, "fam"]).agg(courses=("win", "size"), victoires=("win", "sum"), places=("top3", "sum")).reset_index()
    t = t[t.courses >= 20]
    t["taux_victoire_lisse"] = ((t.victoires + 1) / (t.courses + 10)).round(4)
    t["taux_place"] = (t.places / t.courses).round(4)
    t = t.sort_values("taux_victoire_lisse", ascending=False)
    R[f"table_{fn}"] = dict(lignes=len(t), fenetre=f"{debut12} -> {dmax}")
    if "--ecrire-tables" in sys.argv:
        t.to_csv(os.path.join(ROOT, f"config/{fn}_12mois.csv"), index=False)

# ---------------------------------------------------------------- outils
ok = (d.cote_direct > 1).groupby(d.race).transform("all") & (d.cote_reference > 1).groupby(d.race).transform("all")
c = d[ok.values & (d.n >= 3)].sort_values(["date", "race", "num"]).reset_index(drop=True)
c["test"] = c.date >= CUT


def sm(u, r):
    u = u - pd.Series(u).groupby(r).transform("max").values
    e = np.exp(u); return e / pd.Series(e).groupby(r).transform("sum").values


def ll(p, y, r):
    return -np.log(np.clip(p[y == 1], 1e-12, 1)).sum() / len(np.unique(r))


def fit_cl(X, r, y, x0=None, l2=1e-4):
    k = X.shape[1]
    def f(b):
        u = X @ b; u = u - pd.Series(u).groupby(r).transform("max").values
        e = np.exp(u); s = pd.Series(e).groupby(r).transform("sum").values
        p = e / s
        nll = -(np.log(p[y == 1])).sum() + l2 * (b ** 2).sum()
        g = -(X[y == 1].sum(0)) + (p[:, None] * X).sum(0) + 2 * l2 * b
        return nll, g
    return minimize(f, np.zeros(k) if x0 is None else x0, jac=True, method="L-BFGS-B").x


def top_rate(p, df):
    t = df.assign(p=p); return t.loc[t.groupby("race").p.idxmax()].win.mean()

# ---------------------------------------------------------------- 1. exposant biais favori-outsider
R["exposant"] = {}
for fam in ["PLAT", "TROT", "OBSTACLE"]:
    g = c[c.fam == fam]; tr, te = g[~g.test], g[g.test]
    lpt, lpe = np.log(1 / tr.cote_direct.values), np.log(1 / te.cote_direct.values)
    a = minimize_scalar(lambda a: ll(sm(a * lpt, tr.race.values), tr.win.values, tr.race.values), bounds=(0.6, 1.6), method="bounded").x
    a_te = minimize_scalar(lambda a: ll(sm(a * lpe, te.race.values), te.win.values, te.race.values), bounds=(0.6, 1.6), method="bounded").x
    R["exposant"][fam] = dict(courses_test=te.race.nunique(), actuel=EXP[fam], appris=round(a, 3), optimum_sur_test=round(a_te, 3),
                              ll_test_actuel=round(ll(sm(EXP[fam] * lpe, te.race.values), te.win.values, te.race.values), 5),
                              ll_test_appris=round(ll(sm(a * lpe, te.race.values), te.win.values, te.race.values), 5),
                              ll_test_brut=round(ll(sm(lpe, te.race.values), te.win.values, te.race.values), 5))
print("exposant", R["exposant"])

a_vec = c.fam.map(EXP).values
for col, nm in [("cote_reference", "p_matin"), ("cote_direct", "p_depart")]:
    w = (1 / c[col].values) ** a_vec
    c[nm] = w / pd.Series(w).groupby(c.race.values).transform("sum").values

# ---------------------------------------------------------------- 2. Harville lambda (2e place)
rows = []
for race, g in c.groupby("race", sort=False):
    if (g.place_arrivee == 1).sum() != 1 or (g.place_arrivee == 2).sum() != 1:
        continue
    rest = g[g.place_arrivee != 1]
    rows.append((rest.p_depart.values, (rest.place_arrivee == 2).values, g.fam.iloc[0], g.test.iloc[0]))


def ll2(lam, sel):
    s = 0.0
    for p, y, *_ in sel:
        q = p ** lam; s -= np.log(q[y][0] / q.sum())
    return s / len(sel)


R["lambda_harville"] = {}
for fam in ["PLAT", "TROT", "OBSTACLE"]:
    tr = [x for x in rows if x[2] == fam and not x[3]]; te = [x for x in rows if x[2] == fam and x[3]]
    lam = minimize_scalar(lambda l: ll2(l, tr), bounds=(0.3, 1.5), method="bounded").x
    R["lambda_harville"][fam] = dict(courses_test=len(te), actuel=LAM[fam], appris=round(lam, 3),
                                     ll_test_actuel=round(ll2(LAM[fam], te), 5), ll_test_appris=round(ll2(lam, te), 5),
                                     ll_test_harville_1=round(ll2(1.0, te), 5))
print("lambda", R["lambda_harville"])

# ---------------------------------------------------------------- 3. mouvement de cote (matin -> départ)
bins = [-np.inf, -0.4, -0.2, -0.05, 0.05, 0.2, 0.4, 1, np.inf]
noms = ["baisse_plus_40pct", "baisse_20_40pct", "baisse_5_20pct", "stable_5pct", "hausse_5_20pct", "hausse_20_40pct", "hausse_40_100pct", "hausse_plus_100pct"]
c["bucket"] = pd.cut(c.drift, bins, labels=noms).astype(str)
D = np.column_stack([(c.bucket == n).values.astype(float) for n in noms if n != "stable_5pct"])
off = np.log(c.p_matin.values)
cur = np.log(np.array([MULT[n] for n in c.bucket]))
r_all, y_all = pd.factorize(c.race)[0], c.win.values
trm, tem = ~c.test.values, c.test.values
# offset fixed: fit only bucket coefficients
Xo = np.column_stack([off, D])
def fit_offset(mask):
    X = Xo[mask]; r = r_all[mask]; y = y_all[mask]
    def f(b):
        u = X[:, 0] + X[:, 1:] @ b; u = u - pd.Series(u).groupby(r).transform("max").values
        e = np.exp(u); p = e / pd.Series(e).groupby(r).transform("sum").values
        return -(np.log(p[y == 1])).sum(), -(X[y == 1, 1:].sum(0)) + (p[:, None] * X[:, 1:]).sum(0)
    return minimize(f, np.zeros(D.shape[1]), jac=True, method="L-BFGS-B").x
bm = fit_offset(trm)
new = dict(zip([n for n in noms if n != "stable_5pct"], np.exp(bm).round(2)))
new["stable_5pct"] = 1.0
newv = np.log(np.array([new[n] for n in c.bucket]))
R["mouvement_cote"] = dict(actuel=MULT, appris={n: float(new[n]) for n in noms},
                           ll_test_matin_seul=round(ll(sm(off[tem], r_all[tem]), y_all[tem], r_all[tem]), 5),
                           ll_test_actuel=round(ll(sm(off[tem] + cur[tem], r_all[tem]), y_all[tem], r_all[tem]), 5),
                           ll_test_appris=round(ll(sm(off[tem] + newv[tem], r_all[tem]), y_all[tem], r_all[tem]), 5),
                           ll_test_cote_depart=round(ll(sm(np.log(c.p_depart.values[tem]), r_all[tem]), y_all[tem], r_all[tem]), 5))
print("mouvement", R["mouvement_cote"])

# ---------------------------------------------------------------- 4. équations officielles (départ v2, matin) et critères hors cote
race = pd.factorize(c.race)[0]
X2, n2 = EQ2.design(c, race)
co2 = REG["modele_optimal"]["depart_v2"]["coefficients"]
b2 = np.array([co2[n] for n in n2])
b2n = fit_cl(X2[trm], race[trm], y_all[trm], x0=b2.copy())
p_cur, p_new = sm(X2[tem] @ b2, race[tem]), sm(X2[tem] @ b2n, race[tem])
te = c[tem]
R["depart_v2"] = dict(ll_test_actuel=round(ll(p_cur, y_all[tem], race[tem]), 5), ll_test_reappris=round(ll(p_new, y_all[tem], race[tem]), 5),
                      ll_test_marche=round(ll(sm(np.log(1 / te.cote_direct.values), race[tem]), y_all[tem], race[tem]), 5),
                      gagnants_actuel=round(top_rate(p_cur, te), 4), gagnants_marche=round(top_rate(1 / te.cote_direct.values, te), 4),
                      ecart_max_coef=round(float(np.abs(b2n - b2).max()), 4))
print("depart_v2", R["depart_v2"])

# jockey leak-free (cumul strictement antérieur) pour les critères du matin
for who, nm in [("jockey", "jock_rate"), ("entraineur", "ent_rate")]:
    day = d.groupby([who, "fam", "date"]).agg(w=("win", "sum"), s=("win", "size")).reset_index().sort_values([who, "fam", "date"])
    grp = day.groupby([who, "fam"])
    day["cw"] = grp.w.cumsum() - day.w; day["cs"] = grp.s.cumsum() - day.s
    c = c.merge(day[[who, "fam", "date", "cw", "cs"]], on=[who, "fam", "date"], how="left")
    c[nm] = (c.cw.fillna(0) + 1) / (c.cs.fillna(0) + 10); c = c.drop(columns=["cw", "cs"])
c = c.sort_values(["date", "race", "num"]).reset_index(drop=True)
race = pd.factorize(c.race)[0]; y_all = c.win.values; tem = c.test.values; trm = ~tem


def z(s):
    s = pd.Series(np.asarray(s, float)); g = s.groupby(race)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4).values


crit = {"classe": z(np.log1p(c.gains_per_run.clip(0, None))), "forme": z(c.form_decay), "regularite": z(c.reg),
        "poids": z(c.poids_kg.fillna(c.groupby("race").poids_kg.transform("mean"))), "age": z(c.age), "corde": z(c.draw_rel),
        "jockey": z(c.jock_rate), "entraineur": z(c.ent_rate)}
lpm = np.log(c.p_matin.values)
co_m = REG["modele_optimal"]["matin"]["coefficients"]
Xm = np.column_stack([lpm * (c.fam.values == f) for f in ["PLAT", "TROT", "OBSTACLE"]] + [lpm ** 2, crit["jockey"], crit["classe"], crit["age"]])
bm_cur = np.array([co_m["lp_matin_PLAT"], co_m["lp_matin_TROT"], co_m["lp_matin_OBSTACLE"], co_m["lp_matin_carre"], co_m["jockey_z"], co_m["classe_gains_z"], co_m["age_z"]])
bm_new = fit_cl(Xm[trm], race[trm], y_all[trm], x0=bm_cur.copy())
R["matin"] = dict(ll_test_marche_matin=round(ll(sm(lpm[tem], race[tem]), y_all[tem], race[tem]), 5),
                  ll_test_actuel=round(ll(sm(Xm[tem] @ bm_cur, race[tem]), y_all[tem], race[tem]), 5),
                  ll_test_reappris=round(ll(sm(Xm[tem] @ bm_new, race[tem]), y_all[tem], race[tem]), 5),
                  ecart_max_coef=round(float(np.abs(bm_new - bm_cur).max()), 4))
print("matin", R["matin"])

R["criteres"] = {}
for fam in ["PLAT", "TROT", "OBSTACLE"]:
    m = c.fam.values == fam
    names = ["classe", "forme", "regularite", "age", "jockey", "entraineur"] + (["poids", "corde"] if fam == "PLAT" else [])
    Xc = np.column_stack([crit[k] for k in names])
    mt, me = m & trm, m & tem
    if me.sum() == 0:
        continue
    bc = fit_cl(Xc[mt], race[mt], y_all[mt])
    fund = Xc @ bc
    # Benter : lp_matin + score fondamental, appris sur l'apprentissage
    XB = np.column_stack([lpm, fund]); bB = fit_cl(XB[mt], race[mt], y_all[mt])
    XD = np.column_stack([np.log(c.p_depart.values), fund]); bD = fit_cl(XD[mt], race[mt], y_all[mt])
    tt = c[me]
    R["criteres"][fam] = dict(courses_test=int(tt.race.nunique()), coefficients=dict(zip(names, np.round(bc, 3))),
                              ll_hasard=round(np.log(tt.groupby("race").size()).mean(), 4),
                              ll_criteres_seuls=round(ll(sm(fund[me], race[me]), y_all[me], race[me]), 4),
                              gagnants_criteres=round(top_rate(fund[me], tt), 4),
                              ll_matin=round(ll(sm(lpm[me], race[me]), y_all[me], race[me]), 4),
                              ll_benter_matin=round(ll(sm(XB[me] @ bB, race[me]), y_all[me], race[me]), 4),
                              poids_benter_matin=np.round(bB, 3).tolist(),
                              ll_depart=round(ll(sm(np.log(c.p_depart.values[me]), race[me]), y_all[me], race[me]), 4),
                              ll_benter_depart=round(ll(sm(XD[me] @ bD, race[me]), y_all[me], race[me]), 4),
                              poids_benter_depart=np.round(bD, 3).tolist(),
                              gagnants_matin=round(top_rate(lpm[me], tt), 4), gagnants_depart=round(top_rate(c.p_depart.values[me], tt), 4))
    R["criteres"][fam]["coefficients"] = {k: float(v) for k, v in R["criteres"][fam]["coefficients"].items()}
print("criteres", R["criteres"])

# ---------------------------------------------------------------- 5. rendement réel d'un pari gagnant (cote au départ)
dd = d[d.cote_direct > 1].copy(); dd["test"] = dd.date >= CUT
dd["tranche"] = pd.cut(dd.cote_direct, [1, 2, 3, 5, 8, 12, 20, 40, 1000]).astype(str)


def roi(g):
    return pd.Series({"partants": len(g), "gagnants": g.win.mean(), "rendement": (g.win * g.cote_direct).sum() / len(g) - 1})


R["rendement"] = {}
for key in ["tranche", "fam", "hippodrome", "discipline"]:
    a = dd[~dd.test].groupby(key).apply(roi, include_groups=False)
    b = dd[dd.test].groupby(key).apply(roi, include_groups=False)
    m = b.join(a, lsuffix="_test", rsuffix="_app")
    m = m[m.partants_test >= 200]
    R["rendement"][key] = m.round(4).reset_index().to_dict("records")
pos = []
for key, lst in R["rendement"].items():
    for row in lst:
        if row["rendement_test"] > 0:
            pos.append(dict(groupe=f"{key}={row[key]}", partants_test=row["partants_test"], rendement_test=row["rendement_test"],
                            partants_app=row.get("partants_app"), rendement_app=row.get("rendement_app")))
R["poches_positives_test"] = pos
print("poches positives au test :", pos)
R["rendement_global_test"] = roi(dd[dd.test]).round(4).to_dict()

out = os.path.join(ROOT, f"journal/tests/recalibration_hebdo_{pd.Timestamp.today().date()}.json")
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1, default=float)
print("écrit :", out)
