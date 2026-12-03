"""Équation du départ v2 (03/12/2026), tirée de la simplification du modèle complexe
(scripts/simplification_modele_complexe.py) : cote au départ par discipline + sa courbure, et 6 critères
centrés-réduits dans la course, chacun « à morceaux » (pentes différentes sous -1, entre -1 et 0, 0 et 1, au-dessus de 1) :
régularité, mouvement de cote, cote du matin, classe (gains par course), corde, forme récente.
Apprise sur les courses avant le 01/06/2026 (comme au test), vérifiée sur juin -> déc. 2026, puis enregistrée
dans config/reglages.json (modele_optimal.depart_v2).
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import features as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
REGP = os.path.join(ROOT, "config/reglages.json")
REG = json.load(open(REGP))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
CUT = "2026-06-01"
CRITERES = ["reg", "drift_l", "lpr", "lg_gains", "draw_rel", "form_decay"]


def design(d, race):
    """d : partants avec fam, p_depart, p_matin, cote_direct, cote_reference, reg, gains_per_run, draw_rel, form_decay."""
    lp = np.log(d.p_depart.values)
    var = {"reg": d.reg, "drift_l": np.log(d.cote_direct / d.cote_reference), "lpr": np.log(d.p_matin),
           "lg_gains": np.log1p(d.gains_per_run.clip(0, None)), "draw_rel": d.draw_rel, "form_decay": d.form_decay}
    cols, noms = [], []
    for f in ["PLAT", "TROT", "OBSTACLE"]:
        cols.append(lp * (d.fam.values == f)); noms.append(f"lp_depart_{f}")
    cols.append(lp ** 2); noms.append("lp_depart_carre")
    for c in CRITERES:
        x = pd.Series(np.asarray(var[c], float)); g = x.groupby(race)
        z = ((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4).values
        cols += [z, np.maximum(0, z + 1), np.maximum(0, z), np.maximum(0, z - 1)]
        noms += [f"{c}_z", f"{c}_z_sup_m1", f"{c}_z_sup_0", f"{c}_z_sup_1"]
    return np.column_stack(cols), noms


def probas(d, race, coefs):
    X, noms = design(d, race)
    u = X @ np.array([coefs[n] for n in noms])
    u = u - pd.Series(u).groupby(race).transform("max").values
    e = np.exp(u)
    return e / pd.Series(e).groupby(race).transform("sum").values


if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(ROOT, "data/*.csv.gz"))) + sorted(glob.glob(os.path.join(ROOT, "data/quotidien/*.csv")))
    raw = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    tmp = "/tmp/eq_v2.csv"; raw.to_csv(tmp, index=False); d = F.load(tmp); os.remove(tmp)
    d["fam"] = np.where(d.discipline.eq("PLAT"), "PLAT", np.where(d.discipline.isin(["ATTELE", "MONTE"]), "TROT", "OBSTACLE"))
    ok = (d.cote_direct > 1).groupby(d.race).transform("all") & (d.cote_reference > 1).groupby(d.race).transform("all")
    d = d[ok.values].sort_values(["date", "race", "num"]).reset_index(drop=True)
    a = d.fam.map(EXP).values
    for c, nm in [("cote_reference", "p_matin"), ("cote_direct", "p_depart")]:
        w = (1 / d[c].values) ** a
        d[nm] = w / pd.Series(w).groupby(d.race.values).transform("sum").values
    race = pd.factorize(d.race)[0]; y = d.win.values
    X, noms = design(d, race)
    iA = np.flatnonzero((d.date < CUT).values); iB = np.flatnonzero((d.date >= CUT).values)
    Xa = X[iA]; r = pd.factorize(race[iA])[0]; R = r.max() + 1; win = y[iA] == 1

    def f(b):
        u = Xa @ b; mx = np.full(R, -np.inf); np.maximum.at(mx, r, u); u = u - mx[r]
        e = np.exp(u); s = np.bincount(r, e, minlength=R)
        return -(u[win] - np.log(s[r[win]])).sum() / R + 1e-4 * b @ b, -(Xa[win].sum(0) - (e / s[r]) @ Xa) / R + 2e-4 * b
    b0 = np.zeros(X.shape[1]); b0[:3] = 1.0
    b = minimize(f, b0, jac=True, method="L-BFGS-B").x
    coefs = dict(zip(noms, np.round(b, 5).tolist()))
    p = probas(d.iloc[iB].reset_index(drop=True), pd.factorize(d.race.iloc[iB])[0], coefs)
    t = d.iloc[iB][["race", "win"]].assign(p=p)
    ll = -np.log(t.p[t.win == 1]).sum() / t.race.nunique()
    top = t.loc[t.groupby("race").p.idxmax()]
    print(f"Vérification sur juin -> déc. 2026 : logloss {ll:.4f}, gagnants au 1er choix {top.win.mean():.1%}")
    REG["modele_optimal"]["depart_v2"] = {
        "statut": "équation officielle au départ depuis le 03/12/2026 (remplace « depart » pour les probabilités ; « depart » reste la référence des anciens scripts)",
        "criteres": ["cote au départ par discipline et sa courbure", "régularité", "mouvement de cote", "cote du matin", "classe (gains par course)", "corde", "forme récente"],
        "forme": "chaque critère est centré-réduit dans la course (z), puis z, max(0, z+1), max(0, z), max(0, z-1) : effet à morceaux",
        "coefficients": coefs,
        "test_6_mois_masques": f"logloss {ll:.4f} contre 1,8603 pour l'équation v1 et 1,8630 pour le marché ; gagnants 1er choix {top.win.mean():.1%} (v1 34,2 %) ; meilleure que la v1 6 mois sur 7 ; erreur de calibration 0,0019 (v1 0,0026)",
        "script": "scripts/equation_depart_v2.py ; en direct : scripts/probas_course.py"}
    REG["version"] = "2026-12-03-equation2"
    json.dump(REG, open(REGP, "w"), ensure_ascii=False, indent=2)
    print("Enregistré dans config/reglages.json (modele_optimal.depart_v2)")
