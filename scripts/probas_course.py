"""Probabilités de victoire d'une course avec l'équation retenue (config/reglages.json, modele_optimal) :
équation du départ v2 si la cote au départ est connue (depart_v2, depuis le 03/12/2026), sinon équation du matin.
Usage : python scripts/probas_course.py JJMMAAAA R4 C8
"""
import json, os, re, sys, urllib.request
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import features as F
import equation_depart_v2 as EQ2

ROOT = os.path.join(os.path.dirname(__file__), "..")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
MO = REG["modele_optimal"]


def gj(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))


def zr(x):
    x = pd.Series(x, dtype=float)
    s = x.std()
    return ((x - x.mean()) / s).fillna(0).clip(-4, 4).values if s and s > 0 else np.zeros(len(x))


def probas(jour, r, c):
    B = f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{jour}/R{r}/C{c}"
    crs = gj(B)
    disc = crs.get("discipline", "")
    fam = "PLAT" if disc == "PLAT" else ("TROT" if disc in ("ATTELE", "MONTE") else "OBSTACLE")
    P = [p for p in gj(B + "/participants")["participants"] if p.get("statut") == "PARTANT"]
    t = pd.DataFrame(dict(num=[p["numPmu"] for p in P], nom=[p["nom"] for p in P],
                          cote_matin=[(p.get("dernierRapportReference") or {}).get("rapport") for p in P],
                          cote_depart=[(p.get("dernierRapportDirect") or {}).get("rapport") for p in P],
                          musique=[p.get("musique", "") for p in P], age=[p.get("age") for p in P],
                          jockey=[p.get("driver") or p.get("jockey") for p in P],
                          gains=[(p.get("gainsParticipant") or {}).get("gainsCarriere") or 0 for p in P],
                          courses=[p.get("nombreCourses") or 0 for p in P],
                          corde=[p.get("placeCorde") for p in P]))
    if not (t.cote_matin.notna().all() and (t.cote_matin.astype(float) > 1).all()):
        raise SystemExit("Cotes du matin pas encore publiées pour toute la course : réessayer plus tard.")
    J = pd.read_csv(os.path.join(ROOT, "config/jockeys_12mois.csv"))
    J = J[J.fam == fam].set_index("jockey").taux_victoire_lisse
    mus = t.musique.map(F.parse_musique)
    reg = mus.map(lambda l: np.mean([1 if (p and p <= 3) else 0 for p in l[:5]]) if l else np.nan)
    x = {}
    a = EXP[fam]
    have_dep = t.cote_depart.notna().all() and (t.cote_depart > 1).all()
    pm = (1 / t.cote_matin.astype(float)) ** a; pm = pm / pm.sum()
    x[f"lp_matin_{fam}"] = np.log(pm.values)
    x["lp_matin_carre"] = np.log(pm.values) ** 2
    x["jockey_z"] = zr(t.jockey.map(J).fillna(J.median() if len(J) else 0.1))
    x["classe_gains_z"] = zr(np.log1p((t.gains / 100 / t.courses.replace(0, np.nan)).clip(0, None)))
    x["age_z"] = zr(t.age)
    x["regularite_z"] = zr(reg)
    if have_dep:
        pdp = (1 / t.cote_depart.astype(float)) ** a; pdp = pdp / pdp.sum()
        drift = t.cote_depart / t.cote_matin - 1
        x[f"lp_depart_{fam}"] = np.log(pdp.values)
        x["baisse_forte"] = (drift < -0.4).astype(float).values
        x["hausse_forte"] = (drift > 1).astype(float).values
        x["drift_log"] = np.log1p(drift.clip(-0.9, 5)).values
    ctx = "depart" if have_dep else "matin"
    co = MO[ctx]["coefficients"]
    u = sum(v * x.get(k, 0) for k, v in co.items())
    p = np.exp(u - np.max(u)); p = p / p.sum()
    t["p_cote"] = (pdp if have_dep else pm).values
    if have_dep and "depart_v2" in MO:
        t["p_equation_v1"] = p
        v = pd.DataFrame({"fam": fam, "p_depart": pdp.values, "p_matin": pm.values,
                          "cote_direct": t.cote_depart.astype(float).values, "cote_reference": t.cote_matin.astype(float).values,
                          "reg": reg.values, "gains_per_run": (t.gains / 100 / t.courses.replace(0, np.nan)).values,
                          "draw_rel": (pd.to_numeric(t.corde, errors="coerce") / len(t)).values,
                          "form_decay": mus.map(lambda l: sum(max(0, 10 - q) * 0.75 ** i if q else 0 for i, q in enumerate(l[:5]))).values})
        p = EQ2.probas(v, np.zeros(len(v), int), MO["depart_v2"]["coefficients"])
        ctx = "depart v2"
    t["p_equation"] = p
    return t.sort_values("p_equation", ascending=False), ctx, crs.get("libelle")


if __name__ == "__main__":
    jour, r, c = sys.argv[1], sys.argv[2].lstrip("R"), sys.argv[3].lstrip("C")
    t, ctx, lib = probas(jour, r, c)
    print(f"R{r}C{c} {lib} - équation « {ctx} »")
    print(t[["num", "nom", "cote_matin", "cote_depart", "p_cote", "p_equation"]].round(3).to_string(index=False))
