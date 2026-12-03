"""Modèle composite EXPÉRIMENTAL (03/12/2026) : bibliothèque commune à l'apprentissage
(scripts/modele_composite.py) et au calcul en direct (scripts/probas_composite.py).

Le modèle part de l'équation du départ (cote au départ, régularité, mouvement de cote) et lui
ajoute, sous forme d'indicateurs, « ce qui a fonctionné » dans chacune des pistes explorées
(numérologie, calendrier, chaînes de Markov, information, Elo, profils de courses).
"""
import numpy as np
import pandas as pd

COARSE = {"gagné": "G", "2e-3e": "P", "4e-5e": "M", "6e-9e": "M", "non classé": "N", "disqualifié": "D",
          "arrêté-tombé-autre": "X", "première course": "-"}
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
CATS = ["gagné", "2e-3e", "4e-5e", "6e-9e", "non classé", "disqualifié", "arrêté-tombé-autre", "première course"]
PROFIL_COLS = ["n", "Hn", "pfav", "gap", "KL", "absdrift", "etranger", "handicap", "PLAT", "TROT", "OBSTACLE", "ldist"]
BASE = ["lp_PLAT", "lp_TROT", "lp_OBSTACLE", "regularite_z", "baisse_forte", "hausse_forte", "drift_log"]


def cat(t):
    if not isinstance(t, str): return "première course"
    if t == "1": return "gagné"
    if t in "23": return "2e-3e"
    if t in "45": return "4e-5e"
    if t in "6789": return "6e-9e"
    if t == "0": return "non classé"
    if t == "D": return "disqualifié"
    return "arrêté-tombé-autre"


def _z_in_race(x, race):
    x = pd.Series(np.asarray(x, float)); g = x.groupby(race)
    return ((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4).values


def enrich(d, exp):
    """d : partants (une ou plusieurs courses) avec race, date, reunion, course, num, nom, fam, n, musique, reg,
    cote_reference, cote_direct, distance, pays, libelle, conditions, elo, elo_n. Ajoute toutes les variables."""
    d = d.copy()
    race = d.race.values
    d["full"] = ((d.cote_direct > 1).groupby(race).transform("all") & (d.cote_reference > 1).groupby(race).transform("all")).values
    a = d.fam.map(exp).values
    for col, nm in [("cote_direct", "p"), ("cote_reference", "pm")]:
        w = np.where(d.full, (1 / d[col].where(d.full, 2.0).astype(float)) ** a, np.nan)
        d[nm] = w / pd.Series(w).groupby(race).transform("sum").values
    d["drift"] = d.cote_direct / d.cote_reference - 1
    d["rang"] = d.groupby("race").p.rank(ascending=False, method="first")
    dt = pd.to_datetime(d.date)
    d["dow"] = dt.dt.dayofweek.values; d["jour"] = dt.dt.day.values; d["mois"] = dt.dt.month.values
    d["etranger"] = (d.pays.fillna("FRANCE").str.upper() != "FRANCE").astype(int)
    d["handicap"] = (d.libelle.fillna("") + " " + d.conditions.fillna("")).str.upper().str.contains("HANDICAP").astype(int)
    mu = d.musique.fillna("").astype(str).str.upper().str.replace(r"\(\d+\)", "", regex=True).str.findall(r"([0-9A-Z])[A-Z]")
    d["c1"] = mu.str[0].map(cat).values; d["c2"] = mu.str[1].map(cat).values
    d["k1"] = d.c1.map(COARSE).values; d["k2"] = d.c2.map(COARSE).values
    # variables de course
    f = d[d.full]
    rf = pd.DataFrame({"n": f.groupby("race").p.size(),
                       "H": f.groupby("race").p.apply(lambda p: -(p * np.log(p)).sum()),
                       "pfav": f.groupby("race").p.max(),
                       "KL": f.assign(k=f.p * np.log(f.p / f.pm)).groupby("race").k.sum(),
                       "gap": f.groupby("race").p.apply(lambda s: np.sort(s.values)[-1] - np.sort(s.values)[-2] if len(s) > 1 else 0.0),
                       "absdrift": f.assign(ad=f.drift.abs()).groupby("race").ad.mean(),
                       "etranger": f.groupby("race").etranger.first(), "handicap": f.groupby("race").handicap.first(),
                       "ldist": np.log(f.groupby("race").distance.first().astype(float).clip(800, 8000))})
    rf["Hn"] = rf.H / np.log(rf.n.clip(2))
    fm = f.groupby("race").fam.first()
    for x in ["PLAT", "TROT", "OBSTACLE"]: rf[x] = (fm == x).astype(float)
    for c in PROFIL_COLS:
        d["r_" + c] = d.race.map(rf[c]).values
    money = f.groupby("race").drift.idxmin()
    d["money"] = False; d.loc[money.values, "money"] = True
    # Elo relatif (classements calculés à part, avant la course)
    d["elo_known"] = d.elo_n.values >= 3
    d["elo_z"] = _z_in_race(d.elo, race)
    e = np.where(d.elo_known, d.elo, -1e9)
    d["top_elo"] = (pd.Series(e).groupby(race).rank(ascending=False, method="first").values == 1) & d.elo_known.values
    # variables de l'équation de base
    d["regularite_z"] = _z_in_race(d.reg, race)
    for x in ["PLAT", "TROT", "OBSTACLE"]:
        d["lp_" + x] = np.where(d.full, np.log(d.p.where(d.full, 1.0)), 0) * (d.fam == x)
    d["baisse_forte"] = (d.drift < -0.4).astype(float)
    d["hausse_forte"] = (d.drift > 1).astype(float)
    d["drift_log"] = np.log1p(d.drift.clip(-0.9, 5)).fillna(0)
    return d


def profils(d, st):
    km = st["kmeans"]
    Z = (d[["r_" + c for c in PROFIL_COLS]].fillna(0).values - np.array(km["mu"])) / np.array(km["sd"])
    C = np.array(km["centres"])
    return ((Z[:, None, :] - C[None, :, :]) ** 2).sum(2).argmin(1)


def masks(d, st):
    """Toutes les hypothèses de exploration_pistes.py, sous forme d'indicateurs (même nom)."""
    H = {}
    num = d.num.values; fav = d.rang.values == 1; P = d.p.values; fam = d.fam.values
    for k in range(1, 17): H[f"Numérologie|numéro {k}"] = num == k
    H["Numérologie|numéro = numéro de la course"] = num == d.course.values
    H["Numérologie|numéro = numéro de la réunion"] = num == d.reunion.values
    H["Numérologie|numéro = jour du mois"] = num == d.jour.values
    H["Numérologie|numéro = mois"] = num == d.mois.values
    H["Numérologie|numéro pair"] = num % 2 == 0
    H["Numérologie|numéro premier"] = np.isin(num, [2, 3, 5, 7, 11, 13, 17, 19, 23])
    H["Numérologie|numéro de Fibonacci"] = np.isin(num, [1, 2, 3, 5, 8, 13, 21])
    for k in range(7): H[f"Calendrier|favori le {JOURS[k]}"] = fav & (d.dow.values == k)
    for k in range(1, 13): H[f"Calendrier|favori au mois {k}"] = fav & (d.mois.values == k)
    for k in range(1, 10):
        m = (d.course.values == k) if k < 9 else (d.course.values >= 9)
        H[f"Calendrier|favori de la course n°{k}{'+' if k == 9 else ''}"] = fav & m
    for f in ["PLAT", "TROT", "OBSTACLE"]:
        for c in CATS:
            H[f"Markov (dernière course)|{f} : dernière course = {c}"] = (fam == f) & (d.c1.values == c)
    for f in ["PLAT", "TROT"]:
        for x1 in "GPMNDX":
            for x2 in "GPMNDX":
                H[f"Markov (2 dernières)|{f} : dernière {x1}, avant-dernière {x2}"] = (fam == f) & (d.k1.values == x1) & (d.k2.values == x2)
    for col, lab in [("Hn", "entropie (incertitude)"), ("KL", "information arrivée matin -> départ (KL)"), ("gap", "écart entre les 2 premiers")]:
        b = np.digitize(d["r_" + col].fillna(0).values, st["quintiles"][col])
        for k in range(5):
            H[f"Information|favori, {lab} quintile {k + 1}"] = fav & (b == k)
            if col == "Hn": H[f"Information|outsiders (p<3 %), {lab} quintile {k + 1}"] = (P < 0.03) & (b == k)
            if col == "KL": H[f"Information|cheval dont la cote baisse le plus, {lab} quintile {k + 1}"] = d.money.values & (b == k)
    H["Elo (confrontations)|meilleur Elo de la course"] = d.top_elo.values
    H["Elo (confrontations)|meilleur Elo, pas favori du marché"] = d.top_elo.values & (d.rang.values > 1)
    H["Elo (confrontations)|meilleur Elo, 4e favori ou plus loin"] = d.top_elo.values & (d.rang.values >= 4)
    b = np.digitize(d.elo_z.values, st["quintiles"]["elo_z"])
    for k in range(5): H[f"Elo (confrontations)|Elo relatif quintile {k + 1}"] = d.elo_known.values & (b == k)
    pr = profils(d, st)
    for k in range(len(st["kmeans"]["centres"])):
        H[f"Profils de courses|favori, profil {k}"] = fav & (pr == k)
        H[f"Profils de courses|outsiders (p<5 %), profil {k}"] = (P < 0.05) & (pr == k)
    return {k: np.nan_to_num(np.asarray(v, dtype=float)).astype(bool) & d.full.values for k, v in H.items()}


def design(d, H, criteres):
    X = d[BASE].astype(float).fillna(0).values
    if criteres:
        X = np.column_stack([X] + [H[c].astype(float) for c in criteres])
    return X


def predict(X, race, b):
    u = X @ b
    u = u - pd.Series(u).groupby(race).transform("max").values
    e = np.exp(u)
    return e / pd.Series(e).groupby(race).transform("sum").values
