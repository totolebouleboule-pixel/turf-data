import re
import numpy as np
import pandas as pd

PTS = {1: 10, 2: 7, 3: 5, 4: 3, 5: 2}


def parse_musique(m):
    """Return list of finishing positions, most recent first (None = unplaced/DQ/fall)."""
    if not isinstance(m, str):
        return []
    m = re.sub(r"\(\d+\)", "", m.lower())  # la base stocke parfois la musique en majuscules
    out = []
    for pos, _disc in re.findall(r"([0-9A-Z])([a-z])", m):
        if pos.isdigit() and pos != "0":
            out.append(int(pos))
        else:
            out.append(None)
    return out


def load(path):
    d = pd.read_csv(path)
    d = d[d.statut == "PARTANT"].copy()
    d["race"] = d.date + "_R" + d.reunion.astype(str) + "C" + d.course.astype(str)
    # keep races that have an arrival (at least one winner)
    has_win = d.groupby("race").place_arrivee.transform(lambda s: (s == 1).any())
    d = d[has_win].copy()
    d["win"] = (d.place_arrivee == 1).astype(int)
    d["top3"] = d.place_arrivee.isin([1, 2, 3]).astype(int)
    d["n"] = d.groupby("race").num.transform("count")

    mus = d.musique.map(parse_musique)
    w5 = [0.25, 0.22, 0.20, 0.18, 0.15]

    def form(lst):
        s = 0
        for i, p in enumerate(lst[:5]):
            s += w5[i] * PTS.get(p, 0)
        return s

    def form_recent_heavy(lst):
        w = [0.40, 0.30, 0.20, 0.10]
        return sum(w[i] * PTS.get(p, 0) for i, p in enumerate(lst[:4]))

    def decay(lst):  # JulienHeiduk formula
        v = [p for p in lst[:5]]
        return sum(max(0, 10 - p) * 0.75 ** i if p else 0 for i, p in enumerate(v))

    d["n_mus"] = mus.map(len)
    d["form"] = mus.map(form)
    d["form_old"] = mus.map(form_recent_heavy)
    d["form_decay"] = mus.map(decay)
    d["reg"] = mus.map(lambda l: np.mean([1 if (p and p <= 3) else 0 for p in l[:5]]) if l else np.nan)
    d["last_top3"] = mus.map(lambda l: 1 if (l and l[0] and l[0] <= 3) else 0)
    d["last_win"] = mus.map(lambda l: 1 if (l and l[0] == 1) else 0)
    d["form_long"] = mus.map(lambda l: np.mean([PTS.get(p, 0) for p in l[5:10]]) if len(l) > 5 else np.nan)

    d["car_win"] = d.nb_victoires / d.nb_courses.replace(0, np.nan)
    d["car_place"] = d.nb_places / d.nb_courses.replace(0, np.nan)
    d["gains_eur"] = d.gains_carriere / 100
    d["gains_per_run"] = d.gains_eur / d.nb_courses.replace(0, np.nan)
    d["rel_gains"] = d.gains_per_run / d.groupby("race").gains_per_run.transform("mean")

    d["rel_weight"] = d.poids_kg - d.groupby("race").poids_kg.transform("mean")
    d["age_rel"] = d.age - d.groupby("race").age.transform("mean")
    d["draw_rel"] = d.place_corde / d.n

    for c in ["cote_reference", "cote_direct"]:
        inv = 1 / d[c]
        d["p_" + c] = inv / inv.groupby(d.race).transform("sum")
    d["drift"] = (d.cote_direct - d.cote_reference) / d.cote_reference
    d["fav_rank"] = d.groupby("race").cote_direct.rank(method="first")
    return d
