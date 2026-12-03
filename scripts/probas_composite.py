"""Probabilités d'une course avec le modèle composite EXPÉRIMENTAL, à côté du marché et de l'équation officielle.
Usage : python scripts/probas_composite.py JJMMAAAA R4 C8
Nécessite la cote au départ (rapport direct) : à lancer juste avant la course.
"""
import json, os, sys, urllib.request
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import features as F
import composite as C

ROOT = os.path.join(os.path.dirname(__file__), "..")
REG = json.load(open(os.path.join(ROOT, "config/reglages.json")))
EXP = REG["marche"]["exposant_biais_favori_outsider"]
MC = json.load(open(os.path.join(ROOT, "config/modele_composite.json")))
ELO = pd.read_csv(os.path.join(ROOT, "config/composite_elo.csv.gz")).set_index("nom")


def gj(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))


def course(jour, r, c):
    B = f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{jour}"
    reu = next(x for x in gj(B)["programme"]["reunions"] if x["numOfficiel"] == r)
    crs = next(x for x in reu["courses"] if x["numOrdre"] == c)
    P = [p for p in gj(f"{B}/R{r}/C{c}/participants")["participants"] if p.get("statut") == "PARTANT"]
    app = {p["numPmu"]: (p.get("dernierRapportDirect") or {}).get("rapport") for p in gj(f"{B}/R{r}/C{c}/participants?specialisation=INTERNET")["participants"]}
    disc = crs.get("discipline", "")
    fam = "PLAT" if disc == "PLAT" else ("TROT" if disc in ("ATTELE", "MONTE") else "OBSTACLE")
    date = f"{jour[4:]}-{jour[2:4]}-{jour[:2]}"
    rows = []
    for p in P:
        mus = p.get("musique", "") or ""
        l = F.parse_musique(mus)
        rows.append(dict(race=f"{date}_R{r}C{c}", date=date, reunion=r, course=c, num=p["numPmu"], nom=p["nom"], musique=mus,
                         cote_reference=(p.get("dernierRapportReference") or {}).get("rapport"),
                         cote_direct=(p.get("dernierRapportDirect") or {}).get("rapport"), cote_appli=app.get(p["numPmu"]),
                         fam=fam, distance=crs.get("distance"), pays=(reu.get("pays") or {}).get("libelle", "FRANCE"),
                         libelle=crs.get("libelle", ""), conditions=crs.get("conditions", ""),
                         reg=np.mean([1 if (x and x <= 3) else 0 for x in l[:5]]) if l else np.nan,
                         elo=ELO.elo.get(p["nom"], 1500.0), elo_n=ELO.n.get(p["nom"], 0)))
    d = pd.DataFrame(rows)
    d["n"] = len(d)
    return d, crs.get("libelle", "")


def probas(jour, r, c):
    d, lib = course(jour, r, c)
    if not (d.cote_reference.notna().all() and d.cote_direct.notna().all()):
        raise SystemExit("Cotes du matin ou au départ manquantes : le modèle composite a besoin des deux.")
    d = C.enrich(d, EXP)
    H = C.masks(d, MC["etat"])
    race = np.zeros(len(d), int)
    off = REG["modele_optimal"]["depart"]["coefficients"]
    b_eq = np.array([off.get(k.replace("lp_", "lp_depart_"), off.get(k, 0.0)) for k in C.BASE])
    d["p_equation"] = C.predict(C.design(d, H, []), race, b_eq)
    for v in ["honnete", "triche"]:
        crit = MC[v]["criteres"]; co = MC[v]["coefficients"]
        d[f"p_composite_{v}"] = C.predict(C.design(d, H, crit), race, np.array([co[k] for k in C.BASE + crit]))
        actives = [c for c in crit if H[c].any()]
        d[f"pistes_{v}"] = [", ".join(c.split("|")[1] for c in actives if H[c][i]) for i in range(len(d))]
    return d, lib


if __name__ == "__main__":
    jour, r, c = sys.argv[1], int(sys.argv[2].lstrip("R")), int(sys.argv[3].lstrip("C"))
    d, lib = probas(jour, r, c)
    d["1 € rapporte (appli)"] = d.cote_appli
    print(f"R{r}C{c} {lib} — modèle composite EXPÉRIMENTAL (base Elo arrêtée au {MC['date_base']})")
    cols = ["num", "nom", "cote_reference", "cote_direct", "cote_appli", "p", "p_equation", "p_composite_honnete", "p_composite_triche"]
    print(d.sort_values("p_composite_triche", ascending=False)[cols].round(3).to_string(index=False))
    for _, x in d.iterrows():
        if x.pistes_triche:
            print(f"  n°{x.num} {x.nom} : {x.pistes_triche}")
