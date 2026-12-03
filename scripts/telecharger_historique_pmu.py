#!/usr/bin/env python3
"""
Télécharge l'historique des courses PMU (partants, cotes, arrivées) dans un fichier CSV.

Usage (sur ton ordinateur, Python 3 installé) :
    python telecharger_historique_pmu.py                 # 2 dernières années
    python telecharger_historique_pmu.py 2025-01-01 2026-12-02

- Aucune dépendance à installer (bibliothèque standard uniquement).
- Reprend là où il s'est arrêté si tu le relances (fichier .progress).
- Requêtes espacées pour rester raisonnable envers le serveur PMU.
- Durée indicative : plusieurs heures pour 2 ans. Tu peux laisser tourner la nuit.
Ensuite, envoie le fichier historique_pmu.csv (ou un extrait) à Claude.
"""
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta

BASE = "https://online.turfinfo.api.pmu.fr/rest/client/1/programme"
SORTIE = "historique_pmu.csv"
PROGRES = SORTIE + ".progress"
PAUSE = 0.35  # secondes entre deux requêtes

COLONNES = [
    "date", "reunion", "course", "hippodrome", "pays", "libelle", "discipline",
    "specialite", "distance", "nb_partants", "corde", "conditions",
    "num", "nom", "age", "sexe", "statut", "poids_kg", "place_corde",
    "jockey", "entraineur", "musique", "nb_courses", "nb_victoires", "nb_places",
    "gains_carriere", "cote_reference", "cote_direct", "place_arrivee",
    # depuis le 03/12/2026 : aléas humains connus avant la course, et incident en course
    "driver_change", "avis_entraineur", "deferre", "oeilleres", "incident",
]


def get_json(url, essais=3):
    for i in range(essais):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (historique perso)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 204:
                    return None
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def g(d, *cles, defaut=""):
    for c in cles:
        if not isinstance(d, dict):
            return defaut
        d = d.get(c)
        if d is None:
            return defaut
    return d


def poids(p):
    v = p.get("handicapPoids") or p.get("poidsConditionMonte")
    if isinstance(v, (int, float)):
        return v / 10 if v > 200 else v  # le PMU donne souvent le poids en hectogrammes
    return ""


def places_par_cheval(course):
    res = {}
    for rang, groupe in enumerate(course.get("ordreArrivee") or [], start=1):
        for num in (groupe if isinstance(groupe, list) else [groupe]):
            res[num] = rang
    return res


def traiter_jour(jour, writer):
    j = jour.strftime("%d%m%Y")
    prog = get_json(f"{BASE}/{j}")
    time.sleep(PAUSE)
    if not prog:
        return 0
    n = 0
    for reu in g(prog, "programme", "reunions", defaut=[]) or []:
        r = reu.get("numOfficiel")
        hippo = g(reu, "hippodrome", "libelleCourt")
        pays = g(reu, "pays", "libelle")
        for crs in reu.get("courses", []) or []:
            c = crs.get("numOrdre")
            arrivee = places_par_cheval(crs)
            parts = get_json(f"{BASE}/{j}/R{r}/C{c}/participants")
            time.sleep(PAUSE)
            for p in g(parts, "participants", defaut=[]) or []:
                num = p.get("numPmu")
                writer.writerow({
                    "date": jour.isoformat(), "reunion": r, "course": c,
                    "hippodrome": hippo, "pays": pays,
                    "libelle": crs.get("libelle", ""), "discipline": crs.get("discipline", ""),
                    "specialite": crs.get("specialite", ""), "distance": crs.get("distance", ""),
                    "nb_partants": crs.get("nombreDeclaresPartants", ""),
                    "corde": crs.get("corde", ""), "conditions": (crs.get("conditions") or "")[:200],
                    "num": num, "nom": p.get("nom", ""), "age": p.get("age", ""),
                    "sexe": p.get("sexe", ""), "statut": p.get("statut", ""),
                    "poids_kg": poids(p), "place_corde": p.get("placeCorde", ""),
                    "jockey": p.get("driver", "") or p.get("jockey", ""),
                    "entraineur": p.get("entraineur", ""), "musique": p.get("musique", ""),
                    "nb_courses": p.get("nombreCourses", ""), "nb_victoires": p.get("nombreVictoires", ""),
                    "nb_places": p.get("nombrePlaces", ""),
                    "gains_carriere": g(p, "gainsParticipant", "gainsCarriere"),
                    "cote_reference": g(p, "dernierRapportReference", "rapport"),
                    "cote_direct": g(p, "dernierRapportDirect", "rapport"),
                    "place_arrivee": arrivee.get(num, p.get("ordreArrivee", "")),
                    "driver_change": p.get("driverChange", ""), "avis_entraineur": p.get("avisEntraineur", ""),
                    "deferre": p.get("deferre", ""), "oeilleres": p.get("oeilleres", ""), "incident": p.get("incident", ""),
                })
                n += 1
    return n


def main():
    fin = date.today() - timedelta(days=1)
    debut = fin - timedelta(days=730)
    if len(sys.argv) == 3:
        debut = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
        fin = datetime.strptime(sys.argv[2], "%Y-%m-%d").date()

    faits = set()
    if os.path.exists(PROGRES):
        with open(PROGRES) as f:
            faits = {l.strip() for l in f if l.strip()}

    nouveau = not os.path.exists(SORTIE)
    with open(SORTIE, "a", newline="", encoding="utf-8") as f, open(PROGRES, "a") as prog:
        w = csv.DictWriter(f, fieldnames=COLONNES)
        if nouveau:
            w.writeheader()
        jour, total = debut, 0
        nb_jours = (fin - debut).days + 1
        k = 0
        while jour <= fin:
            k += 1
            if jour.isoformat() not in faits:
                n = traiter_jour(jour, w)
                f.flush()
                prog.write(jour.isoformat() + "\n")
                prog.flush()
                total += n
                print(f"[{k}/{nb_jours}] {jour} : {n} partants (total {total})", flush=True)
            jour += timedelta(days=1)
    print(f"Terminé : {SORTIE}")


if __name__ == "__main__":
    main()
