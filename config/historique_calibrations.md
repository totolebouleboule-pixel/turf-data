# Historique des calibrations

## 03/12/2026 — calibration sur 2 ans

**Données** : `data/historique_2024-12-02_2026-12-01.csv.gz`, 39 614 courses et 440 000 partants. 29 659 courses ont toutes leurs cotes (plat 10 820, trot 16 175, obstacles 2 660). Entraînement jusqu'au 31/05/2026, test du 01/06 au 01/12/2026. Contrôle de fuite : la musique, le nombre de courses et les gains sont bien ceux d'avant la course.

**Marché (test)**

| | Plat | Trot | Obstacles |
|---|---|---|---|
| Favori au départ : gagne | 30,7 % | 35,3 % | 33,9 % |
| Favori au départ : placé | 62,9 % | 62,5 % | 70,3 % |
| Favori au départ : rendement en pari gagnant | −13,4 % | −10,3 % | −10,7 % |
| Exposant du biais favori-outsider | 1,116 | 1,114 | 1,064 |
| λ de Harville (2e place) | 0,91 | 0,80 | ≈ 1 |

- **Rendement par tranche de cote** : négatif partout, sur les deux périodes. Le moins mauvais : cote de 1 à 3 (−7 à −13 %). Au-delà de 35/1 : −42 à −46 %.
- **Mouvement de cote** : comparé à la probabilité du matin, un cheval dont la cote baisse de plus de 40 % gagne 2,2 fois plus souvent, et un cheval dont la cote double gagne 3,6 fois moins souvent. C'est le signal le plus fort trouvé, mais il est déjà intégré dans la cote finale.
- **Critères + cote au départ (Benter)** : aucun gain (logloss plat 1,9277 → 1,9266 ; trot 1,8724 → 1,8732).
- **Critères + cote du matin** : petit gain en plat (premier choix gagnant 27,3 % → 27,8 %), aucun en trot.
- **Critères sans cote** : premier choix gagnant à 22,4 % en plat et 25,1 % en trot (contre 30,7 % et 35,3 % pour la cote). Les plus utiles : taux de victoire du jockey et de l'entraîneur, taux de victoire en carrière, classe (gains par course), placé à la dernière course.
- **Monte Carlo contre Harville pour le placé** (600 courses de test) : plat 0,5067 → 0,5041 ; trot 0,4791 → 0,4660. Monte Carlo est meilleur dans les deux disciplines.
- **Poches rentables** (pays, hippodrome, tranche de cote) : toutes celles qui étaient positives à l'entraînement sont devenues négatives en test (Caen trot 6-10/1 : +10,6 % → −13,6 % ; Fontainebleau plat 10-20/1 : +5,9 % → −16 %).
- **Paris « valeur » du matin, payés à la cote finale** : plat −20 % ; trot avec un seuil de 1,2 : −40 % / −10 % / +13 % sur trois semestres successifs, soit **−3,8 % sur 18 mois**.

**Changements** : exposants, λ et multiplicateurs de mouvement de cote mis à jour ; Monte Carlo utilisé pour le placé dans les deux disciplines ; valeur minimale portée à 1,20 ; Kelly réduit à 10 % ; tables des jockeys et entraîneurs ajoutées.

**Conclusion** : sur deux ans, aucune méthode testée ne bat la commission du PMU de façon stable.

## 03/12/2026 — test de contrôle sur 100 courses de novembre 2026 (tirage au hasard)

Méthode appliquée telle quelle (cote au départ, exposant du biais, Monte Carlo pour le placé, Harville escompté pour le couplé) :

| | Trouvés | Attendus par le modèle |
|---|---|---|
| Gagnant (1er choix) | 28 / 100 | 32,3 |
| Placé (1er choix) | 66 / 100 | 63,1 |
| Meilleur couplé gagnant | 13 / 100 | 15,4 |

- Rang du vrai gagnant dans le classement du modèle : 1er dans 28 courses, 2e dans 16, 3e dans 13, 4e dans 14, au-delà dans 29. Cote médiane des gagnants : 6,2.
- 1 € gagnant sur chaque premier choix : −16,7 € pour 100 € misés.
- Écarts compatibles avec le hasard : l'écart type est d'environ ±4,7 gagnants sur 100 courses. **Aucun réglage modifié.**
- **Démonstration du sur-apprentissage** : un modèle à 119 paramètres réglé sur ces courses trouve 64 % des gagnants sur elles, mais seulement 16 % sur 1 000 autres courses de novembre, contre 32 % pour la méthode actuelle. Ne jamais régler la méthode pour « coller » à un petit échantillon de courses connues.

## 03/12/2026 — essai de réglage « 100 % juste » et comparaison sur 100 autres courses

Échantillon A : les 100 courses du test de contrôle. Échantillon B : 100 autres courses de novembre 2026, tirées au hasard. Deux modèles ont été réglés pour mémoriser A : des arbres de décision profonds et une mémorisation par plus proche voisin.

| Méthode | Gagnants A | Gagnants B | Placés B | Couplés B | 1 € gagnant sur B |
|---|---|---|---|---|---|
| Méthode actuelle (cote corrigée) | 28 | **24** | **58** | **14** | −33,0 € |
| Arbres réglés sur A | 100 | 11 | 39 | 4 | −56,6 € |
| Mémorisation réglée sur A | 100 | 17 | 47 | 11 | −30,2 € |

Les modèles réglés sur A trouvent 100 % des gagnants de A, mais font moins bien que la méthode actuelle sur B (11 et 17 gagnants contre 24 ; logloss 5,3 et 5,9 contre 2,1). L'écart de gain de la mémorisation sur B (−30,2 € contre −33,0 €) vient du hasard : elle a trouvé moins de gagnants, mais un outsider bien payé. Conclusion : sur-apprentissage confirmé, méthode actuelle conservée.
