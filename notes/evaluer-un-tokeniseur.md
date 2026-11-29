# Mesurer un tokeniseur. Fertilité, compression, coût

> Étape 3 sur 4 du dépôt.

> **Où j'en suis.** J'ai deux algorithmes (étapes 1 et 2). Il me manque de quoi les
> juger. Cette étape installe les métriques et chiffre les compromis, dont
> celui qu'on oublie systématiquement. **ce que coûte un gros vocabulaire**.

---

## Nouveautés par rapport à l'étape 2

| Fichier | Ce que j'ajoute |
|---|---|
| `src/evaluation.py` | Fertilité, taux de compression, taux hors-vocabulaire, couverture, entropie des jetons, longueur moyenne des unités, coût en paramètres, balayage de la taille de vocabulaire, tracé ASCII. |
| `tests/test_evaluation.py` | 13 tests, dont la vérification du rendement décroissant. |

## Lancer le code

```bash
python -m src.evaluation
```

```bash
python -m tests.test_evaluation
```

---

## Pourquoi il n'existe pas de métrique unique

Un tokeniseur arbitre entre des objectifs **contradictoires deux à deux**.

| objectif | ce qu'il pousse à faire | ce qu'il coûte |
|---|---|---|
| séquences courtes | gros vocabulaire | paramètres, jetons mal estimés |
| vocabulaire petit | peu d'unités | séquences longues, contexte gaspillé |
| couverture totale | unités courtes | fertilité élevée |
| unités linguistiques | frontières morphémiques | pas mesurable automatiquement |

Dans mon projet de M1, la seule chose que nous mesurions était le **temps
d'entraînement**. C'était utile mais ne disait rien de la qualité produite.

---

## Résultat n°1, le compromis vocabulaire / longueur, chiffré

BPE entraîné sur 20 phrases, évalué sur 5 phrases tenues à l'écart.

| \|V\| | fertilité | compression | couverture | entropie | long. moy. | durée |
|---:|---:|---:|---:|---:|---:|---:|
| 80 | 4,468 | 1,49 | 0,750 | 5,57 | 1,88 | 0,02 s |
| 120 | 4,128 | 1,61 | 0,542 | 5,67 | 2,63 | 0,03 s |
| 200 | 3,638 | 1,83 | 0,380 | 5,95 | 3,38 | 0,05 s |
| 300 | 3,234 | 2,06 | 0,267 | 6,02 | 3,97 | 0,07 s |
| 450 | 2,787 | 2,39 | 0,187 | 6,14 | 0,08 s |
| 485 | 2,723 | 2,45 | 0,177 | 6,19 | 5,03 | 0,08 s |

Deux lectures opposées du même tableau.

- **La fertilité baisse.** Un plus gros vocabulaire raccourcit les séquences.
  C'est l'argument qu'on met en avant.
- **La couverture s'effondre**, de 0,75 à 0,18, on paie des paramètres pour des
  jetons que le corpus de test ne verra jamais. C'est l'argument que la
  fertilité seule cache.

## Résultat n°2, le rendement décroissant, chiffré

| de \|V\| à \|V\| | gain de fertilité | jetons ajoutés | **gain par jeton** |
|---|---:|---:|---:|
| 80 → 120 | 0,340 | 40 | **0,008511** |
| 120 → 200 | 0,489 | 80 | 0,006117 |
| 200 → 300 | 0,404 | 100 | 0,004043 |
| 300 → 450 | 0,447 | 150 | 0,002979 |
| 450 → 485 | 0,064 | 35 | **0,001824** |

Le gain par jeton ajouté est divisé par **4,7** entre le début et la fin. C'est
exactement ce qu'il faut regarder pour décider où s'arrêter, pas la fertilité
absolue, mais sa dérivée.

C'est aussi ce qui explique que les vocabulaires réels se situent tous dans la
même fourchette (32k à 128k) malgré des tailles de modèles allant de 100 M à
500 milliards de paramètres.

## Résultat n°3, le coût qu'on oublie toujours

La matrice de plongements coûte `|V| × d` paramètres. Pour `d = 768` (BERT base,
110 M de paramètres au total).

| \|V\| | paramètres | part de BERT base |
|---:|---:|---:|
| 8 000 | 6 144 000 | 5,6 % |
| **30 000** | **23 040 000** | **20,9 %** |
| 50 000 | 38 400 000 | 34,9 % |
| 100 000 | 76 800 000 | 69,8 % |
| 250 000 | 192 000 000 | **174,5 %** |

Le vocabulaire de BERT représente à lui seul **un cinquième** du modèle. Et le
vocabulaire de 250 000 jetons de certains modèles multilingues pèse presque deux
fois la taille totale de BERT base.

Choisir `|V|` n'est pas un réglage cosmétique, c'est un **arbitrage
architectural**.

---

## Résultat n°4, BPE contre WordPiece, toutes métriques

À budget égal (300 symboles), sur le corpus de test.

| métrique | BPE | WordPiece |
|---|---:|---:|
| fertilité | **3,234** | 4,809 |
| compression | **2,059** | 1,385 |
| hors-vocabulaire | 0,000 | 0,000 |
| couverture | 0,267 | 0,180 |
| entropie | 6,02 | 6,42 |
| longueur moyenne des unités | 3,97 | 4,73 |

WordPiece a des unités **plus longues** en moyenne mais une fertilité **pire**,
la contradiction apparente s'explique par le biais de la PMI documenté à la
étape 2, ses unités longues sont rares, donc inutilisables sur le test.

C'est un bon exemple de pourquoi une seule métrique ne suffit jamais.

---

## Une métrique que je trouve sous-utilisée. L'entropie des jetons

L'entropie de la distribution des jetons produits mesure si le tokeniseur
**répartit bien la charge** entre ses unités.

Deux tokeniseurs de fertilité identique peuvent avoir des distributions très
différentes, l'un utilise ses unités de façon équilibrée, l'autre est dominé
par quelques jetons très fréquents et traîne une queue inutilisée. Le second
gaspille des paramètres.

Je ne l'ai vue dans aucun des articles que j'ai lus en M2, et je la trouve plus
informative que la couverture brute.

---

## Ce que ces métriques ne disent pas

**Aucune** ne dit si les unités sont linguistiquement sensées. Un tokeniseur
peut avoir une fertilité excellente en découpant systématiquement au mauvais
endroit, `mer` en `m` + `er`, comme je le notais à l'étape 1.

Une mesure quantitative ne dit donc rien de la qualité linguistique du
découpage.

---

## Ce qui reste ouvert

Je sais maintenant mesurer un tokeniseur sur un corpus français.

Reste à savoir si ces mesures disent la même chose d'une langue à l'autre. C'est
ce que je soupçonne depuis le début de ce projet, sans l'avoir vérifié.
