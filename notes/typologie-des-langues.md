# Ce que la tokenisation fait subir aux langues

> Étape 4 sur 4 du dépôt.

> **Où j'en suis.** J'ai les algorithmes (étapes 1 et 2) et les métriques (étape 3). Cette
> version pose la question qui m'intéresse le plus depuis le début de mon
> master, en tant que linguiste. **le TAL contemporain traite-t-il toutes les
> langues à égalité ?** La réponse est non, et je la mesure.

---

## Nouveautés par rapport à l'étape 3

| Fichier | Ce que j'ajoute |
|---|---|
| `src/typologie.py` | Corpus **parallèle** en 4 langues de types morphologiques différents, type-token ratio, construction de corpus déséquilibrés, mesure de la « prime » payée par chaque langue, corrélation de Pearson écrite à la main, et l'étude genre / sous-jetons reprise de mon TP de M1. |
| `tests/test_typologie.py` | 14 tests, dont la vérification que le déséquilibre amplifie bien l'inéquité. |

## Origine universitaire

- **TP n°3 de Machine Learning 2** (M1). *« Using the Sequoia and the German
  GSD corpora: extract all nouns and their gender; tokenize the noun using the
  mBERT tokenizer; for each grammatical gender, determine the distribution of
  the number of subtokens; what can you conclude. »*
  Mon résultat de l'époque. **2,06** sous-jetons par nom en allemand contre
  **1,53** en français, et le féminin le plus coûteux dans les deux langues
  (2,13 en allemand, 1,60 en français).
- **TP n°1 de NLP multilingue** (M2, Guillaume Wisniewski), classification des
  41 langues de wiki40b en quatre types morphologiques (isolant, flexionnel,
  introflexif, agglutinant) et corrélation avec le TTR et la perplexité.

## Lancer le code

```bash
python -m src.typologie
```

```bash
python -m tests.test_typologie
```

---

## Le protocole. Un corpus parallèle

Comparer des langues est méthodologiquement piégeux, si les corpus n'ont pas
le même contenu, on mesure la différence de contenu et non celle des langues.

J'utilise donc un **corpus parallèle**, les mêmes huit phrases traduites en
quatre langues de types morphologiques différents.

| langue | type morphologique | TTR | longueur moyenne des mots |
|---|---|---:|---:|
| anglais | flexionnelle (pauvre) | 0,754 | 4,89 |
| français | flexionnelle | 0,797 | 5,23 |
| allemand | flexionnelle + composition | 0,880 | 6,48 |
| **turc** | **agglutinante** | **0,929** | **7,00** |

Le TTR croît avec la richesse morphologique, exactement comme le prédit la
typologie, le turc empile les suffixes, donc chaque forme est quasi unique.

---

## Résultat n°1, même à parts égales, l'équité n'est pas atteinte

Tokeniseur BPE entraîné sur les quatre langues **à parts strictement égales**.

| langue | fertilité | prime |
|---|---:|---:|
| anglais | 1,721 | ×1,00 |
| français | 1,797 | ×1,04 |
| turc | 2,000 | ×1,16 |
| allemand | 2,260 | ×1,31 |

Même avec des données parfaitement équilibrées, l'allemand paie 31 % de plus que
l'anglais. La morphologie seule suffit à créer un écart.

## Résultat n°2, le déséquilibre amplifie tout

Tokeniseur dominé par l'anglais (40 parts d'anglais, 3 de français, 3
d'allemand, 1 de turc), c'est-à-dire **la situation réelle** de tous les
tokeniseurs multilingues.

| langue | fertilité | prime | évolution |
|---|---:|---:|---|
| anglais | 1,000 | ×1,00 | 0 % |
| français | 1,281 | ×1,28 | +23 % |
| allemand | 1,760 | ×1,76 | +34 % |
| **turc** | **4,786** | **×4,79** | **+312 %** |

Le turc, langue la plus sous-représentée **et** la plus agglutinante, voit sa
prime **quadrupler**. Chacune de ses phrases coûte presque cinq fois plus de
jetons qu'une phrase anglaise de même contenu.

### Ce que ça signifie concrètement

Trois désavantages qui se **cumulent**.

1. **moins de contexte utile**, à fenêtre de contexte égale, un locuteur du turc
   peut mettre cinq fois moins de texte,
2. **un coût plus élevé**, les API facturent au jeton,
3. **des représentations moins bonnes**, un mot découpé en huit fragments rares
   est représenté par des vecteurs mal estimés.

C'est la conséquence mécanique d'un algorithme fondé sur la fréquence appliqué à
des données déséquilibrées, et non un biais au sens moral. Les conséquences
pratiques sont néanmoins réelles, et c'est ce que documente la
littérature récente sur la « taxe linguistique » des LLM (Ahia et al., 2023).

---

## Résultat n°3, le même mécanisme opère *à l'intérieur* d'une langue

Reprise de mon exercice de M1, avec mon propre tokeniseur cette fois.

| genre | sous-jetons moyens | max | % en 1 seul jeton | n |
|---|---:|---:|---:|---:|
| masculin | 4,100 | 10 | **40,0 %** | 20 |
| **féminin** | **4,450** | 9 | 25,0 % | 20 |

**Écart. +0,35 sous-jeton par nom féminin.**

En M1 j'avais trouvé la même direction avec le tokeniseur de mBERT (1,60 contre
1,44). Mon interprétation, que je maintiens, avec plus de prudence, est
morphologique, le féminin français est **dérivé**.

> *étudiant* → *étudiant**e*** · *chien* → *chien**ne*** · *chat* → *chat**te***

La forme dérivée est plus longue et moins fréquente, donc moins bien
représentée dans le vocabulaire, donc plus découpée. L'algorithme n'a aucune
intention, il suit la fréquence, et la fréquence encode la morphologie.

---

## Une leçon de méthode que je tenais à inscrire

Les corrélations mesurées.

```
fertilité ~ TTR               : r = +0,856
fertilité ~ longueur des mots : r = +0,840
```

**Avec quatre langues, ces coefficients n'ont aucune valeur statistique.** Je les
affiche comme une indication de tendance, et je le dis explicitement dans la
sortie du programme.

C'est une précaution que je n'avais pas prise en M2, dans mon TP n°4 de NLP
multilingue, j'avais conclu « pas de relation entre complexité morphologique et
performance » sur une corrélation calculée sur **cinq** langues, avec un
coefficient de −0,019. Ce n'était pas une conclusion, c'était un artefact du
faible effectif. Je préfère laisser cette erreur documentée plutôt que de la
corriger silencieusement.

---

## Les limites, dites franchement

- Mon corpus fait **32 phrases** au total. Les chiffres n'ont aucune valeur
  absolue.
- Les traductions sont les miennes, donc imparfaites.
- Quatre langues, dont trois indo-européennes, ce n'est pas un échantillon
  typologique sérieux.

**Ce qui est reproductible ici, c'est le mécanisme et le protocole, pas les
nombres.** Le mécanisme, lui, s'observe à toutes les échelles, et se retrouve
identique dans les travaux menés sur les vrais tokeniseurs.

---

## Ce que ce projet m'a appris, au total

La tokenisation est l'endroit où les décisions techniques deviennent des
décisions **politiques** sans que personne ne l'ait décidé.

Choisir un corpus d'entraînement, c'est choisir quelles langues seront bien
traitées. Choisir `|V|`, c'est arbitrer entre coût mémoire et coût de contexte.
Choisir BPE ou WordPiece, c'est choisir quel type d'unité on privilégie.

Et tout cela se produit **avant** que le modèle ne voie la moindre donnée.

---

## Ce qui reste ouvert

Ce projet est terminé. Les prolongements que j'aimerais mener.

- implémenter **Unigram / SentencePiece**, le troisième grand algorithme, qui
  choisit la segmentation la plus probable par programmation dynamique au lieu
  d'un glouton,
- passer au **BPE au niveau octet** (celui de GPT-2), qui supprime totalement le
  problème du hors-vocabulaire,
- mesurer l'effet réel de la fertilité sur la **performance en aval**, c'est-à-dire
  entraîner deux modèles identiques avec deux tokeniseurs différents.
