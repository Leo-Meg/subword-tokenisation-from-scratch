"""
Évaluer un tokeniseur : fertilité, compression, couverture, coût.

Pourquoi ce module
------------------
Dans mon projet de M1, la seule chose que nous mesurions était le **temps
d'exécution** de l'entraînement. C'était déjà utile, mais ça ne dit rien de la
qualité du tokeniseur produit.

Il n'existe pas de métrique unique pour évaluer un tokeniseur, parce qu'un
tokeniseur arbitre entre des objectifs contradictoires :

  * **séquences courtes** — moins de jetons par phrase, donc plus de contexte
    utile et un coût d'inférence plus faible ;
  * **vocabulaire petit** — la matrice de plongements coûte ``|V| × d``
    paramètres, et les jetons rares sont mal estimés ;
  * **couverture** — pouvoir représenter n'importe quel texte ;
  * **unités linguistiquement sensées** — un modèle apprend plus vite si les
    frontières coïncident avec des morphèmes.

Ces objectifs se contredisent deux à deux. Ce module mesure les compromis au
lieu d'en discuter.
"""

from __future__ import annotations

import math
import time
from collections import Counter

from .bpe import FIN_DE_MOT, TokeniseurBPE
from .wordpiece import PREFIXE_CONTINUATION, TokeniseurWordPiece


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #


def fertilite(tokeniseur, textes: list[str]) -> float:
    """Nombre moyen de jetons par mot.

    C'est **la** métrique de référence pour comparer des tokeniseurs, et c'est
    celle qu'utilisent les travaux sur l'équité multilingue (Rust et al., 2021 ;
    Ahia et al., 2023).

    Une fertilité de 1,0 signifie « un mot = un jeton » (impossible en pratique
    sans vocabulaire infini). Une fertilité de 4 signifie que chaque mot coûte
    quatre fois plus cher — en contexte, en calcul, et en argent si l'on paie à
    l'appel d'API.
    """
    nb_jetons = sum(len(tokeniseur.tokeniser(t)) for t in textes)
    nb_mots = sum(len(TokeniseurBPE.pre_segmenter(t)) for t in textes)
    return nb_jetons / max(nb_mots, 1)


def taux_compression(tokeniseur, textes: list[str]) -> float:
    """Caractères par jeton.

    Complémentaire de la fertilité : elle mesure la compression **absolue**,
    indépendamment de la définition du mot. C'est pratique pour comparer des
    langues sans segmentation en mots (chinois, japonais, thaï), où la notion
    de « mot » n'est pas donnée par les espaces.
    """
    nb_caracteres = sum(len(t.replace(" ", "")) for t in textes)
    nb_jetons = sum(len(tokeniseur.tokeniser(t)) for t in textes)
    return nb_caracteres / max(nb_jetons, 1)


def taux_hors_vocabulaire(tokeniseur, textes: list[str]) -> float:
    """Proportion de jetons ``[UNK]`` produits.

    Un tokeniseur en sous-mots devrait afficher 0 % sur du texte de la même
    langue. Tout écart signale soit un caractère jamais vu, soit — pour
    WordPiece — un mot que la plus longue correspondance n'arrive pas à couvrir.
    """
    jetons = [j for t in textes for j in tokeniseur.tokeniser(t)]
    if not jetons:
        return 0.0
    return sum(j == "[UNK]" for j in jetons) / len(jetons)


def couverture_du_vocabulaire(tokeniseur, textes: list[str]) -> float:
    """Proportion du vocabulaire réellement utilisée sur un corpus donné.

    Une couverture faible est un signal d'alerte : on paie des paramètres pour
    des jetons que le modèle ne verra presque jamais, et qui seront donc mal
    estimés. C'est le problème classique du vocabulaire surdimensionné.
    """
    utilises = {j for t in textes for j in tokeniseur.tokeniser(t)}
    return len(utilises) / max(len(tokeniseur.vocabulaire), 1)


def entropie_des_jetons(tokeniseur, textes: list[str]) -> float:
    """Entropie (en bits) de la distribution des jetons produits.

    Interprétation : le nombre de bits qu'il faudrait en moyenne pour coder un
    jeton avec un code optimal. Une entropie élevée signifie que le tokeniseur
    répartit bien la charge entre ses unités ; une entropie basse signale un
    vocabulaire dominé par quelques jetons très fréquents et une longue traîne
    inutilisée.

    C'est un diagnostic que je trouve sous-utilisé : deux tokeniseurs de même
    fertilité peuvent avoir des distributions très différentes.
    """
    compteur = Counter(j for t in textes for j in tokeniseur.tokeniser(t))
    total = sum(compteur.values())
    if total == 0:
        return 0.0
    return -sum((n / total) * math.log2(n / total) for n in compteur.values())


def longueur_moyenne_des_jetons(tokeniseur) -> float:
    """Longueur moyenne (en caractères) des unités du vocabulaire."""
    unites = [
        s.replace(FIN_DE_MOT, "").replace(PREFIXE_CONTINUATION, "")
        for s in tokeniseur.vocabulaire
        if not (s.startswith("[") and s.endswith("]"))
    ]
    unites = [u for u in unites if u]
    return sum(len(u) for u in unites) / max(len(unites), 1)


def evaluer(tokeniseur, textes: list[str]) -> dict[str, float]:
    """Toutes les métriques d'un coup."""
    return {
        "fertilite": fertilite(tokeniseur, textes),
        "compression": taux_compression(tokeniseur, textes),
        "hors_vocabulaire": taux_hors_vocabulaire(tokeniseur, textes),
        "couverture": couverture_du_vocabulaire(tokeniseur, textes),
        "entropie": entropie_des_jetons(tokeniseur, textes),
        "longueur_moyenne": longueur_moyenne_des_jetons(tokeniseur),
        "taille_vocabulaire": float(len(tokeniseur.vocabulaire)),
    }


# --------------------------------------------------------------------------- #
# Balayage de la taille de vocabulaire
# --------------------------------------------------------------------------- #


def balayer_taille_vocabulaire(
    corpus_train: list[str], corpus_test: list[str],
    tailles: list[int], classe=TokeniseurBPE
) -> list[dict[str, float]]:
    """Entraîne un tokeniseur pour chaque taille et mesure tout.

    C'est l'expérience centrale de cette version : elle rend visible le compromis
    entre taille du vocabulaire et longueur des séquences, et elle montre où se
    situe le **rendement décroissant**.
    """
    resultats = []
    for taille in tailles:
        tokeniseur = classe()
        debut = time.perf_counter()
        tokeniseur.entrainer(corpus_train, taille_vocabulaire=taille)
        duree = time.perf_counter() - debut

        mesures = evaluer(tokeniseur, corpus_test)
        mesures["taille_demandee"] = float(taille)
        mesures["duree_entrainement"] = duree
        resultats.append(mesures)
    return resultats


def cout_parametres_plongements(taille_vocabulaire: int, dimension: int = 768) -> int:
    """Nombre de paramètres de la seule matrice de plongements.

    Je l'ajoute parce que c'est le coût qu'on oublie systématiquement en
    discutant de la taille du vocabulaire. Pour BERT base (d = 768) et un
    vocabulaire de 30 000 jetons, cela fait **23 millions** de paramètres, soit
    environ 21 % du modèle. Doubler le vocabulaire, ce n'est pas gratuit.
    """
    return taille_vocabulaire * dimension


def graphique_ascii(x: list[float], y: list[float], titre: str,
                    largeur: int = 52, hauteur: int = 12) -> str:
    """Nuage de points en caractères — pour rester sans dépendance graphique."""
    if not x or not y:
        return ""
    xmin, xmax = min(x), max(x)
    ymin, ymax = min(y), max(y)
    etendue_x = max(xmax - xmin, 1e-12)
    etendue_y = max(ymax - ymin, 1e-12)

    grille = [[" "] * largeur for _ in range(hauteur)]
    for xi, yi in zip(x, y):
        col = int((xi - xmin) / etendue_x * (largeur - 1))
        lig = hauteur - 1 - int((yi - ymin) / etendue_y * (hauteur - 1))
        grille[lig][col] = "*"

    lignes = [f"  {titre}"]
    for i, ligne in enumerate(grille):
        valeur = ymax - i * etendue_y / (hauteur - 1)
        lignes.append(f"  {valeur:8.3f} |{''.join(ligne)}")
    lignes.append("  " + " " * 9 + "+" + "-" * largeur)
    lignes.append(f"  {' ' * 10}{xmin:<.0f}{' ' * (largeur - 10)}{xmax:.0f}")
    return "\n".join(lignes)


if __name__ == "__main__":
    from .bpe import CORPUS_FRANCAIS

    print("=== Évaluer un tokeniseur : les compromis, mesurés ===\n")

    train = CORPUS_FRANCAIS[:20]
    test = CORPUS_FRANCAIS[20:]

    print(f"train : {len(train)} phrases | test : {len(test)} phrases\n")

    # -- 1. Balayage de la taille du vocabulaire ---------------------------- #
    print("--- Effet de la taille du vocabulaire (BPE) ---\n")
    tailles = [80, 120, 200, 300, 450, 600]
    resultats = balayer_taille_vocabulaire(train, test, tailles)

    entete = (f"  {'|V|':>5} | {'fertilité':>9} | {'compr.':>7} | "
              f"{'couv.':>6} | {'entropie':>8} | {'long.moy':>8} | {'durée':>7}")
    print(entete)
    print("  " + "-" * (len(entete) - 2))
    for r in resultats:
        print(f"  {r['taille_vocabulaire']:>5.0f} | {r['fertilite']:>9.3f} | "
              f"{r['compression']:>7.3f} | {r['couverture']:>6.3f} | "
              f"{r['entropie']:>8.3f} | {r['longueur_moyenne']:>8.2f} | "
              f"{r['duree_entrainement']:>6.2f}s")

    print()
    print(graphique_ascii(
        [r["taille_vocabulaire"] for r in resultats],
        [r["fertilite"] for r in resultats],
        "fertilité (jetons/mot) en fonction de |V|",
    ))

    # -- 2. Le rendement décroissant ---------------------------------------- #
    print("\n--- Le rendement décroissant, chiffré ---\n")
    print(f"  {'de |V| à |V|':>16} | {'gain de fertilité':>18} | "
          f"{'jetons ajoutés':>15} | {'gain par jeton':>15}")
    print("  " + "-" * 74)
    for i in range(1, len(resultats)):
        avant, apres = resultats[i - 1], resultats[i]
        gain = avant["fertilite"] - apres["fertilite"]
        ajoutes = apres["taille_vocabulaire"] - avant["taille_vocabulaire"]
        print(f"  {avant['taille_vocabulaire']:>6.0f} -> {apres['taille_vocabulaire']:<6.0f} | "
              f"{gain:>18.4f} | {ajoutes:>15.0f} | {gain / ajoutes:>15.6f}")

    # -- 3. Le coût caché du vocabulaire ------------------------------------ #
    print("\n--- Ce que coûte un gros vocabulaire (matrice de plongements) ---\n")
    print(f"  {'|V|':>8} | {'paramètres (d=768)':>20} | {'part de BERT base':>18}")
    print("  " + "-" * 52)
    TAILLE_BERT = 110_000_000
    for taille in (8_000, 30_000, 50_000, 100_000, 250_000):
        cout = cout_parametres_plongements(taille)
        print(f"  {taille:>8,} | {cout:>20,} | {100 * cout / TAILLE_BERT:>17.1f} %")
    print("\n  Le vocabulaire de 250 000 jetons de certains modèles multilingues")
    print("  représente à lui seul près de deux fois la taille totale de BERT base.")

    # -- 4. BPE contre WordPiece sur toutes les métriques -------------------- #
    print("\n--- BPE contre WordPiece, toutes métriques ---\n")
    bpe = TokeniseurBPE()
    bpe.entrainer(train, taille_vocabulaire=300)
    wp = TokeniseurWordPiece()
    wp.entrainer(train, taille_vocabulaire=300)

    mesures_bpe = evaluer(bpe, test)
    mesures_wp = evaluer(wp, test)

    print(f"  {'métrique':>18} | {'BPE':>10} | {'WordPiece':>10}")
    print("  " + "-" * 44)
    for cle in ("fertilite", "compression", "hors_vocabulaire", "couverture",
                "entropie", "longueur_moyenne"):
        print(f"  {cle:>18} | {mesures_bpe[cle]:>10.3f} | {mesures_wp[cle]:>10.3f}")

    print(
        "\nComment lire tout ça\n"
        "--------------------\n"
        "* La fertilité baisse quand |V| augmente, mais de moins en moins vite.\n"
        "  Le tableau du rendement décroissant chiffre exactement ce « de moins\n"
        "  en moins » : c'est là qu'on décide où s'arrêter.\n"
        "\n"
        "* La couverture chute quand |V| augmente : on paie des paramètres pour\n"
        "  des jetons jamais vus. C'est l'argument que la fertilité seule cache.\n"
        "\n"
        "* Le coût en paramètres est linéaire en |V| et se compte en dizaines de\n"
        "  millions. Choisir |V| n'est pas un réglage cosmétique, c'est un\n"
        "  arbitrage architectural.\n"
        "\n"
        "* Aucune de ces métriques ne dit si les unités sont linguistiquement\n"
        "  sensées. C'est l'objet de la version 4."
    )
