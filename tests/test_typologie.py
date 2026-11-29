"""
Tests de la version 4 — analyse typologique et équité entre langues.

    python -m tests.test_typologie
"""

from __future__ import annotations

from src.bpe import TokeniseurBPE
from src.typologie import (
    CORPUS_PARALLELE,
    NOMS_GENRES,
    construire_corpus_desequilibre,
    correlation,
    etude_genre_sous_jetons,
    longueur_moyenne_des_mots,
    mesurer_equite,
    profil_typologique,
    type_token_ratio,
)


def _tokeniseur(proportions: dict[str, int], taille: int = 400) -> TokeniseurBPE:
    t = TokeniseurBPE()
    t.entrainer(construire_corpus_desequilibre(proportions), taille_vocabulaire=taille)
    return t


def test_corpus_parallele_bien_aligne() -> None:
    """Toutes les langues doivent avoir le même nombre de phrases."""
    tailles = {len(v) for v in CORPUS_PARALLELE.values()}
    assert len(tailles) == 1, f"corpus non parallèle : {tailles}"


def test_type_token_ratio() -> None:
    assert type_token_ratio(["a b a b"]) == 0.5      # 2 types / 4 tokens
    assert type_token_ratio(["a b c d"]) == 1.0      # tous distincts


def test_ttr_baisse_avec_la_longueur_du_texte() -> None:
    """La limite du TTR que l'énoncé du TP de M2 demandait de discuter."""
    court = type_token_ratio(CORPUS_PARALLELE["francais"][:2])
    long = type_token_ratio(CORPUS_PARALLELE["francais"])
    assert court > long, (court, long)


def test_le_turc_a_le_ttr_le_plus_eleve() -> None:
    """Vérification que le corpus reflète bien la typologie annoncée.

    Le turc est agglutinant : les suffixes s'empilent, donc chaque forme est
    quasi unique. Son TTR doit être le plus élevé du corpus parallèle.
    """
    ttrs = {langue: type_token_ratio(textes)
            for langue, textes in CORPUS_PARALLELE.items()}
    assert max(ttrs, key=ttrs.get) == "turc", ttrs


def test_longueur_des_mots_croissante_avec_la_richesse_morphologique() -> None:
    longueurs = {langue: longueur_moyenne_des_mots(textes)
                 for langue, textes in CORPUS_PARALLELE.items()}
    assert longueurs["anglais"] < longueurs["francais"] < longueurs["turc"]


def test_profil_typologique_complet() -> None:
    profil = profil_typologique(CORPUS_PARALLELE["allemand"])
    assert set(profil) == {"ttr", "longueur_mot", "nb_mots"}
    assert profil["nb_mots"] > 0


def test_construction_du_corpus_desequilibre() -> None:
    corpus = construire_corpus_desequilibre({"anglais": 3, "turc": 1})
    n = len(CORPUS_PARALLELE["anglais"])
    assert len(corpus) == 3 * n + n


def test_prime_vaut_un_pour_la_langue_la_mieux_traitee() -> None:
    mesures = mesurer_equite(_tokeniseur({"anglais": 5, "francais": 5,
                                          "allemand": 5, "turc": 5}))
    primes = [m["prime"] for m in mesures]
    assert abs(min(primes) - 1.0) < 1e-12
    assert all(p >= 1.0 - 1e-12 for p in primes)


def test_le_desequilibre_amplifie_l_inequite() -> None:
    """Le résultat central de cette version.

    Un tokeniseur dominé par l'anglais fait payer une prime bien plus forte aux
    autres langues, et d'autant plus qu'elles sont sous-représentées.
    """
    equilibre = {m["langue"]: m["prime"] for m in
                 mesurer_equite(_tokeniseur({"anglais": 5, "francais": 5,
                                             "allemand": 5, "turc": 5}))}
    desequilibre = {m["langue"]: m["prime"] for m in
                    mesurer_equite(_tokeniseur({"anglais": 40, "francais": 3,
                                                "allemand": 3, "turc": 1}))}

    # L'anglais reste la référence dans les deux cas.
    assert abs(desequilibre["anglais"] - 1.0) < 1e-12
    # Le turc, le plus sous-représenté, voit sa prime exploser.
    assert desequilibre["turc"] > equilibre["turc"] * 2, (
        equilibre["turc"], desequilibre["turc"]
    )
    # Et l'écart maximal se creuse globalement.
    assert max(desequilibre.values()) > max(equilibre.values())


def test_correlation_cas_limites() -> None:
    assert abs(correlation([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-12    # parfaite
    assert abs(correlation([1, 2, 3], [6, 4, 2]) + 1.0) < 1e-12    # inverse
    assert correlation([1, 1, 1], [1, 2, 3]) == 0.0                # variance nulle
    assert correlation([1.0], [2.0]) == 0.0                        # trop peu de points


def test_correlation_fertilite_longueur_positive() -> None:
    """Les langues aux mots longs coûtent plus de jetons — tendance attendue."""
    mesures = mesurer_equite(_tokeniseur({"anglais": 40, "francais": 3,
                                          "allemand": 3, "turc": 1}))
    r = correlation([m["fertilite"] for m in mesures],
                    [m["longueur_mot"] for m in mesures])
    assert r > 0.3, r


def test_corpus_de_noms_equilibre_en_genre() -> None:
    """Sans effectifs comparables, la comparaison des genres n'aurait aucun sens."""
    from collections import Counter

    compte = Counter(genre for _, genre in NOMS_GENRES)
    assert compte["Masc"] == compte["Fem"], compte


def test_etude_genre_produit_les_bonnes_cles() -> None:
    tokeniseur = TokeniseurBPE()
    tokeniseur.entrainer(CORPUS_PARALLELE["francais"] * 10, taille_vocabulaire=300)
    etude = etude_genre_sous_jetons(tokeniseur)
    assert set(etude) == {"Masc", "Fem"}
    for valeurs in etude.values():
        assert set(valeurs) == {"moyenne", "maximum", "part_un_seul_jeton",
                                "effectif"}
        assert valeurs["moyenne"] >= 1.0
        assert 0.0 <= valeurs["part_un_seul_jeton"] <= 1.0


def test_le_feminin_coute_plus_de_sous_jetons() -> None:
    """Reproduction du résultat de mon TP de M1 (mBERT : 1,60 vs 1,44).

    L'explication est morphologique : le féminin français est dérivé
    (étudiant -> étudiante), donc plus long et moins fréquent, donc plus découpé.
    """
    tokeniseur = TokeniseurBPE()
    tokeniseur.entrainer(CORPUS_PARALLELE["francais"] * 10, taille_vocabulaire=300)
    etude = etude_genre_sous_jetons(tokeniseur)
    assert etude["Fem"]["moyenne"] > etude["Masc"]["moyenne"], etude


def executer_tous_les_tests() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    echecs = 0
    for test in tests:
        try:
            test()
            print(f"  [OK]     {test.__name__}")
        except AssertionError as e:
            echecs += 1
            print(f"  [ÉCHEC]  {test.__name__} : {e}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests passés.")
    if echecs:
        raise SystemExit(1)


if __name__ == "__main__":
    print("=== Tests — version 4 : typologie ===\n")
    executer_tous_les_tests()
