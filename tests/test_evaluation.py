"""
Tests de la version 3 — métriques d'évaluation d'un tokeniseur.

    python -m tests.test_evaluation
"""

from __future__ import annotations

from src.bpe import CORPUS_FRANCAIS, TokeniseurBPE
from src.evaluation import (
    balayer_taille_vocabulaire,
    cout_parametres_plongements,
    couverture_du_vocabulaire,
    entropie_des_jetons,
    evaluer,
    fertilite,
    taux_compression,
    taux_hors_vocabulaire,
)


def _bpe(taille: int = 300, corpus=None) -> TokeniseurBPE:
    t = TokeniseurBPE()
    t.entrainer(corpus or CORPUS_FRANCAIS, taille_vocabulaire=taille)
    return t


class TokeniseurIdentite:
    """Tokeniseur de référence : un mot = un jeton. Fertilité exactement 1,0."""

    vocabulaire = ["[UNK]"]

    def tokeniser(self, texte: str) -> list[str]:
        return TokeniseurBPE.pre_segmenter(texte)


def test_fertilite_vaut_un_pour_un_mot_un_jeton() -> None:
    assert abs(fertilite(TokeniseurIdentite(), ["le chat dort"]) - 1.0) < 1e-12


def test_fertilite_augmente_quand_le_vocabulaire_diminue() -> None:
    """Propriété fondamentale : le vocabulaire achète de la compression."""
    petit = fertilite(_bpe(100), CORPUS_FRANCAIS)
    grand = fertilite(_bpe(500), CORPUS_FRANCAIS)
    assert petit > grand, (petit, grand)


def test_fertilite_toujours_superieure_ou_egale_a_un() -> None:
    """Un tokeniseur en sous-mots ne peut pas faire moins d'un jeton par mot."""
    for taille in (100, 300, 500):
        assert fertilite(_bpe(taille), CORPUS_FRANCAIS) >= 1.0


def test_compression_et_fertilite_evoluent_en_sens_inverse() -> None:
    petit, grand = _bpe(100), _bpe(500)
    assert fertilite(petit, CORPUS_FRANCAIS) > fertilite(grand, CORPUS_FRANCAIS)
    assert taux_compression(petit, CORPUS_FRANCAIS) < taux_compression(grand, CORPUS_FRANCAIS)


def test_pas_de_hors_vocabulaire_sur_la_meme_langue() -> None:
    """Un BPE bien entraîné ne doit produire aucun [UNK] sur son propre corpus."""
    assert taux_hors_vocabulaire(_bpe(300), CORPUS_FRANCAIS) == 0.0


def test_hors_vocabulaire_detecte_les_caracteres_inconnus() -> None:
    assert taux_hors_vocabulaire(_bpe(300), ["漢字 テスト"]) > 0.0


def test_couverture_diminue_quand_le_vocabulaire_grandit() -> None:
    """L'argument que la fertilité seule cache : on paie des jetons inutilisés."""
    petit = couverture_du_vocabulaire(_bpe(100), CORPUS_FRANCAIS[:5])
    grand = couverture_du_vocabulaire(_bpe(500), CORPUS_FRANCAIS[:5])
    assert petit > grand, (petit, grand)
    assert 0.0 <= grand <= 1.0


def test_entropie_positive_et_bornee() -> None:
    """L'entropie est comprise entre 0 et log2 du nombre de jetons distincts."""
    import math

    tokeniseur = _bpe(300)
    textes = CORPUS_FRANCAIS
    h = entropie_des_jetons(tokeniseur, textes)
    distincts = len({j for t in textes for j in tokeniseur.tokeniser(t)})
    assert 0.0 < h <= math.log2(distincts) + 1e-9


def test_entropie_nulle_pour_un_jeton_unique() -> None:
    class UnSeulJeton:
        vocabulaire = ["a"]

        def tokeniser(self, texte: str) -> list[str]:
            return ["a"] * len(texte.split())

    assert entropie_des_jetons(UnSeulJeton(), ["a b c"]) == 0.0


def test_cout_des_plongements_est_lineaire() -> None:
    assert cout_parametres_plongements(30_000, 768) == 30_000 * 768
    assert (cout_parametres_plongements(60_000, 768)
            == 2 * cout_parametres_plongements(30_000, 768))


def test_balayage_produit_toutes_les_metriques() -> None:
    resultats = balayer_taille_vocabulaire(
        CORPUS_FRANCAIS[:20], CORPUS_FRANCAIS[20:], [100, 200]
    )
    assert len(resultats) == 2
    for r in resultats:
        for cle in ("fertilite", "compression", "couverture", "entropie",
                    "duree_entrainement", "taille_vocabulaire"):
            assert cle in r
        assert r["duree_entrainement"] > 0


def test_rendement_decroissant() -> None:
    """Le résultat central de cette version.

    Chaque jeton ajouté au vocabulaire fait gagner de moins en moins de
    fertilité. C'est ce qui permet de décider où s'arrêter.
    """
    resultats = balayer_taille_vocabulaire(
        CORPUS_FRANCAIS[:20], CORPUS_FRANCAIS[20:], [80, 160, 320, 480]
    )
    gains_par_jeton = []
    for i in range(1, len(resultats)):
        avant, apres = resultats[i - 1], resultats[i]
        gain = avant["fertilite"] - apres["fertilite"]
        ajoutes = apres["taille_vocabulaire"] - avant["taille_vocabulaire"]
        if ajoutes > 0:
            gains_par_jeton.append(gain / ajoutes)

    assert all(g > 0 for g in gains_par_jeton), gains_par_jeton
    assert gains_par_jeton[0] > gains_par_jeton[-1], gains_par_jeton


def test_evaluer_renvoie_tout() -> None:
    mesures = evaluer(_bpe(300), CORPUS_FRANCAIS)
    attendues = {"fertilite", "compression", "hors_vocabulaire", "couverture",
                 "entropie", "longueur_moyenne", "taille_vocabulaire"}
    assert set(mesures) == attendues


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
    print("=== Tests — version 3 : évaluation ===\n")
    executer_tous_les_tests()
