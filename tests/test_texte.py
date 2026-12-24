"""Tests unitaires pytest pour brique1_nlp/texte.py (Étudiant 1.1)."""

from pathlib import Path

from brique1_nlp.texte import lire_utf8, normaliser_unicode_arabe, reparer_mojibake


def test_lire_utf8_standard(tmp_path: Path) -> None:
    fichier = tmp_path / "utf8.txt"
    contenu = "Café créé — السلام عليكم\ndef hello():\n    return 'ok'\n"
    fichier.write_text(contenu, encoding="utf-8")
    assert lire_utf8(fichier) == contenu


def test_lire_utf8_avec_bom(tmp_path: Path) -> None:
    fichier = tmp_path / "bom.txt"
    fichier.write_bytes("\ufeffDépôt initialisé".encode("utf-8"))
    assert lire_utf8(fichier) == "Dépôt initialisé"


def test_lire_utf8_repli_cp1252(tmp_path: Path) -> None:
    fichier = tmp_path / "win1252.txt"
    texte = "Résumé — coût : 15 €"
    fichier.write_bytes(texte.encode("cp1252"))
    assert lire_utf8(fichier) == texte


def test_reparer_mojibake_francais() -> None:
    casse = "crÃ©Ã©".encode("utf-8").decode("utf-8")
    assert reparer_mojibake(casse) == "créé"
    assert reparer_mojibake("dÃ©pÃ´t mis Ã\xa0 jour") == "dépôt mis à jour"


def test_reparer_mojibake_presserve_texte_sain() -> None:
    sain = "Le dépôt a été créé à Fès — السلام عليكم!"
    assert reparer_mojibake(sain) == sain


def test_reparer_mojibake_double_encodage() -> None:
    original = "Fichier vérifié : prêt"
    double_casse = (
        original.encode("utf-8")
        .decode("latin-1")
        .encode("utf-8")
        .decode("latin-1")
    )
    assert reparer_mojibake(double_casse) == original


def test_reparer_mojibake_mixte_avec_arabe_valide() -> None:
    mixte = "dÃ©pÃ´t — السلام عليكم"
    assert reparer_mojibake(mixte) == "dépôt — السلام عليكم"


def test_normaliser_unicode_nfkc_accents_decomposes() -> None:
    decompose = "cafe\u0301 pre\u0302t"
    assert normaliser_unicode_arabe(decompose) == "café prêt"


def test_normaliser_unicode_arabe_alif_yaa_tashkeel_tatweel() -> None:
    brut = "أَحْمَدُ إِبْرَاهِيمُ آلَمَ مُستَوى جَمِـــيلٌ"
    attendu = "احمد ابراهيم الم مستوي جميل"
    assert normaliser_unicode_arabe(brut) == attendu


def test_normaliser_unicode_arabe_option_taa_marbouta() -> None:
    assert normaliser_unicode_arabe("مدرسة") == "مدرسة"
    assert normaliser_unicode_arabe("مدرسة", normaliser_taa_marbouta=True) == "مدرسه"


def test_normaliser_unicode_laisse_code_python_intact() -> None:
    code = (
        "def cloturer_ticket(ticket: dict) -> dict:\n"
        "    if ticket.get('statut') != 'ferme':\n"
        "        return {**ticket, 'statut': 'ferme'}\n"
        "    return ticket\n"
    )
    assert normaliser_unicode_arabe(reparer_mojibake(code)) == code
