"""Tests unitaires pytest pour darija_norm.py, preprocess.py et artefacts Brique 1."""

import json
from pathlib import Path

from brique1_nlp.darija_norm import canonicaliser_darija
from brique1_nlp.extend_vocab_darija import (
    apprendre_fusions_bpe_darija,
    charger_et_nettoyer_corpus,
)
from brique1_nlp.preprocess import estimer_fertilite, preprocess
from brique1_nlp.regler_temperatures import (
    extraire_code_python,
    tester_fonction_code as _tester_fonction_code,
    valider_fichier_reglages,
    valider_json_agent,
)

BRIQUE1_DIR = Path(__file__).resolve().parent.parent


def test_canonicaliser_darija_quatre_regles() -> None:
    assert canonicaliser_darija("Wach waaach WAAACH") == "wach wach wach"
    assert canonicaliser_darija("mashi kifash") == "machi kifach"
    assert canonicaliser_darija("\u0628\u0632\u0651\u0627\u0641") == "\u0628\u0632\u0627\u0641"


def test_canonicaliser_darija_garde_francais_et_anglais() -> None:
    for phrase in (
        "Please wash the data, this is fine.",
        "Click the dial button",
        "La version fine du modèle",
        "Visit www.example.com",
    ):
        assert canonicaliser_darija(phrase) == phrase


def test_canonicaliser_darija_protege_code_et_chemins() -> None:
    entree = (
        "wash t9der tchouf `cloturer_ticket` f tickets/validation.py "
        "w test_validation.py m3a getTicketById w USE_MOCKS ?"
    )
    sortie = canonicaliser_darija(entree)
    assert sortie.startswith("wash t9der tchouf `cloturer_ticket`")
    assert "tickets/validation.py" in sortie
    assert "test_validation.py" in sortie
    assert "getTicketById" in sortie
    assert "USE_MOCKS" in sortie


def test_canonicaliser_darija_protege_bloc_code_python() -> None:
    texte = (
        "salammmm wash had l code mzyan:\n"
        "```python\n"
        "def wash_flag(kifash: str) -> str:\n"
        "    # comment salammmm\n"
        "    return 'moshkil'\n"
        "```\n"
        "chokrane bezzaf!"
    )
    sortie = canonicaliser_darija(texte)
    assert "salam wash had l code mzyan:" in sortie
    assert "def wash_flag(kifash: str) -> str:" in sortie
    assert "    # comment salammmm" in sortie
    assert "    return 'moshkil'" in sortie
    assert "chokrane bezzaf!" in sortie


def test_canonicaliser_darija_ne_casse_pas_mots_anglais_avec_sh() -> None:
    phrase = "Run bash shell script and check hash after push without crash."
    assert canonicaliser_darija(phrase) == phrase


def test_preprocess_contrat_formats_txt() -> None:
    res = preprocess("dÃ©pÃ´t : wash kifash `cloturer_ticket` ?")
    assert set(res.keys()) == {"texte_propre", "texte_canonicalise", "fertilite_estimee"}
    assert "dépôt" in res["texte_propre"]
    assert "wash kifach `cloturer_ticket`" in res["texte_canonicalise"]
    assert isinstance(res["fertilite_estimee"], float)
    assert res["fertilite_estimee"] > 0.0


def test_estimer_fertilite_avec_mock_tokenizer() -> None:
    class FakeTokenizer:
        def encode(self, texte: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(texte.split()) * 2))

    assert estimer_fertilite("un deux trois", tokenizer=FakeTokenizer()) == 2.0
    assert estimer_fertilite("") == 0.0


def test_extend_vocab_bpe_candidats() -> None:
    corpus = charger_et_nettoyer_corpus()
    candidats = apprendre_fusions_bpe_darija(corpus, nb_tokens=399)
    assert len(candidats) == 399
    assert len(set(candidats)) == 399


def test_reglages_json_valide() -> None:
    data = valider_fichier_reglages(BRIQUE1_DIR / "reglages.json")
    assert data["agent_outil"]["temperature"] <= 0.2
    assert data["fonction"]["temperature"] <= 0.5


def test_dataset_sft_iliacode_valide() -> None:
    path = BRIQUE1_DIR / "dataset_sft_iliacode.jsonl"
    lignes = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 150 <= len(lignes) <= 500
    for ligne in lignes:
        rec = json.loads(ligne)
        assert "<|im_start|>user\n" in rec["text"]
        assert "<|im_start|>assistant\n" in rec["text"]
        assert rec["text"].endswith("<|im_end|>")
        if rec["type"] == "agent_outil":
            assert valider_json_agent(rec["messages"][2]["content"])


def test_regler_temperatures_helpers() -> None:
    code = extraire_code_python("Voici:\n```python\ndef add(a, b):\n    return a + b\n```")
    assert _tester_fonction_code(code, "assert add(2, 3) == 5")
    assert valider_json_agent('{"type": "reponse", "texte": "ok", "sources": ["a.py:1-2"]}')
    assert not valider_json_agent('{"type": "outil", "nom": "rm_rf", "args": {}}')


def test_fusions_darija_respectent_les_paires_protegees() -> None:
    import pytest

    tokenizers = pytest.importorskip("tokenizers")
    from brique1_nlp.extend_vocab_darija import apprendre_fusions

    backend = tokenizers.Tokenizer(
        tokenizers.models.BPE(vocab={c: i for i, c in enumerate("abcd")}, merges=[])
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fusions = apprendre_fusions(backend, ["abab abab cd cd cd"], 5, {("c", "d")})
    assert ("a", "b") in fusions
    assert ("c", "d") not in fusions


def test_identifiants_deplaces_sont_detectes() -> None:
    import pytest

    from brique1_nlp.extend_vocab_darija import verifier_identifiants

    class Faux:
        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

    verifier_identifiants(Faux({"<s>": 1}), Faux({"<s>": 1, "ab": 2}))
    with pytest.raises(ValueError):
        verifier_identifiants(Faux({"<s>": 1}), Faux({"<s>": 2, "ab": 1}))
