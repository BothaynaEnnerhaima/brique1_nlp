import json
import pytest
from brique1_nlp.moteur_iliacode import ROUTES, appel_tests

PATH = "tests/test_total.py"
RAW = json.dumps(dict(type="outil",nom="lancer_tests",args=dict(fichier_test=PATH)))


def test_outil_brut_et_balise():
    for texte in (RAW, "```json\n" + RAW + "\n```"):
        assert json.loads(appel_tests(texte, PATH)) == json.loads(RAW)


@pytest.mark.parametrize("texte", [RAW.replace("lancer_tests","pytest"),
    RAW.replace("total","autre"), "Voici " + RAW, RAW + RAW,
    RAW.replace("{", '{"nom":"autre",', 1), "null", "[]"])
def test_rejet(texte):
    with pytest.raises(ValueError):
        appel_tests(texte, PATH)


def test_chemin_hors_tests():
    with pytest.raises(ValueError):
        appel_tests(RAW, "../" + PATH)


def test_routes():
    assert ROUTES == dict(fonction="V1",tests="V2",explication="V1",agent_outil="V1")
