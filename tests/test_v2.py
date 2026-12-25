import json
from pathlib import Path

from brique1_nlp.darija_norm import canonicaliser_darija
from brique1_nlp.preparer_v2 import selection
from brique1_nlp.regler_temperatures import valider_json_agent
from brique1_nlp.evaluer_jeu_test import evaluer_tests


def test_sortie_json_brute():
    raw = '{"type":"outil","nom":"lancer_tests","args":{}}'
    assert valider_json_agent(raw)
    assert not valider_json_agent("```json\n" + raw + "\n```")


def test_collecte_invalide_ne_detecte_pas_un_bug(monkeypatch):
    from types import SimpleNamespace
    for rc in (0, 1, 2, 3, 4, 5):
        codes = iter((0, rc))
        monkeypatch.setattr("subprocess.run", lambda *a, **kw: SimpleNamespace(returncode=next(codes)))
        assert evaluer_tests("def test_x(): pass", "", "", "m") == (True, rc == 1)


def test_wash_contextuel():
    assert canonicaliser_darija("wash kayn chi mochkil") == "wach kayn chi mochkil"
    assert canonicaliser_darija("wash bghiti `wash had` ?") == "wach bghiti `wash had` ?"
    for value in ("wash the dishes", "wash.py", "wash_flag", "washData", "Please wash it"):
        assert canonicaliser_darija(value) == value


def test_selection_v2():
    data = selection()
    assert data == selection()
    assert 150 <= len(data) <= 300
    for chat in data:
        assert [m['role'] for m in chat] == ['system', 'user', 'assistant']
        assert all(m['content'].strip() for m in chat)


def test_notebook_v2():
    path = Path(__file__).resolve().parents[1] / 'B1_V2.ipynb'
    cells = json.loads(path.read_text(encoding='utf8'))['cells']
    import base64
    import zlib
    import ast
    tree = ast.parse(''.join(cells[1]['source']))
    blobs = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
             and isinstance(n.value, str) and len(n.value)>1000]
    assert len(blobs) == 1
    assert json.loads(zlib.decompress(base64.b64decode(blobs[0]))) == selection()
    for cell in cells[1:]:
        compile(''.join(cell['source']), str(path), 'exec')
