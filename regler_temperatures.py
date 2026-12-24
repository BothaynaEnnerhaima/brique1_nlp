"""Calibration scientifique des températures par type de demande -> reglages.json.

Brique 1 (Étudiant 1.5) — module ``brique1_nlp/regler_temperatures.py``.

Évalue les 4 types de demandes d'ILIACode :
1. ``fonction``    : T ∈ {0.0, 0.2, 0.5} via tests unitaires automatiques (pass@1).
2. ``tests``       : T ∈ {0.2, 0.6, 0.8} (passe sur bon code + attrape un bug muté).
3. ``explication`` : T ∈ {0.2, 0.7} (métriques lisibilité/citations + export comparaison humaine).
4. ``agent_outil`` : T ∈ {0.0, 0.1, 0.3} (taux de JSON strict valide selon le schéma B4).

Modes d'utilisation :
- Vérification locale (sans GPU ni serveur) :
    python -m brique1_nlp.regler_temperatures --verifier
- Calibration sur serveur vLLM (Colab / B2) :
    python -m brique1_nlp.regler_temperatures --api-url https://xxx/v1 --api-key "$CLE_ILIACODE"
- Calibration directe sur modèle Hugging Face (Colab Pro GPU) :
    python -m brique1_nlp.regler_temperatures --model-path ./moteur_darija
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

REGLAGES_PATH = Path(__file__).resolve().parent / "reglages.json"
RAPPORT_PATH = Path(__file__).resolve().parent / "rapport_temperatures.json"

DEFAULT_REGLAGES: dict[str, dict[str, Any]] = {
    "fonction": {"temperature": 0.2, "top_p": 0.95, "max_tokens": 512},
    "tests": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 768},
    "explication": {"temperature": 0.7, "top_p": 0.90, "max_tokens": 512},
    "agent_outil": {"temperature": 0.1, "top_p": 0.95, "max_tokens": 256},
}

GRILLES_TEMPERATURES: dict[str, list[float]] = {
    "fonction": [0.0, 0.2, 0.5],
    "tests": [0.2, 0.6, 0.8],
    "explication": [0.2, 0.7],
    "agent_outil": [0.0, 0.1, 0.3],
}

# --- Jeux de calibration figés ---

TACHES_FONCTION: list[dict[str, str]] = [
    {
        "nom": "est_palindrome",
        "prompt": "Écris uniquement la fonction Python `est_palindrome(texte: str) -> bool` ignorant la casse, les espaces et la ponctuation.",
        "tests": "assert est_palindrome('Kayak')\nassert est_palindrome('Esope reste ici et se repose')\nassert not est_palindrome('python')",
    },
    {
        "nom": "calculer_tva",
        "prompt": "Écris uniquement la fonction Python `calculer_tva(montant_ht: float, taux: float = 0.2) -> float` qui lève ValueError si montant_ht < 0 ou taux < 0, arrondie à 2 décimales.",
        "tests": "assert calculer_tva(100.0) == 120.0\nassert calculer_tva(50.0, 0.1) == 55.0\ntry:\n    calculer_tva(-1.0)\n    raise AssertionError('attendu ValueError')\nexcept ValueError:\n    pass",
    },
    {
        "nom": "fusionner_intervalles",
        "prompt": "Écris uniquement la fonction Python `fusionner_intervalles(intervalles: list[tuple[int, int]]) -> list[tuple[int, int]]` qui fusionne les intervalles qui se chevauchent.",
        "tests": "assert fusionner_intervalles([(1,3),(2,6),(8,10)]) == [(1,6),(8,10)]\nassert fusionner_intervalles([]) == []",
    },
    {
        "nom": "compter_mots",
        "prompt": "Écris uniquement la fonction Python `compter_mots(texte: str) -> dict[str, int]` insensible à la casse (mots alphanumériques).",
        "tests": "assert compter_mots('Chat chat chien!') == {'chat': 2, 'chien': 1}\nassert compter_mots('') == {}",
    },
    {
        "nom": "moyenne_ponderee",
        "prompt": "Écris uniquement la fonction Python `moyenne_ponderee(valeurs: list[float], poids: list[float]) -> float` levant ValueError si listes vides, tailles différentes ou somme des poids <= 0.",
        "tests": "assert round(moyenne_ponderee([10, 20], [1, 3]), 2) == 17.5\ntry:\n    moyenne_ponderee([10], [0])\n    raise AssertionError('attendu ValueError')\nexcept ValueError:\n    pass",
    },
    {
        "nom": "decouper_lots",
        "prompt": "Écris uniquement la fonction Python `decouper_lots(elements: list, taille: int) -> list[list]` levant ValueError si taille <= 0.",
        "tests": "assert decouper_lots([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]\nassert decouper_lots([], 3) == []",
    },
    {
        "nom": "normaliser_slug",
        "prompt": "Écris uniquement la fonction Python `normaliser_slug(titre: str) -> str` qui produit un slug minuscule séparé par tirets sans accents ni caractères spéciaux.",
        "tests": "assert normaliser_slug('Café & Code 2026!') == 'cafe-code-2026'\nassert normaliser_slug('  Hello   World  ') == 'hello-world'",
    },
    {
        "nom": "filtrer_uniques",
        "prompt": "Écris uniquement la fonction Python `filtrer_uniques(items: list) -> list` qui retire les doublons en conservant l'ordre initial.",
        "tests": "assert filtrer_uniques([3,1,2,1,3,4]) == [3,1,2,4]\nassert filtrer_uniques([]) == []",
    },
    {
        "nom": "est_email_valide",
        "prompt": "Écris uniquement la fonction Python `est_email_valide(email: str) -> bool` vérifiant la présence d'un `@`, un domaine avec point, sans espaces.",
        "tests": "assert est_email_valide('dev@iliacode.ma')\nassert not est_email_valide('dev@localhost')\nassert not est_email_valide('pas un email')",
    },
    {
        "nom": "cloturer_avec_motif",
        "prompt": "Écris uniquement la fonction Python `cloturer_avec_motif(ticket: dict, motif: str) -> dict` qui lève ValueError si motif vide, et retourne une copie avec statut='ferme' et motif nettoyé.",
        "tests": "t = {'id': 1, 'statut': 'ouvert'}\nr = cloturer_avec_motif(t, '  resolu  ')\nassert r['statut'] == 'ferme' and r['motif'] == 'resolu' and t['statut'] == 'ouvert'",
    },
]

TACHES_TESTS: list[dict[str, str]] = [
    {
        "nom": "appliquer_remise",
        "prompt": "Écris des tests pytest pour `appliquer_remise(prix, pct)` (0 <= pct <= 100, sinon ValueError). Importe-la directement sans la redéfinir.",
        "code_bon": "def appliquer_remise(prix: float, pct: float) -> float:\n    if prix < 0 or not (0 <= pct <= 100):\n        raise ValueError('parametres invalides')\n    return round(prix * (1 - pct / 100.0), 2)\n",
        "code_bug": "def appliquer_remise(prix: float, pct: float) -> float:\n    return round(prix * (1 - pct / 100.0), 2)\n",
    },
    {
        "nom": "diviser_sur",
        "prompt": "Écris des tests pytest pour `diviser_sur(a, b)` qui lève ZeroDivisionError si b == 0. Importe-la directement sans la redéfinir.",
        "code_bon": "def diviser_sur(a: float, b: float) -> float:\n    if b == 0:\n        raise ZeroDivisionError('division par zero')\n    return a / b\n",
        "code_bug": "def diviser_sur(a: float, b: float) -> float:\n    if b == 0:\n        return 0.0\n    return a / b\n",
    },
    {
        "nom": "verifier_solde",
        "prompt": "Écris des tests pytest pour `verifier_solde(solde, retrait)` qui retourne le nouveau solde ou lève ValueError si retrait > solde ou <= 0.",
        "code_bon": "def verifier_solde(solde: float, retrait: float) -> float:\n    if retrait <= 0 or retrait > solde:\n        raise ValueError('retrait invalide')\n    return solde - retrait\n",
        "code_bug": "def verifier_solde(solde: float, retrait: float) -> float:\n    if retrait <= 0:\n        raise ValueError('retrait invalide')\n    return solde - retrait\n",
    },
]

TACHES_EXPLICATION: list[dict[str, str]] = [
    {
        "lang": "fr",
        "prompt": "Explique clairement cette fonction en citant `utils/math.py:1-5` :\n```python\ndef clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n```",
    },
    {
        "lang": "darija",
        "prompt": "3afak chre7 liya b darija w b wadou7 had l fonction (`cache.py:1-4`) :\n```python\ndef get_or_set(d, k, fn):\n    if k not in d: d[k] = fn()\n    return d[k]\n```",
    },
    {
        "lang": "fr",
        "prompt": "Pourquoi utiliser `with open(...)` plutôt que `open()` seul ? Cite `io_helpers.py:10-14`.",
    },
    {
        "lang": "darija",
        "prompt": "wach t9der tchre7 l far9 bin `is` w `==` f python b darija ? 3ti exemple sghir.",
    },
]

TACHES_AGENT: list[str] = [
    'Tu dois répondre UNIQUEMENT en JSON valide: {"type": "outil", "nom": "<outil>", "args": {...}} ou {"type": "reponse", "texte": "...", "sources": [...]}. Demande: cherche la fonction de calcul TVA dans le dépôt.',
    'Réponds UNIQUEMENT en JSON valide: {"type": "outil", "nom": "<outil>", "args": {...}}. Demande: lance les tests de tests/test_calcul.py.',
    'Réponds UNIQUEMENT en JSON valide: {"type": "outil", "nom": "<outil>", "args": {...}}. Demande: lis les lignes 10 à 30 du fichier app/service.py.',
    'Réponds UNIQUEMENT en JSON valide: {"type": "reponse", "texte": "...", "sources": [...]}. Demande: dis-moi en une phrase que tout fonctionne avec la source app/main.py:1-5.',
]

OUTILS_AUTORISES = {
    "chercher_dans_depot",
    "lire_fichier",
    "lancer_tests",
    "analyser_code",
    "proposer_correction",
}


_LISTE_OUTILS = ", ".join(sorted(OUTILS_AUTORISES))
TACHES_AGENT = [
    p.replace('"<outil>"', '"<un outil de la liste>"') + f" Outils autorisés : {_LISTE_OUTILS}."
    for p in TACHES_AGENT
]
for _t in TACHES_TESTS:
    _t["prompt"] += (
        f" Le module s'appelle `{_t['nom']}` et `from {_t['nom']} import *` est déjà ajouté : "
        "n'écris aucun import de ce module et ne redéfinis pas la fonction."
    )


def extraire_code_python(reponse: str) -> str:
    """Extrait le premier bloc ```python ... ``` (ou retourne la réponse brute)."""
    match = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", reponse, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return reponse.strip()


def tester_fonction_code(code: str, tests_code: str, timeout: int = 5) -> bool:
    """Exécute le code généré suivi de ses assertions dans un sous-processus isolé."""
    script = f"from typing import *\nimport re, unicodedata\n\n{code}\n\n{tests_code}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)
    try:
        res = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


def tester_suite_pytest_mutation(
    tests_gen: str, code_bon: str, code_bug: str, nom_module: str, timeout: int = 10
) -> bool:
    """Vérifie qu'un test généré PASSE sur le code sain ET ÉCHOUE sur le code muté."""
    def _run_case(impl_code: str) -> int:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / f"{nom_module}.py").write_text(impl_code, encoding="utf-8")
            test_content = f"import pytest\nfrom {nom_module} import *\n\n{tests_gen}\n"
            test_file = tmp_path / f"test_{nom_module}.py"
            test_file.write_text(test_content, encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(test_file)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return res.returncode

    try:
        rc_bon = _run_case(code_bon)
        rc_bug = _run_case(code_bug)
        return rc_bon == 0 and rc_bug != 0
    except subprocess.TimeoutExpired:
        return False


def valider_json_agent(texte: str) -> bool:
    """Vérifie que la sortie respecte strictement le schéma JSON agent de la Brique 4."""
    brut = texte.strip()
    if brut.startswith("```"):
        brut = re.sub(r"^```(?:json)?\s*|\s*```$", "", brut, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(brut)
    except json.JSONDecodeError:
        return False
    if not isinstance(obj, dict):
        return False
    if obj.get("type") == "outil":
        return (
            isinstance(obj.get("nom"), str)
            and obj["nom"] in OUTILS_AUTORISES
            and isinstance(obj.get("args"), dict)
        )
    if obj.get("type") == "reponse":
        return isinstance(obj.get("texte"), str) and isinstance(obj.get("sources"), list)
    return False


def score_explication_heuristique(reponse: str, prompt: str) -> float:
    """Score indicatif (0-1) pour pré-trier les explications avant relecture humaine."""
    mots = reponse.split()
    if len(mots) < 15:
        return 0.0
    score = 0.3
    if 30 <= len(mots) <= 220:
        score += 0.25
    # Bonus diversité lexicale
    diversite = len(set(m.lower() for m in mots)) / len(mots)
    score += min(0.25, diversite * 0.35)
    # Bonus présence d'une référence fichier:lignes si demandée
    if ".py:" in prompt and re.search(r"[\w/]+\.py:\d+", reponse):
        score += 0.2
    elif ".py:" not in prompt and ("```" in reponse or "ex" in reponse.lower()):
        score += 0.2
    return round(min(1.0, score), 3)


def make_openai_generator(api_url: str, api_key: str, model: str) -> Callable[[str, float, float, int], str]:
    """Construit un générateur HTTP compatible vLLM / OpenAI."""
    import requests

    endpoint = api_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _gen(prompt: str, temperature: float, top_p: float, max_tokens: int) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    return _gen


def make_hf_generator(model_path: str, lora_path: str = "") -> Callable[[str, float, float, int], str]:
    """Construit un générateur local Hugging Face (idéal sur Colab Pro GPU)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    def _gen(prompt: str, temperature: float, top_p: float, max_tokens: int) -> str:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return _gen


N_ESSAIS = 3  # répétitions par tâche quand T > 0 (réduit le hasard)


def _prompt(tache: Any) -> str:
    return tache["prompt"] if isinstance(tache, dict) else tache


def _mesurer(generer, taches, temp, top_p, max_tokens, evaluer) -> float:
    """Taux moyen de réussite (0-1). T = 0 est déterministe : un seul essai suffit."""
    total, essais = 0.0, 0
    for tache in taches:
        for _ in range(1 if temp == 0.0 else N_ESSAIS):
            rep = generer(_prompt(tache), temp, top_p, max_tokens)
            total += float(evaluer(tache, rep))
            essais += 1
    return round(total / max(1, essais), 3)


def _meilleur(scores: dict[str, float], defaut: float, marge: float = 0.05) -> float:
    """Meilleure température mesurée. Si la valeur du guide est à moins de `marge` du meilleur
    score, on la garde (égalité statistique). Sinon, les mesures l'emportent."""
    best = max(scores, key=lambda k: scores[k])
    if scores.get(str(defaut), -1.0) >= scores[best] - marge:
        return defaut
    return float(best)


def calibrer_tout(
    generer: Callable[[str, float, float, int], str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Exécute la grille de calibration sur les 4 types de demandes."""
    reglages = json.loads(json.dumps(DEFAULT_REGLAGES))
    rapport: dict[str, Any] = {"details": {}, "comparaisons_explication": [], "decisions": {}}

    def faire(cle, taches, top_p, max_tokens, evaluer):
        scores = {
            str(t): _mesurer(generer, taches, t, top_p, max_tokens, evaluer)
            for t in GRILLES_TEMPERATURES[cle]
        }
        defaut = DEFAULT_REGLAGES[cle]["temperature"]
        reglages[cle]["temperature"] = _meilleur(scores, defaut)
        rapport["details"][cle] = scores
        rapport["decisions"][cle] = {"defaut_guide": defaut, "choisi": reglages[cle]["temperature"]}

    faire("fonction", TACHES_FONCTION, 0.95, 512,
          lambda tc, r: tester_fonction_code(extraire_code_python(r), tc["tests"]))
    faire("tests", TACHES_TESTS, 0.95, 768,
          lambda tc, r: tester_suite_pytest_mutation(
              extraire_code_python(r), tc["code_bon"], tc["code_bug"], tc["nom"]))
    faire("agent_outil", TACHES_AGENT, 0.95, 256, lambda tc, r: valider_json_agent(r))

    # Explication : score heuristique indicatif + export pour RELECTURE HUMAINE (le guide l'exige).
    scores_exp: dict[str, float] = {}
    for temp in GRILLES_TEMPERATURES["explication"]:
        total = 0.0
        for tache in TACHES_EXPLICATION:
            rep = generer(tache["prompt"], temp, 0.90, 512)
            total += score_explication_heuristique(rep, tache["prompt"])
            rapport["comparaisons_explication"].append(
                {"lang": tache["lang"], "temperature": temp, "prompt": tache["prompt"], "reponse": rep}
            )
        scores_exp[str(temp)] = round(total / len(TACHES_EXPLICATION), 3)
    rapport["details"]["explication"] = scores_exp
    rapport["decisions"]["explication"] = {
        "defaut_guide": DEFAULT_REGLAGES["explication"]["temperature"],
        "choisi": reglages["explication"]["temperature"],
        "note": "Choix final par relecture humaine de comparaisons_explication (FR vs darija).",
    }
    return reglages, rapport


def valider_fichier_reglages(path: Path = REGLAGES_PATH) -> dict[str, dict[str, Any]]:
    """Vérifie le format exact de ``reglages.json`` exigé par B2, B4 et B6."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cles_requises = {"fonction", "tests", "explication", "agent_outil"}
    assert set(data.keys()) == cles_requises, f"Clés invalides : {set(data.keys())}"
    for cle, cfg in data.items():
        assert 0.0 <= float(cfg["temperature"]) <= 1.0, f"Température hors [0,1] pour {cle}"
        assert 0.0 < float(cfg["top_p"]) <= 1.0, f"top_p invalide pour {cle}"
        assert int(cfg["max_tokens"]) > 0, f"max_tokens invalide pour {cle}"
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibre les températures ILIACode -> reglages.json")
    parser.add_argument("--verifier", action="store_true", help="Valide le schéma et les tests sans appeler de LLM.")
    parser.add_argument("--api-url", default=os.getenv("URL_COLAB_VLLM", ""))
    parser.add_argument("--api-key", default=os.getenv("CLE_ILIACODE", ""))
    parser.add_argument("--model", default="iliacode")
    parser.add_argument("--model-path", default="", help="Chemin Hugging Face local (Colab GPU).")
    parser.add_argument("--lora-path", default="", help="Chemin optionnel vers l'adaptateur LoRA (ex. lora_iliacode).")
    parser.add_argument("--output", type=Path, default=REGLAGES_PATH)
    parser.add_argument("--report", type=Path, default=RAPPORT_PATH)
    args = parser.parse_args()

    if args.verifier:
        # Auto-test rapide des validateurs locaux
        assert valider_json_agent('{"type":"outil","nom":"lancer_tests","args":{"fichier_test":"tests/t.py"}}')
        assert not valider_json_agent('{"type":"inconnu"}')
        data = valider_fichier_reglages(args.output)
        print("Validation locale OK — reglages.json conforme :", json.dumps(data, ensure_ascii=False))
        return

    if args.model_path:
        print(f"Calibration locale avec le modèle : {args.model_path}" + (f" + LoRA {args.lora_path}" if args.lora_path else ""))
        generer = make_hf_generator(args.model_path, lora_path=args.lora_path)
    elif args.api_url:
        print(f"Calibration via vLLM API : {args.api_url} (modèle: {args.model})")
        generer = make_openai_generator(args.api_url, args.api_key, args.model)
    else:
        print(
            "Aucun serveur (--api-url) ni modèle (--model-path) fourni.\n"
            "Écriture des réglages de référence recommandés dans reglages.json.\n"
            "Lancez ce script sur Colab Pro après l'entraînement LoRA pour des mesures réelles."
        )
        args.output.write_text(json.dumps(DEFAULT_REGLAGES, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return

    reglages, rapport = calibrer_tout(generer)
    args.output.write_text(json.dumps(reglages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(rapport, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Calibration terminée !")
    print(json.dumps(reglages, indent=2, ensure_ascii=False))
    print(f"Rapport détaillé enregistré dans : {args.report}")


if __name__ == "__main__":
    main()
