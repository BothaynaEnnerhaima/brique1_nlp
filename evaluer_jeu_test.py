"""Évaluation sur le jeu de test partagé (jeu_test.json) : fertilité par langue + pass@1.

Trois sous-commandes (à lancer depuis la racine du projet, ex. /content/drive/MyDrive/iliacode) :

  1) Fertilité (tokeniseurs seulement, sans GPU) :
     python -m brique1_nlp.evaluer_jeu_test fertilite \
         --avant Qwen/Qwen2.5-Coder-7B-Instruct --apres moteur_darija

  2) pass@1 (GPU) :
     python -m brique1_nlp.evaluer_jeu_test pass1 --model-path moteur_darija \
         [--lora-path lora_iliacode] --label darija_avec_lora --par-type 20

  3) Comparaison de plusieurs rapports pass@1 :
     python -m brique1_nlp.evaluer_jeu_test comparer --rapports rapport_pass1_a.json rapport_pass1_b.json

Définition : pass@1 = part des problèmes résolus avec UNE génération par problème (greedy, T=0).
  - fonction    : le code généré passe les `assert` de `verification`.
  - tests       : les tests générés PASSENT sur `juste` ET ÉCHOUENT sur `faux` (détection du bug).
  - explication : pas de vérité terrain -> contrôles automatiques (voir `evaluer_explication`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

try:  # exécution en module : python -m brique1_nlp.evaluer_jeu_test
    from brique1_nlp.regler_temperatures import (
        extraire_code_python,
        score_explication_heuristique,
        tester_fonction_code,
    )
except ImportError:  # exécution directe depuis le dossier brique1_nlp
    from regler_temperatures import (  # type: ignore
        extraire_code_python,
        score_explication_heuristique,
        tester_fonction_code,
    )

BRIQUE_DIR = Path(__file__).resolve().parent
JEU_TEST_DEFAUT = BRIQUE_DIR / "jeu_test.json"
DATASET_SFT = BRIQUE_DIR / "dataset_sft_iliacode.jsonl"

# ----------------------------------------------------------------------------- outils communs
_CODE_BLOC = re.compile(r"```(?:\w+)?\n?(.*?)```", re.S)
_MOT = re.compile(r"[A-Za-zÀ-ÿ0-9_\u0600-\u06ff]+")
_DARIJA_FORT = re.compile(
    r"\b(liya|lia|dyal|dyali|dyalo|dyalha|3afak|ktb|chre7|kifach|wach|bghit|3lach|daba|mzyan|3awni|"
    r"khassni|chno|chnou|katrje3|katsal|mnin|kayn|ma3ndich|3tini|ghadi|nktb|n9ad|walou|ila kan)\b",
    re.I,
)
_EN = re.compile(r"\b(write|the|function|returns?|explain|what|does|this|is|that|it|if|and|of)\b", re.I)
_FR = re.compile(
    r"\b(écris|ecris|explique|renvoie|fonction|les|une?|qui|si|est|dans|pour|ce|que|fait|elle|cette|le|la|des|du|et)\b",
    re.I,
)


def sans_code(texte: str) -> str:
    return _CODE_BLOC.sub(" ", texte)


_ARABE = re.compile(r"[\u0621-\u064a]+")
_DARIJA_ARABE = re.compile(
    r"(?<![\u0621-\u064a])(ديال|ديالي|ليا|عافاك|كيفاش|علاش|بغيت|شنو|واش|دابا|مزيان|هاد|هادشي|اللي|كاين|بزاف|ماشي|غادي|خاصني|عطيني|كترجع)(?![\u0621-\u064a])"
)


def detecter_langue(texte: str) -> str:
    """Heuristique simple : 'darija' (arabizi ou écriture arabe), 'ar' (arabe standard), 'fr' ou 'en' (le code est ignoré)."""
    t = sans_code(texte)
    hors_code = re.sub(r"`[^`]*`|\w*_\w*", " ", t)
    mots_arabes = _ARABE.findall(hors_code)
    if len(mots_arabes) > len(re.findall(r"[A-Za-zÀ-ÿ]+", hors_code)):
        return "darija" if _DARIJA_ARABE.search(t) else "ar"
    d = len(_DARIJA_FORT.findall(t))
    f = len(_FR.findall(t))
    e = len(_EN.findall(t))
    if d >= 1 and d * 2 >= f - 1:
        return "darija"
    return "en" if e > f else "fr"


def charger_jeu(path: Path) -> list[dict[str, Any]]:
    jeu = json.loads(Path(path).read_text(encoding="utf-8"))
    for i, it in enumerate(jeu):
        it["id"] = i
        it["langue"] = detecter_langue(it["demande"])
    return jeu


def selection(jeu: list[dict[str, Any]], par_type: int, seed: int = 0, par_langue: int = 0) -> list[dict[str, Any]]:
    """Échantillon reproductible : `par_langue` éléments par (type, langue) si > 0 (recommandé pour
    comparer FR et darija), sinon `par_type` éléments par type ; tout à 0 = tout le jeu."""
    if par_type <= 0 and par_langue <= 0:
        return jeu
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for t in sorted({it["type"] for it in jeu}):
        if par_langue > 0:
            for lg in sorted({it["langue"] for it in jeu if it["type"] == t}):
                groupe = [it for it in jeu if it["type"] == t and it["langue"] == lg]
                rng.shuffle(groupe)
                out += groupe[:par_langue]
        else:
            groupe = [it for it in jeu if it["type"] == t]
            rng.shuffle(groupe)
            out += groupe[:par_type]
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance 95 % d'une proportion (utile : n est petit)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - m) / d, 3), round((c + m) / d, 3))


# ----------------------------------------------------------------------------- 1) fertilité
def fertilite_jeu(tokenizer: Any, jeu: list[dict[str, Any]]) -> dict[str, float]:
    """Tokens par mot, par langue / par type de demande (texte) et pour le code."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # groupe -> [tokens, mots]
    for it in jeu:
        prose = sans_code(it["demande"])
        code = "\n".join(_CODE_BLOC.findall(it["demande"]))
        for groupe, texte in (
            ("texte_global", prose),
            (f"texte_langue:{it['langue']}", prose),
            (f"texte_type:{it['type']}", prose),
            ("code_python", code),
        ):
            n_mots = len(_MOT.findall(texte))
            if n_mots:
                acc[groupe][0] += len(tokenizer.encode(texte, add_special_tokens=False))
                acc[groupe][1] += n_mots
    return {g: round(t / m, 3) for g, (t, m) in sorted(acc.items())}


def cmd_fertilite(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    jeu = charger_jeu(Path(args.jeu_test))
    avant = fertilite_jeu(AutoTokenizer.from_pretrained(args.avant), jeu)
    apres = fertilite_jeu(AutoTokenizer.from_pretrained(args.apres), jeu)
    nb = {lg: sum(1 for it in jeu if it["langue"] == lg) for lg in sorted({it["langue"] for it in jeu})}
    lignes = []
    print(f"{'groupe':28} {'avant':>8} {'après':>8} {'variation':>10}")
    for g in avant:
        var = (apres[g] - avant[g]) / avant[g] * 100
        lignes.append({"groupe": g, "avant": avant[g], "apres": apres[g], "variation_pct": round(var, 1)})
        print(f"{g:28} {avant[g]:8.3f} {apres[g]:8.3f} {var:+9.1f}%")
    rapport = {
        "jeu_test": str(args.jeu_test),
        "nb_demandes": len(jeu),
        "nb_par_langue": nb,
        "tokeniseur_avant": args.avant,
        "tokeniseur_apres": args.apres,
        "resultats": lignes,
    }
    sortie = Path(args.sortie)
    sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Rapport écrit :", sortie)


# ----------------------------------------------------------------------------- perplexité darija
def perplexite_par_mot(model: Any, tokenizer: Any, textes: list[str], max_len: int = 256) -> dict[str, Any]:
    """Perplexité PAR MOT et bits par caractère.

    Pourquoi pas par token ? Le tokeniseur étendu produit moins de tokens pour le même texte :
    une perplexité par token n'est donc PAS comparable avant/après. Par mot (ou par caractère),
    elle l'est. Les textes de plus de `max_len` tokens sont ignorés (pas de troncature)."""
    import torch

    model.eval()
    nll, n_pred, n_mots, n_car, n_txt = 0.0, 0, 0, 0, 0
    with torch.no_grad():
        for txt in textes:
            enc = tokenizer(txt, return_tensors="pt").to(model.device)
            n = enc["input_ids"].shape[1]
            if n < 2 or n > max_len:
                continue
            out = model(**enc, labels=enc["input_ids"])
            nll += out.loss.item() * (n - 1)
            n_pred += n - 1
            n_mots += len(_MOT.findall(txt))
            n_car += len(txt)
            n_txt += 1
    if not n_txt or not n_mots:
        return {"n_textes": 0}
    return {
        "n_textes": n_txt,
        "ppl_par_mot": round(math.exp(nll / n_mots), 2),
        "bits_par_caractere": round(nll / (n_car * math.log(2)), 3),
        "ppl_par_token": round(math.exp(nll / n_pred), 2),
        "tokens_par_mot": round(n_pred / n_mots, 3),
    }


def holdout_arabizi(jeu_test: Path = JEU_TEST_DEFAUT, dataset_sft: Path = DATASET_SFT, max_n: int = 100) -> list[str]:
    """Phrases arabizi jamais vues à l'entraînement : demandes darija du jeu de test partagé
    + questions/réponses darija du dataset SFT (le LoRA darija n'utilise pas ces lignes)."""
    textes: list[str] = []
    if Path(jeu_test).exists():
        textes += [sans_code(it["demande"]).strip() for it in charger_jeu(Path(jeu_test)) if it["langue"] == "darija"]
    if Path(dataset_sft).exists():
        for ligne in Path(dataset_sft).read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                row = json.loads(ligne)
                if row.get("lang") == "darija":
                    textes += [sans_code(m["content"]).strip() for m in row["messages"][1:3]]
    propres = [t for t in dict.fromkeys(textes) if len(_MOT.findall(t)) >= 5 and not t.lstrip().startswith("{")]
    return propres[:max_n]


# ----------------------------------------------------------------------------- 2) pass@1
def nom_module(it: dict[str, Any]) -> str:
    m = re.search(r"def (\w+)", it.get("juste", ""))
    return m.group(1) if m else "module_test"


def construire_prompt(it: dict[str, Any], indice_module: bool = True) -> str:
    p = it["demande"]
    if it["type"] == "tests" and indice_module:
        nom = nom_module(it)
        p += (
            f"\n\n(Le module s'appelle `{nom}` et `from {nom} import *` est déjà ajouté : "
            "n'écris aucun import de ce module et ne redéfinis pas la fonction.)"
        )
    return p


def evaluer_tests(tests_gen: str, juste: str, faux: str, nom: str, timeout: int = 10) -> tuple[bool, bool]:
    """(passe sur le code juste, échoue sur le code faux)."""
    if not tests_gen.strip():
        return (False, False)

    def _rc(impl: str) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / f"{nom}.py").write_text(impl, encoding="utf-8")
            (d / f"test_{nom}.py").write_text(
                f"import pytest\nfrom {nom} import *\n\n{tests_gen}\n", encoding="utf-8"
            )
            res = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(d / f"test_{nom}.py")],
                cwd=d, capture_output=True, text=True, timeout=timeout, check=False,
            )
            return res.returncode

    try:
        return (_rc(juste) == 0, _rc(faux) == 1)
    except subprocess.TimeoutExpired:
        return (False, False)


def degenere(rep: str) -> bool:
    """Boucle de répétition : plus de la moitié des 4-grammes de mots sont des doublons."""
    mots = rep.split()
    if len(mots) < 30:
        return False
    grams = [tuple(mots[i : i + 4]) for i in range(len(mots) - 3)]
    return 1 - len(set(grams)) / len(grams) > 0.5


def evaluer_explication(it: dict[str, Any], rep: str) -> dict[str, Any]:
    m = re.search(r"def (\w+)", it["demande"]) or re.search(r"fait (\w+)", it["demande"])
    nom = m.group(1) if m else ""
    langue_rep = detecter_langue(rep)
    ctrl = {
        "cite_la_fonction": bool(nom) and nom in rep,
        "langue_conforme": langue_rep == it["langue"],
        "longueur_ok": len(rep.split()) >= 15,
        "sans_boucle": not degenere(rep),
    }
    return {
        "controles": ctrl,
        "ok": all(ctrl.values()),
        "score_heuristique": round(score_explication_heuristique(rep, it["demande"]), 3),
    }


def agreger(details: list[dict[str, Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for t in sorted({d["type"] for d in details}):
        grp = [d for d in details if d["type"] == t]
        k, n = sum(d["ok"] for d in grp), len(grp)
        bloc: dict[str, Any] = {"n": n, "pass@1": round(k / n, 3), "ic95": wilson(k, n)}
        bloc["par_langue"] = {
            lg: {"n": len(g), "pass@1": round(sum(d["ok"] for d in g) / len(g), 3)}
            for lg in sorted({d["langue"] for d in grp})
            for g in [[d for d in grp if d["langue"] == lg]]
        }
        if t == "tests":
            bloc["passe_sur_code_juste"] = round(sum(d["detail"]["ok_juste"] for d in grp) / n, 3)
            bloc["detecte_le_bug"] = round(sum(d["detail"]["ko_faux"] for d in grp) / n, 3)
        if t == "explication":
            bloc["score_heuristique_moyen"] = round(sum(d["detail"]["score_heuristique"] for d in grp) / n, 3)
            bloc["taux_boucle"] = round(sum(not d["detail"]["controles"]["sans_boucle"] for d in grp) / n, 3)
            bloc["taux_langue_conforme"] = round(
                sum(d["detail"]["controles"]["langue_conforme"] for d in grp) / n, 3
            )
            bloc["note"] = "pas de vérité terrain : contrôles automatiques, à compléter par relecture humaine"
        res[t] = bloc
    return res


def lancer_evaluation(
    generer: Callable[[list[str], float, float, int], list[str]],
    items: list[dict[str, Any]],
    label: str,
    max_tokens: dict[str, int] | None = None,
    indice_module: bool = True,
) -> dict[str, Any]:
    max_tokens = max_tokens or {"fonction": 512, "tests": 768, "explication": 512}
    details: list[dict[str, Any]] = []
    t0 = time.time()
    for t in ("fonction", "tests", "explication"):
        groupe = [it for it in items if it["type"] == t]
        if not groupe:
            continue
        prompts = [construire_prompt(it, indice_module) for it in groupe]
        reps = generer(prompts, 0.0, 1.0, max_tokens[t])  # greedy -> pass@1
        for it, rep in zip(groupe, reps):
            if t == "fonction":
                ok = tester_fonction_code(extraire_code_python(rep), it["verification"])
                detail: dict[str, Any] = {}
            elif t == "tests":
                ok_j, ko_f = evaluer_tests(extraire_code_python(rep), it["juste"], it["faux"], nom_module(it))
                ok, detail = (ok_j and ko_f), {"ok_juste": ok_j, "ko_faux": ko_f}
            else:
                detail = evaluer_explication(it, rep)
                ok = detail["ok"]
            details.append(
                {"id": it["id"], "type": t, "langue": it["langue"], "ok": bool(ok), "detail": detail,
                 "demande": it["demande"][:300], "reponse": rep}
            )
        print(f"[{label}] {t}: terminé ({len(groupe)} problèmes, {time.time() - t0:.0f}s)", flush=True)
    return {
        "label": label,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "nb_problemes": len(details),
        "definition": "pass@1 = 1 génération greedy (T=0) par problème",
        "resultats": agreger(details),
        "details": details,
    }


def make_batch_generator(model_path: str, lora_path: str = "", systeme: str = "", batch_size: int = 8):
    """Générateur Hugging Face par lots (padding à gauche) -> beaucoup plus rapide que 1 par 1."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map={"": 0})
    if lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    def _fmt(p: str) -> str:
        sys_part = f"<|im_start|>system\n{systeme}<|im_end|>\n" if systeme else ""
        return f"{sys_part}<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"

    def _gen(prompts: list[str], temperature: float, top_p: float, max_new: int) -> list[str]:
        sorties: list[str] = []
        for i in range(0, len(prompts), batch_size):
            enc = tok([_fmt(p) for p in prompts[i : i + batch_size]], return_tensors="pt", padding=True).to(model.device)
            kw: dict[str, Any] = {"max_new_tokens": max_new, "do_sample": temperature > 0, "pad_token_id": tok.pad_token_id}
            if temperature > 0:
                kw.update(temperature=temperature, top_p=top_p)
            with torch.no_grad():
                out = model.generate(**enc, **kw)
            for row in out:
                sorties.append(tok.decode(row[enc["input_ids"].shape[1] :], skip_special_tokens=True).strip())
        return sorties

    return _gen


def cmd_pass1(args: argparse.Namespace) -> None:
    jeu = charger_jeu(Path(args.jeu_test))
    items = selection(jeu, args.par_type, args.seed, args.par_langue)
    systeme = ""
    if args.systeme_sft and DATASET_SFT.exists():
        premiere = next(l for l in DATASET_SFT.read_text(encoding="utf-8").splitlines() if l.strip())
        systeme = json.loads(premiere)["messages"][0]["content"]
    print(f"{len(items)} problèmes ({args.label}) | LoRA : {args.lora_path or 'aucun'} | système SFT : {bool(systeme)}")
    gen = make_batch_generator(args.model_path, args.lora_path, systeme, args.batch_size)
    rapport = lancer_evaluation(gen, items, args.label, indice_module=not args.sans_indice_module)
    rapport["parametres"] = {"model_path": args.model_path, "lora_path": args.lora_path,
                             "systeme_sft": bool(systeme), "par_type": args.par_type,
                             "par_langue": args.par_langue, "seed": args.seed}
    sortie = BRIQUE_DIR / f"rapport_pass1_{args.label}.json"
    sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    afficher_resume(rapport)
    print("Rapport écrit :", sortie)


def afficher_resume(rapport: dict[str, Any]) -> None:
    print(f"\n=== {rapport['label']} ===")
    for t, r in rapport["resultats"].items():
        lo, hi = r["ic95"]
        print(f"{t:12} pass@1 = {r['pass@1']:.3f}  (n={r['n']}, IC95 [{lo:.2f}, {hi:.2f}])")
        for lg, v in r["par_langue"].items():
            print(f"    {lg:7} {v['pass@1']:.3f} (n={v['n']})")


def cout_du_darija(rapport: dict[str, Any]) -> dict[str, Any]:
    """pass@1 poolé sur fonction+tests (seuls types à vérité terrain), FR vs darija."""
    out: dict[str, Any] = {}
    for lg in ("fr", "darija"):
        grp = [d for d in rapport["details"] if d["type"] in ("fonction", "tests") and d["langue"] == lg]
        k, n = sum(d["ok"] for d in grp), len(grp)
        out[lg] = {"k": k, "n": n, "pass@1": round(k / n, 3) if n else None, "ic95": wilson(k, n)}
    if out["fr"]["n"] and out["darija"]["n"]:
        out["ecart_fr_moins_darija"] = round(out["fr"]["pass@1"] - out["darija"]["pass@1"], 3)
    return out


def cmd_comparer(args: argparse.Namespace) -> None:
    rapports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.rapports]
    labels = [r["label"] for r in rapports]
    print(f"{'métrique':36}" + "".join(f"{l[:22]:>24}" for l in labels))
    lignes: list[tuple[str, list[Any]]] = []
    for t in ("fonction", "tests", "explication"):
        if not all(t in r["resultats"] for r in rapports):
            continue
        lignes.append((f"{t} pass@1", [r["resultats"][t]["pass@1"] for r in rapports]))
        for lg in ("fr", "darija", "en"):
            if all(lg in r["resultats"][t]["par_langue"] for r in rapports):
                lignes.append((f"  {t} / {lg}", [r["resultats"][t]["par_langue"][lg]["pass@1"] for r in rapports]))
    for nom, vals in lignes:
        print(f"{nom:36}" + "".join(f"{v:24.3f}" for v in vals))
    cd = [cout_du_darija(r) for r in rapports]
    if all(c["fr"]["n"] and c["darija"]["n"] for c in cd):
        print("\n--- Coût du darija (fonction + tests poolés) ---")
        for nom, cle in (("FR   pass@1", "fr"), ("darija pass@1", "darija")):
            print(f"{nom:36}" + "".join(f"{c[cle]['pass@1']:24.3f}" for c in cd))
        print(f"{'  n (fr / darija)':36}" + "".join(f"{str(c['fr']['n']) + ' / ' + str(c['darija']['n']):>24}" for c in cd))
        print(f"{'  IC95 darija':36}" + "".join(f"{str(list(c['darija']['ic95'])):>24}" for c in cd))
        print(f"{'ÉCART FR - darija':36}" + "".join(f"{c['ecart_fr_moins_darija']:+24.3f}" for c in cd))
        if any(c["darija"]["n"] < 30 for c in cd):
            print("  (n darija < 30 : intervalle large, l'écart est indicatif ; lancez sur les 200 problèmes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fertilite")
    f.add_argument("--jeu-test", default=str(JEU_TEST_DEFAUT))
    f.add_argument("--avant", required=True)
    f.add_argument("--apres", required=True)
    f.add_argument("--sortie", default=str(BRIQUE_DIR / "rapport_fertilite_jeu_test.json"))
    f.set_defaults(fn=cmd_fertilite)
    p = sub.add_parser("pass1")
    p.add_argument("--jeu-test", default=str(JEU_TEST_DEFAUT))
    p.add_argument("--model-path", required=True)
    p.add_argument("--lora-path", default="")
    p.add_argument("--label", required=True)
    p.add_argument("--par-type", type=int, default=0, help="problèmes par type (0 = tout le jeu)")
    p.add_argument("--par-langue", type=int, default=0, help="problèmes par (type, langue) : recommandé pour FR vs darija")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--systeme-sft", action="store_true", help="ajoute le prompt système du dataset SFT")
    p.add_argument("--sans-indice-module", action="store_true")
    p.set_defaults(fn=cmd_pass1)
    c = sub.add_parser("comparer")
    c.add_argument("--rapports", nargs="+", required=True)
    c.set_defaults(fn=cmd_comparer)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
