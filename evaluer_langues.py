"""Décision d'adoption du moteur darija (cours, page 18) : avant / après, avec le MÊME iliacode.

Usage : python -m brique1_nlp.evaluer_langues --apres /chemin/moteur_darija --iliacode /chemin/lora_iliacode
"""
import argparse
import gc
import json
import math
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from brique1_nlp.darija_norm import canonicaliser_darija
from brique1_nlp.extend_vocab_darija import BENCHMARK_PHRASES
from brique1_nlp.evaluer_jeu_test import (
    DATASET_SFT,
    charger_jeu,
    degenere,
    lancer_evaluation,
    make_batch_generator,
    perplexite_par_mot,
    sans_code,
    selection,
)

DOSSIER = Path(__file__).resolve().parent


@torch.no_grad()
def bits_par_octet(model, tok, textes, preparer=lambda t: t, max_len=512) -> float:
    """- somme des log2 p(token) / nombre d'octets UTF-8 du texte tapé. Plus bas = mieux."""
    bits, octets = 0.0, 0
    for texte in textes:
        # Le token de fin sert de début : le premier mot est ainsi prédit lui aussi
        ids = [tok.eos_token_id] + tok.encode(preparer(texte), add_special_tokens=False)[: max_len - 1]
        x = torch.tensor([ids], device=model.device)
        logits = model(x).logits[0, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum")
        bits += nll.item() / math.log(2)
        octets += len(texte.encode("utf-8"))
    return round(bits / octets, 4)


def textes_figes() -> dict[str, list[str]]:
    """Jeux jamais utilisés à l'entraînement."""
    fige = [json.loads(l) for l in (DOSSIER / "jeu_fige_darija.jsonl").read_text(encoding="utf-8").splitlines()]
    textes = {
        "darija": [r["darija"] for r in fige],
        "darija_arabe": [r["darija_ar"] for r in fige],
        "en": [r["eng"] for r in fige],
    }
    for it in charger_jeu(DOSSIER / "jeu_test.json"):
        if it["langue"] in ("fr", "ar"):
            textes.setdefault(it["langue"], []).append(sans_code(it["demande"]).strip())
    # Corpus fixe, identique pour les deux moteurs, sans les scripts en evolution.
    mesure = json.loads((DOSSIER / "jeu_mesure.json").read_text(encoding="utf-8"))
    textes["code_python"] = [x["demande"] for x in mesure if x["langue"] == "code_python"]
    if not textes["code_python"]:
        raise ValueError("Corpus Python vide")
    return textes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--avant", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p.add_argument("--apres", required=True)
    p.add_argument("--iliacode", required=True, help="adaptateur iliacode, identique avant et après")
    p.add_argument("--par-langue", type=int, default=0, help="problèmes pass@1 par (type, langue), 0 = tous")
    args = p.parse_args()

    textes = textes_figes()
    items = selection(charger_jeu(DOSSIER / "jeu_test.json"), 0, 0, args.par_langue)
    systeme = json.loads(DATASET_SFT.read_text(encoding="utf-8").splitlines()[0])["messages"][0]["content"]

    rapport = {}
    for nom, chemin in (("avant", args.avant), ("apres", args.apres)):
        plier = canonicaliser_darija if nom == "apres" else (lambda t: t)
        tok = AutoTokenizer.from_pretrained(chemin)
        model = AutoModelForCausalLM.from_pretrained(chemin, torch_dtype=torch.bfloat16, device_map={"": 0})
        model = PeftModel.from_pretrained(model, args.iliacode)
        model.eval()
        res = {"fertilite": {}, "bits_par_octet": {}, "perplexite": {}}
        for lg, t in textes.items():
            prep = plier if lg != "code_python" else (lambda x: x)
            prets = [prep(x) for x in t]
            mots = sum(len(x.split()) for x in t)
            res["fertilite"][lg] = round(sum(len(tok.encode(x, add_special_tokens=False)) for x in prets) / mots, 4)
            res["bits_par_octet"][lg] = bits_par_octet(model, tok, t, prep)
            res["perplexite"][lg] = perplexite_par_mot(model, tok, prets)
            if lg == "code_python" and res["perplexite"][lg]["n_textes"] != len(t):
                raise ValueError("Perplexite Python incomplete : verifier les longueurs")
        del model
        gc.collect()
        torch.cuda.empty_cache()

        gen = make_batch_generator(chemin, args.iliacode, systeme)
        pass1 = lancer_evaluation(lambda ps, temp, top_p, n: gen([plier(x) for x in ps], temp, top_p, n), items, nom)
        details = pass1["details"]
        res["n"] = len(details)
        res["pass@1"] = sum(d["ok"] for d in details) / len(details)
        res["taux_de_reponses"] = sum(bool(d["reponse"].strip()) and not degenere(d["reponse"]) for d in details) / len(details)
        res["pass@1_detail"] = pass1["resultats"]
        rapport[nom] = res
        del gen
        gc.collect()
        torch.cuda.empty_cache()

    av, ap = rapport["avant"], rapport["apres"]
    b_av, b_ap = av["bits_par_octet"], ap["bits_par_octet"]
    criteres = {
        "darija_baisse_deux_ecritures": all(b_ap[k] < b_av[k] for k in ("darija", "darija_arabe")),
        "francais_et_code_ne_montent_pas": all(b_ap[k] <= b_av[k] for k in ("fr", "code_python")),
    }
    for m in ("pass@1", "taux_de_reponses"):
        bruit = math.sqrt(av[m] * (1 - av[m]) / av["n"])
        criteres[f"{m}_dans_le_bruit"] = av[m] - ap[m] <= bruit
    rapport["criteres"] = criteres
    rapport["ADOPTE"] = all(criteres.values())

    sortie = DOSSIER / "rapport_langues.json"
    sortie.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"criteres": criteres, "ADOPTE": rapport["ADOPTE"]}, ensure_ascii=False, indent=2))
    print("Rapport écrit :", sortie)


if __name__ == "__main__":
    main()
