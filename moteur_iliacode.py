"""Interface B1. Aucun appel d'outil ni exécution de code généré."""
import json
import re
from pathlib import Path

BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"
ROOT = Path(__file__).resolve().parent
ROUTES = {"fonction": "V1", "tests": "V2", "explication": "V1", "agent_outil": "V1"}


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Clé JSON dupliquée")
    return data


def appel_tests(texte, fichier):
    """Un seul bloc JSON facultativement balisé. Aucune correction sémantique."""
    if not re.fullmatch(r"tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py", fichier):
        raise ValueError("Chemin de test non autorisé")
    brut = texte.strip()
    bloc = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", brut, re.DOTALL)
    objet = json.loads(bloc.group(1) if bloc else brut, object_pairs_hook=_unique)
    attendu = {"type": "outil", "nom": "lancer_tests", "args": {"fichier_test": fichier}}
    if objet != attendu:
        raise ValueError("Appel différent de la demande")
    return json.dumps(objet, ensure_ascii=False)


class Moteur:
    """Une instance par processus GPU. Les changements d'adaptateur sont sérialisés."""

    def __init__(self, v1, v2):
        import torch
        import threading
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        self.lock = threading.Lock()
        self.tok = AutoTokenizer.from_pretrained(BASE)
        base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map={"": 0})
        self.net = PeftModel.from_pretrained(base, str(v1), adapter_name="V1")
        self.net.load_adapter(str(v2), adapter_name="V2")
        self.net.eval()
        self.config = json.loads((ROOT/"reglages.json").read_text(encoding="utf8"))
        with (ROOT/"dataset_sft_iliacode.jsonl").open(encoding="utf8") as src:
            self.systeme = json.loads(next(src))["messages"][0]["content"]

    def repondre(self, demande, tache, *, fichier=None, greedy=False):
        import torch
        cfg = self.config[tache]
        if tache == "agent_outil" and not fichier:
            raise ValueError("Préciser le chemin du fichier de tests")
        temperature = 0 if greedy else cfg["temperature"]
        opts = {"do_sample": temperature > 0, "max_new_tokens": cfg["max_tokens"],
                "pad_token_id": self.tok.eos_token_id}
        if temperature:
            opts.update(temperature=temperature, top_p=cfg["top_p"])
        prompt = f"<|im_start|>system\n{self.systeme}<|im_end|>\n<|im_start|>user\n{demande}<|im_end|>\n<|im_start|>assistant\n"
        with self.lock, torch.inference_mode():
            self.net.set_adapter(ROUTES[tache])
            self.net.eval()
            inputs = self.tok(prompt,return_tensors="pt").to(self.net.device)
            out = self.net.generate(**inputs, **opts)
            texte = self.tok.decode(out[0, inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        return appel_tests(texte, fichier) if tache == "agent_outil" else texte
