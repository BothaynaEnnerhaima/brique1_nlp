"""Construit la démonstration portable sans incorporer de poids."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def construire():
    with (root/'dataset_sft_iliacode.jsonl').open(encoding='utf8') as src:
        system = json.loads(next(src))['messages'][0]
    fichiers = {n:(root/n).read_text(encoding='utf8') for n in ('moteur_iliacode.py','reglages.json')}
    fichiers['dataset_sft_iliacode.jsonl'] = json.dumps({'messages':[system]})
    code = [
        """from google.colab import drive
from pathlib import Path
import tempfile, sys, json, torch
drive.mount('/content/drive')
racine = Path('/content/drive/MyDrive')
v1 = racine/'B1_9270c4e_bc650cecf18e/lora_iliacode'
v2 = racine/'B1_V2_a4d35ba9c3/lora_iliacode'
for dossier in (v1,v2):
    assert (dossier/'adapter_model.safetensors').is_file(), dossier
assert torch.cuda.is_available()
print(torch.cuda.get_device_name())""",
        "fichiers = " + repr(fichiers) + """
dossier = Path(tempfile.mkdtemp())
for nom,source in fichiers.items():
    (dossier/nom).write_text(source,encoding='utf8')
sys.path.insert(0,str(dossier))
from moteur_iliacode import Moteur
moteur = Moteur(v1,v2)
print('Deux adaptateurs chargés')""",
        """for tache,demande in [
    ('fonction','Écris une fonction Python double(x) qui renvoie le double de x.'),
    ('tests','Écris des tests pytest pour double(x), qui renvoie x * 2. double est déjà importée.'),
    ('explication','Chre7 liya b darija had lcode f demo.py:1 : def double(x): return x * 2'),
    ('explication','Explique en français cette ligne de demo.py:1 : def double(x): return x * 2')]:
    print(tache,moteur.repondre(demande,tache))""",
        """chemin='tests/test_planning.py'
demande=f'Uniquement du JSON valide, type outil, nom lancer_tests, args avec fichier_test. Lance les tests de {chemin}.'
try:
    print(moteur.repondre(demande,'agent_outil',fichier=chemin))
except ValueError as exc:
    print('Commande rejetée',exc)""",
        """# Demande libre. Aucune exécution des réponses.
print(moteur.repondre('Écris une fonction Python qui conserve les valeurs positives.', 'fonction'))"""
    ]
    nb = dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',
        kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=[
        dict(cell_type='markdown',metadata={},source=['# ILIACode · Démonstration B1\nSession Colab L4 neuve. Qwen original avec deux adaptateurs. V2 pour les tests et V1 pour les autres tâches. Le code et les outils restent inactifs.'])])
    for s in code:
        compile(s,'demo','exec')
        nb['cells'].append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))
    (root/'Demo_Livraison_B1.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')


if __name__ == '__main__':
    construire()
