"""Préparer un notebook indépendant de la session d'entraînement."""
from pathlib import Path
import base64
import json
import zlib

ROOT = Path(__file__).resolve().parent
files = ['evaluer_jeu_test.py', 'regler_temperatures.py', 'jeu_test.json', 'jeu_mesure.json']
sources = {name: (ROOT/name).read_text(encoding='utf8') for name in files}
sources['systeme.txt'] = json.loads((ROOT/'dataset_sft_iliacode.jsonl').read_text(
    encoding='utf8').splitlines()[0])['messages'][0]['content']
blob = base64.b64encode(zlib.compress(json.dumps(sources).encode())).decode()
cells = [
"""# Comparaison des adaptateurs ILIACode sur Qwen original
Session Colab L4 neuve. La première cellule sélectionne la seule V2 complète ou demande son nom.
La génération se fait sur Colab. Pour noter les réponses, transférer le fichier de générations vers un environnement jetable sans données privées ni accès à Drive.
Les générations de code ne sont jamais exécutées dans ce notebook.""",
"""from google.colab import drive
from pathlib import Path
import torch, json, uuid, shutil, sys, subprocess
assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 19*2**30
drive.mount('/content/drive')
root = Path('/content/drive/MyDrive')
runs = [p for p in root.glob('B1_V2_*') if (p/'lora_iliacode/adapter_model.safetensors').is_file()]
print([p.name for p in runs])
assert runs
run = runs[0] if len(runs)==1 else root/input('Nom du dossier V2 à évaluer ')
assert run in runs
work = Path('/content')/('comparaison_'+uuid.uuid4().hex[:10])
work.mkdir()
for label, folder in [('V1',root/'B1_9270c4e_bc650cecf18e'),('V2',run)]:
    shutil.copytree(folder/'lora_iliacode',work/label)
print(work)
""",
"""import base64,zlib,gc
sources=json.loads(zlib.decompress(base64.b64decode('""" + blob + """')))
for name,s in sources.items():
    (work/name).write_text(s,encoding='utf8')
sys.path.insert(0,str(work))
import evaluer_jeu_test as ev
from transformers import set_seed
assert Path(ev.__file__).parent==work
jeu=ev.charger_jeu(work/'jeu_test.json')
assert len(jeu)==272
print(len(jeu),'demandes')
""",
"""for label in ['V1','V2']:
    set_seed(9270)
    gen=ev.make_batch_generator('Qwen/Qwen2.5-Coder-7B-Instruct',str(work/label),sources['systeme.txt'],batch_size=4)
    result={'label':label,'reponses':{},'json':[],'explications':[]}
    dest=run/(work.name+'_'+label+'.json')
    for task,limit in [('fonction',512),('tests',768),('explication',512)]:
        group=[it for it in jeu if it['type']==task]
        prompts=[ev.construire_prompt(it) for it in group]
        answers=gen(prompts,0.0,1.0,limit)
        assert len(answers)==len(group)
        result['reponses'][task]=answers
        dest.write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
        print(label,task,len(answers))
    for temp in [0.2,0.7]:
        from regler_temperatures import TACHES_EXPLICATION
        prompts=[it['prompt'] for it in TACHES_EXPLICATION]
        for prompt,answer in zip(prompts, gen(prompts,temp,0.9,512)):
            result['explications'].append(dict(prompt=prompt,temperature=temp,reponse=answer,note_humaine=None))
    paths=[f'tests/test_{name}.py' for name in 'planning facture compte tarif zone trajet facture_tva somme classe code carte historique produit formulaire versions prix remise ticket panier inventaire stock colis note retard'.split()]
    prompts=[f'Uniquement du JSON valide, type outil, nom lancer_tests, args avec fichier_test. Lance les tests de {p}.' for p in paths]
    for p,answer in zip(paths,gen(prompts,0.1,0.95,256)):
        try:
            ok=json.loads(answer)==dict(type='outil',nom='lancer_tests',args=dict(fichier_test=p))
        except ValueError:
            ok=False
        result['json'].append(dict(fichier=p,reponse=answer,ok=ok))
    dest.write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
    print(dest, sum(r['ok'] for r in result['json']), '/',len(paths))
    del gen
    gc.collect()
    torch.cuda.empty_cache()
"""]
nb = dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',
    kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=[])
for i,s in enumerate(cells):
    c=dict(cell_type='markdown',metadata={},source=s.splitlines(True))
    if i:
        compile(s,'cell','exec')
        c.update(cell_type='code',execution_count=None,outputs=[])
    nb['cells'].append(c)
(ROOT/'Comparer_V1_V2.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
