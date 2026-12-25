"""Génère un notebook Colab autonome depuis le clone, sans poids."""
from pathlib import Path
import base64, collections, json, random, zlib

ROOT = Path(__file__).resolve().parent
EXEMPLES = [
    ("plafonner(n, limite)", "min(n, limite)", "katkhlli n kif ma howa ila kan sgher men limite. Ila fato, katrje3 limite. Matalan 12 m3a 8 kat3ti 8."),
    ("sans_vides(mots)", "[m for m in mots if m.strip()]", "kat7yed lkelmat li khawyin wla fihom ghir les espaces. Katkhlli tartib dyal lba9i w ma katbdelch lkelmat li b9aw."),
    ("fin_heure(minutes)", "minutes % 60", "كتحسب شحال بقا من دقيقة من بعد ما نحيدو السوايع الكاملة. مثلا إلا عطيناها ١٣٠ دقيقة غادي ترجع لينا ١٠ دقايق."),
    ("dernier_ou_none(xs)", "xs[-1] if xs else None", "كترد آخر عنصر فالليستة إلا كانت عامرة. إلا كانت خاوية كترجع None باش ما يوقعش خطأ ملي كنقلبو على آخر عنصر."),
    ("etiquettes_uniques(xs)", "list(dict.fromkeys(xs))", "kat7yed dakchi li m3awed w kat7afed 3la tartib dyal awal marra ban fiha kol 3onsor. Khas l3anasir y9dro ykono mfate7 dyal dict."),
    ("est_multiple(n, pas)", "pas != 0 and n % pas == 0", "كتشوف واش العدد كيقبل القسمة على الخطوة بلا باقي. إلا كانت الخطوة صفر كترجع False مباشرة وهاكا كنتفاداو القسمة على صفر."),
]

def selection():
    rng = random.Random(9270)
    rows = [json.loads(l) for l in (ROOT/'dataset_sft_iliacode.jsonl').read_text(encoding='utf8').splitlines()]
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['type'],row['lang']].append(row['messages'])
    selected = []
    for kind, quotas in [('fonction',(22,20,24)),('tests',(31,30,36)),
                         ('explication',(16,15,39)),('refus',(8,8,8)),('agent_outil',(8,8,8))]:
        for lang, n in zip(('fr','en','darija'), quotas):
            selected.extend(rng.sample(groups[kind,lang],n))
    for sig, expr, answer in EXEMPLES:
        prompt = 'شرح ليا بالدارجة هاد الكود' if answer.startswith('ك') else 'Chre7 liya b darija had lcode'
        selected.append([rows[0]['messages'][0],
            {'role':'user','content':f'{prompt}\n' + chr(96)*3 + f'python\ndef {sig}:\n    return {expr}\n' + chr(96)*3},
            {'role':'assistant','content':chr(96)+sig.split('(')[0]+chr(96)+' '+answer}])
    def norm(s):
        return ' '.join(s.casefold().split())
    questions = {norm(x[1]['content']) for x in selected}
    assert len(questions)==len(selected)<=300
    for file in ['jeu_test.json','jeu_mesure.json']:
        assert questions.isdisjoint(norm(x['demande']) for x in json.loads((ROOT/file).read_text(encoding='utf8')))
    rng.shuffle(selected)
    return selected

if __name__ == '__main__':
    data = selection()
    blob = base64.b64encode(zlib.compress(json.dumps(data,ensure_ascii=False).encode())).decode()
    code = (ROOT/'entrainer_v2.py').read_text(encoding='utf8')
    cells = ['# B1 V2 · Qwen2.5 Coder 7B + LoRA ILIACode\nGPU T4 ou supérieur. Données incluses. Seuls les adaptateurs et mesures vont sur Drive.',
             "import base64,zlib,json\nrows=json.loads(zlib.decompress(base64.b64decode('"+blob+"')))\nprint(len(rows),'exemples')",
             *code.split('# %%')]
    nb = dict(nbformat=4,nbformat_minor=4,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=[])
    for i,s in enumerate(cells):
        cell=dict(cell_type='markdown',metadata={},source=s.strip().splitlines(True))
        if i:
            compile(s.strip(),'cell','exec')
            cell.update(cell_type='code',execution_count=None,outputs=[])
        nb['cells'].append(cell)
    (ROOT/'B1_V2.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    print(len(data))
