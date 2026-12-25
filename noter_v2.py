"""Notation hors ligne dans un environnement jetable isolé, sans réseau ni Drive.

Attention : la notation des fonctions et tests exécute du Python généré.
Un sous-processus n'est pas une barrière de sécurité.
"""
import argparse
import json
from pathlib import Path
from collections import Counter

if __package__:
    from . import evaluer_jeu_test as ev
else:
    import evaluer_jeu_test as ev


def noter(data, jeu):
    groupes = data['reponses']
    tasks = ['fonction','tests','explication']
    prompts = {task: [ev.construire_prompt(it) for it in jeu if it['type']==task]
               for task in tasks}
    if any(len(groupes[t]) != len(prompts[t]) for t in tasks):
        raise ValueError('Réponses incomplètes')
    sequence = iter(tasks)

    def relire(demandes, *_):
        task = next(sequence)
        if demandes != prompts[task]:
            raise ValueError('Ordre des demandes inattendu')
        return groupes[task]

    rapport = ev.lancer_evaluation(relire, jeu, data['label'])
    details = rapport['details']
    rapport['pass@1'] = sum(x['ok'] for x in details)/len(details)
    rapport['echecs_tests'] = dict(Counter(
        'echoue_sur_code_juste' if not x['detail']['ok_juste'] else 'bug_non_detecte'
        for x in details if x['type']=='tests' and not x['ok']))
    return rapport


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generations',type=Path,nargs='+')
    parser.add_argument('--execution-isolee',required=True,action='store_true',
                        help='Confirmer que le système est jetable et isolé')
    args = parser.parse_args()
    for path in args.generations:
        data = json.loads(path.read_text(encoding='utf8'))
        rapport = noter(data,ev.charger_jeu(ev.JEU_TEST_DEFAUT))
        dest = path.with_suffix('.scores.json')
        with dest.open('x', encoding='utf8') as f:
            json.dump(rapport,f,ensure_ascii=False,indent=2)
        ev.afficher_resume(rapport)
        print(dest,rapport['pass@1'],rapport['echecs_tests'])
