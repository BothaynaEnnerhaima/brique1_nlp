"""Rejouer les grilles de température dans le conteneur de notation uniquement."""
from pathlib import Path
import json
import regler_temperatures as rt


def noter(donnees):
    sorties = iter(donnees)
    def replay(prompt, t, top_p, limite):
        original, temperature, reponse = next(sorties)
        if original != prompt or temperature != t:
            raise ValueError("La grille a changé")
        return reponse

    resultat = {}
    for cle, taches, limite, controle in [
        ("fonction", rt.TACHES_FONCTION, 512,
         lambda x,r: rt.tester_fonction_code(rt.extraire_code_python(r),x["tests"])),
        ("tests", rt.TACHES_TESTS, 768,
         lambda x,r: rt.tester_suite_pytest_mutation(rt.extraire_code_python(r),x["code_bon"],x["code_bug"],x["nom"])),
        ("agent_outil", rt.TACHES_AGENT, 256, lambda x,r: rt.valider_json_agent(r))]:
        scores = {str(t): rt._mesurer(replay,taches,t,0.95,limite,controle)
                  for t in rt.GRILLES_TEMPERATURES[cle]}
        resultat[cle] = dict(scores=scores, temperature=rt._meilleur(scores,rt.DEFAULT_REGLAGES[cle]["temperature"]))
    if next(sorties,None) is not None:
        raise ValueError("Générations excédentaires")
    return resultat


if __name__ == "__main__":
    for version, lignes in json.loads(Path("cal.json").read_text(encoding="utf8")).items():
        print(json.dumps({version: noter(lignes)}),flush=True)
