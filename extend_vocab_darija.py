"""Extension du vocabulaire Qwen2.5-Coder-7B-Instruct (+399 tokens BPE darija).

Brique 1 (Étudiants 1.3 & 1.4) — module ``brique1_nlp/extend_vocab_darija.py``.

Fonctionnalités :
1. Mesure la fertilité (tokens / mot) sur un jeu figé : darija arabizi, darija arabe,
   français et code Python.
2. Apprend ``+399`` fusions / tokens BPE sur un corpus darija canonicalisé
   (151 665 → 152 064 entrées, sans jamais modifier les anciens IDs).
3. Initialise les nouvelles lignes des matrices ``E`` (``embed_tokens``) et
   ``U`` (``lm_head``) par la moyenne des vecteurs de leurs anciens sous-tokens.
4. Remesure la fertilité après extension et sauvegarde le tokeniseur + rapport JSON.

Exécution locale (sans GPU, test des candidats BPE) :
    python -m brique1_nlp.extend_vocab_darija --dry-run-bpe

Exécution complète (avec téléchargement du tokeniseur Qwen) :
    python -m brique1_nlp.extend_vocab_darija --output-dir brique1_nlp/tokenizer_darija
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from brique1_nlp.darija_norm import lexique_protege
from brique1_nlp.preprocess import preprocess

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_NUM_TOKENS = 399
TARGET_VOCAB_SIZE = 152_064

# Jeu d'évaluation figé pour comparer la fertilité avant / après extension BPE
BENCHMARK_PHRASES: dict[str, list[str]] = {
    "darija_arabizi": [
        "salam 3afak wach t9der tchre7 liya had l fonction dyal calcul ?",
        "kifach nsala7 had l mochkila f validation dyal les tickets ?",
        "bghit nkteb tests pytest bach nt2aked bli kolchi khdam mzyan",
        "3lach had test kayt7ebes melli kaykoun l montant negatif ?",
        "chkoun li 9der ychouf dossier dyal deploiement ? wach stagiaire ola admin ?",
        "chokran bzaf hadchi sahl bzaf daba fhemt kifach khdam",
        "makaynch had l fichier f depot 9leb mzyan w jawbni",
        "3tini exemple dyal fonction li kathseb prix total m3a tva",
        "bghina n9ado erreur dyal encoding utf8 f fichier json",
        "7it l fonction katrje3 None f blasset dictionnaire khassna nsal7oha",
    ],
    "darija_arabe": [
        "السلام عافاك واش تقدر تشرح ليا هاد الدالة ديال الحساب",
        "كيفاش نصلح هاد المشكيلة اللي كاينة فالتحقق من المعطيات",
        "بغيت نكتب اختبارات باش نتاكد بلي كلشي خدام مزيان",
        "علاش هاد الاختبار كيطيح ملي كيكون المبلغ سالب",
        "شكون عندو الحق يشوف الملفات السرية ديال الانتاج",
        "شكرا بزاف دابا فهمت مزيان كيفاش خدام الكود",
        "ماكاينش هاد الملف فالمشروع قلب مزيان وجاوبني",
        "عطيني مثال ديال دالة كتحسب المجموع بالضريبة",
        "بغينا نصلحو المشكل ديال الترميز فملف البيانات",
        "حيت الدالة كترجع فارغ خاصنا نرجعو رسالة واضحة",
    ],
    "francais": [
        "Explique clairement le fonctionnement de cette fonction Python avec un exemple.",
        "Ajoute des tests unitaires pytest couvrant les cas limites et les erreurs.",
        "Ce fichier contient une erreur d'encodage UTF-8 à corriger proprement.",
        "Vérifie que les droits d'accès sont respectés avant de lire le document.",
        "Propose une correction minimale sous forme de diff sans écraser le fichier.",
    ],
    "code_python": [
        "def cloturer_ticket(ticket: dict) -> dict:\n    if ticket['statut'] == 'ferme':\n        raise ValueError('deja ferme')\n    return {**ticket, 'statut': 'ferme'}",
        "def test_montant_negatif():\n    with pytest.raises(ValueError):\n        calculer_total(-10.0, 0.2)",
        "for idx, ligne in enumerate(lignes, start=1):\n    if ligne.strip():\n        resultats.append((idx, ligne.strip()))",
        "from pathlib import Path\ncontenu = Path('config.json').read_text(encoding='utf-8')",
        "return {'texte_propre': propre, 'texte_canonicalise': canon, 'fertilite_estimee': score}",
    ],
}

# Corpus darija interne intégré (utilisable immédiatement sans dépendance externe).
# En production sur Colab, compléter avec --corpus <fichier.txt> ou un dataset Hugging Face.
CORPUS_DARIJA_INTEGRATED: list[str] = [
    "salam 3afak wach t9der tchre7 liya had l code python mzyan",
    "kifach nsala7 had l mochkila f test unit dyal validation",
    "bghit nkteb test pytest jdid bach nt2aked bli l fonction khdama",
    "3lach had l programme kay3ti erreur melli kaykoun input khawi",
    "chnou hiya l far9 bin dict w list f python 3afak",
    "chkoun li 3ando l ha9 ydkhol l fichier dyal configuration",
    "hadchi mzyan bzaf walakin khassna nzido check dyal erreurs",
    "3tini correction sghira bla ma tbedel l code kamel",
    "daba fhemt 3lach l boucle makatkhrejch f wa9tha",
    "makaynch had l module f projet dyalna khassna n7ettoh",
    "9bel ma tdir commit dir pytest bach tchouf wach kolchi daz",
    "b3d ma nsal7o had l bug ghadi n3awdo njarbo les tests",
    "l9it wahed l ghalat f calcul dyal total m3a tva",
    "t9der tchouf l fichier w tgoul liya fin kayn l mochkila",
    "n9der n9ad fonction jdida kathseb moyenne w mediane",
    "chokran bzaf 3la l msa3da daba l application khdama mzyan",
    "wakha khallina njerbo had l hal b donnees sghar lwl",
    "bsa7 had l methode sahl w sri3a ktar mn l 9dima",
    "7it kayn caractere khaser f utf8 khassna n9raw b fallback",
    "7el had l fichier w 9ra mn ligne 10 hta ligne 40",
    "7awl tktb commentaires wad7in b francais ola darija",
    "3andna bzaf dyal tickets li khasshom ytsal7o had l simana",
    "ma3andich acces l dossier dyal deploiement hit ana stagiaire",
    "3awd chouf l sortie dyal terminal rah kayn traceback",
    "khassni nchouf wach l cle api mkhbya wla mktouba f code",
    "khassna n9ello mn fertilite dyal tokeniseur f darija w arabizi",
    "dirou attention melli tkhdmou m3a fichiers json w csv",
    "jreb had l commande f terminal bach tchof version dyal python",
    "swel l superviseur ila ma fhemtich chi 7aja f cahier des charges",
    "jawbni b ikhtisar w 3tini source dyal kola ma3louma",
    "kmel l implementation dyal fonction w zid docstring mzyana",
    "t2aked bli les noms dyal variables b python ma tbedlouch",
    "safi hadchi li bghina daba ghadi ndozo l etape jaya",
    "dima dir backup dyal donnees 9bel ma tbedel base",
    "wella n9dro nstakhdmo try except bach nman3o crash",
    "fin l9iti had l valeur f code source dyal module",
    "bach n7esno l qualite dyal code khassna ndiro review",
    "machi darori t3awd tkteb kolchi ghir sala7 l partie li fiha bug",
    "m3ak l ha9 had l exception khassha tkoun ValueError",
    "m3aya wahed l exemple dyal requete http fiha header auth",
    "السلام عليكم عافاك بغيت نشوف كيفاش كتخدم هاد الدالة",
    "واش تقدر تشرح ليا هاد الكود بالدارجة ولا بالفرنسية",
    "علاش هاد الاختبار ما دازش وخا الكود كيبان صحيح",
    "كيفاش نزيد اختبارات وحدة باش نغطي جميع الحالات الممكنة",
    "شنو هو الفرق بين الخطأ ديال الصيغة والخطأ ديال المنطق",
    "شكون المسؤول على الملفات الحساسة ديال الانتاج والنشر",
    "بغيت دالة كتقرا ملف نصي وتصلح الحروف اللي خاسرة",
    "بغينا نتاكدو بلي ما كاين حتى شي سر ولا مفتاح فالكود",
    "عندي مشكيلة فحساب الثمن ملي كيكون الخصم كبير",
    "ماعنديش الصلاحية باش نشوف هاد الملفات السرية",
    "عطيني مثال واضح ديال دالة كتقلب على كلمة فلائحة",
    "عاود شوف السطر العشرين راه كاين فيه مشكل ديال النوع",
    "خاصني نكتب اختبار كيتحقق من القيم السالبة والصفر",
    "خاصنا نجمعو البيانات ديال الدارجة وننقيوها مزيان",
    "دابا فهمت كيفاش كيدوز التحقق من الصلاحيات فالبحث",
    "واخا نجربو هاد الحل ونشوفو واش كيعطي النتيجة الصحيحة",
    "صافي راه مزيان دابا الخدمة نقية وما فيهاش أخطاء",
    "حيت هاد المعلومة ماكايناش فالمشروع خاصني نعتذر ونقولها بصراحة",
    "لقيت المشكل كاين فالتقسيم ديال النصوص الطويلة",
    "قلب فالتوثيق ديال المشروع باش تلقى القاعدة الصحيحة",
    "قبل ما ترفع التعديلات تأكد بلي جميع الاختبارات ناجحة",
    "بعد ما نكملو هاد المرحلة غادي ندوزو للتجارب على الخادم",
    "كاين بزاف ديال الطرق ولكن أحسن وحدة هي هادي",
    "ماكاينش حتى شي دليل على هاد الخاصية فالكود الحالي",
    "شكرا بزاف على الشرح الواضح والمساعدة السريعة",
    "بصح خاصنا ننتابهو للحماية ديال التطبيق من الهجمات",
    "تقدر تعاوني نكتب التقرير ديال النتائج ديال النموذج",
    "نقدر نقسم الخدمة لملفات صغار باش تسهل الصيانة",
    "ديال المشروع ديالي ديال الشركة ديالو ديالها ديالنا ديالهم",
    "هادي فكرة زوينة بزاف غادي تسهل علينا الخدمة اليومية",
    "هادشي ماشي خدام مزيان خاصنا نبدلو الطريقة ديال القراءة",
    "ملي كيدخل المستخدم السؤال بالدارجة خاص النظام يفهمو مزيان",
    "شرح ليا الخطوات وحدة بوحدة بلا ما تنسى حتى تفصيلة",
    "صلح ليا هاد الدالة وخلي نفس الاسم ديالها والمعاملات ديالها",
    "كتب ليا اختبار كيدوز على الكود الصحيح وكيطيح على الكود الغالط",
    "قول ليا شحال من توكن كياخد هاد النص قبل وبعد الاضافة",
    "جرب هاد المثال وشوف واش النتيجة كتوافق التوقعات",
    "مافهمتش مزيان علاش استعملنا هاد الطريقة بدل الاخرى",
    "فهمت دابا الفرق بين البحث بالمعنى والبحث بالكلمات",
    "راه خاصنا نحافظو على جودة الفرنسية والكود بلا ما تنقص",
]

# Mots latins/arabizi et arabes frequents (protégés dans le lexique BPE candidat)
_TOKEN_EXTRACT_RE = re.compile(r"[A-Za-z0-9\u0600-\u06ff]+")


def charger_et_nettoyer_corpus(corpus_path: Path | None = None) -> list[str]:
    """Charge le corpus darija (intégré + fichier externe optionnel) et le nettoie."""
    lignes: list[str] = list(CORPUS_DARIJA_INTEGRATED)
    if corpus_path is not None:
        raw_lines = corpus_path.read_text(encoding="utf-8").splitlines()
        lignes.extend(line.strip() for line in raw_lines if line.strip())

    propres = [preprocess(ligne)["texte_canonicalise"] for ligne in lignes]
    return [ligne for ligne in propres if ligne]


def _est_candidat_darija(mot: str) -> bool:
    """Filtre les tokens utiles pour l'extension BPE darija (arabizi + arabe)."""
    if mot.isdigit() or len(mot) < 2:
        return False
    a_arabe = bool(re.search(r"[\u0600-\u06ff]", mot))
    a_latin_ou_arabizi = bool(re.fullmatch(r"[A-Za-z3792]+", mot))
    if a_arabe:
        return True
    if a_latin_ou_arabizi and len(mot) >= 3:
        return True
    return False


def apprendre_fusions_bpe_darija(
    corpus: Iterable[str],
    nb_tokens: int = DEFAULT_NUM_TOKENS,
    min_freq: int = 1,
) -> list[str]:
    """Apprend jusqu'à ``nb_tokens`` nouveaux tokens/fusions BPE sur le corpus darija.

    Utilise un algorithme BPE glouton sur les mots darija (arabizi et arabe) en
    donnant la priorité aux paires les plus fréquentes qui réduisent le plus le
    nombre total de tokens. Retourne une liste ordonnée de nouveaux tokens uniques.
    """
    freq_mots: Counter[str] = Counter()
    for ligne in corpus:
        for mot in _TOKEN_EXTRACT_RE.findall(ligne):
            if _est_candidat_darija(mot):
                cle = mot if re.search(r"[\u0600-\u06ff]", mot) else mot.lower()
                freq_mots[cle] += 1

    # Représentation initiale en caractères pour apprendre les fusions BPE
    vocab_bpe: dict[tuple[str, ...], int] = {
        tuple(mot): count for mot, count in freq_mots.items() if count >= min_freq
    }

    nouveaux_tokens: list[str] = []
    vus: set[str] = set()

    # 1) Fusions BPE itératives (capture sous-mots fréquents + mots entiers courts)
    for _ in range(nb_tokens * 3):
        if len(nouveaux_tokens) >= nb_tokens:
            break

        stats_paires: Counter[tuple[str, str]] = Counter()
        for symboles, freq in vocab_bpe.items():
            for i in range(len(symboles) - 1):
                stats_paires[(symboles[i], symboles[i + 1])] += freq

        if not stats_paires:
            break

        meilleure_paire, meilleur_score = stats_paires.most_common(1)[0]
        if meilleur_score < min_freq:
            break

        fusion = "".join(meilleure_paire)
        # Applique la fusion dans le vocabulaire BPE
        nouveau_vocab: dict[tuple[str, ...], int] = {}
        for symboles, freq in vocab_bpe.items():
            nouveaux_symboles: list[str] = []
            i = 0
            while i < len(symboles):
                if i < len(symboles) - 1 and (symboles[i], symboles[i + 1]) == meilleure_paire:
                    nouveaux_symboles.append(fusion)
                    i += 2
                else:
                    nouveaux_symboles.append(symboles[i])
                    i += 1
            nouveau_vocab[tuple(nouveaux_symboles)] = freq
        vocab_bpe = nouveau_vocab

        if len(fusion) >= 2 and fusion not in vus:
            vus.add(fusion)
            nouveaux_tokens.append(fusion)

    # 2) Complète si besoin avec les mots darija entiers les plus fréquents
    if len(nouveaux_tokens) < nb_tokens:
        for mot, _ in freq_mots.most_common():
            if len(nouveaux_tokens) >= nb_tokens:
                break
            if mot not in vus:
                vus.add(mot)
                nouveaux_tokens.append(mot)

    return nouveaux_tokens[:nb_tokens]


_MOT_LATIN_RE = re.compile(r"[A-Za-zÀ-ÿ]+")


def charger_mots_references(dataset_path: Path | None = None) -> set[str]:
    """Mots français/anglais/code à protéger : un token darija ne doit jamais en être un fragment."""
    mots: set[str] = set(lexique_protege())
    for phrase in BENCHMARK_PHRASES["francais"] + BENCHMARK_PHRASES["code_python"]:
        mots.update(m.lower() for m in _MOT_LATIN_RE.findall(phrase))
    if dataset_path is not None and Path(dataset_path).exists():
        for ligne in Path(dataset_path).read_text(encoding="utf-8").splitlines():
            if not ligne.strip():
                continue
            row = json.loads(ligne)
            if row.get("lang") in ("fr", "en"):
                mots.update(m.lower() for m in _MOT_LATIN_RE.findall(re.sub(r"(?<!`)`[^`\n]+`(?!`)", " ", row["messages"][-1]["content"])))
    return mots


def _decouper(backend: Any, texte: str) -> list[list[str]]:
    """Découpe un texte comme Qwen : mots pré-tokenisés (en octets), puis ses fusions."""
    if backend.normalizer is not None:
        texte = backend.normalizer.normalize_str(texte)
    morceaux = (m for m, _ in backend.pre_tokenizer.pre_tokenize_str(texte))
    return [[t.value for t in backend.model.tokenize(m)] for m in morceaux]


def _paires_protegees(backend: Any, mots: Iterable[str]) -> set[tuple[str, str]]:
    """Paires de tokens voisins dans le découpage d'au moins un texte protégé."""
    textes = list(BENCHMARK_PHRASES["francais"] + BENCHMARK_PHRASES["code_python"])
    for mot in mots:
        for forme in {mot, mot.capitalize()}:
            textes += [forme, " " + forme]
    paires: set[tuple[str, str]] = set()
    for texte in textes:
        for symboles in _decouper(backend, texte):
            paires.update(zip(symboles, symboles[1:]))
    return paires


def apprendre_fusions(
    backend: Any,
    corpus: Iterable[str],
    nb_fusions: int,
    interdites: set[tuple[str, str]],
    min_freq: int = 2,
) -> list[tuple[str, str]]:
    """Phase 1 prolongée (cours, page 12) : la paire la plus fréquente non protégée est fusionnée."""
    frequences: Counter[tuple[str, ...]] = Counter()
    cache: Counter[str] = Counter()
    for ligne in corpus:
        cache.update(re.findall(r"\s*\S+", ligne))
    for mot, n in cache.items():
        for symboles in _decouper(backend, mot):
            frequences[tuple(symboles)] += n

    mots = [list(m) for m in frequences]
    poids = list(frequences.values())
    stats: Counter[tuple[str, str]] = Counter()
    ou: dict[tuple[str, str], set[int]] = {}

    def _compter(i: int, signe: int) -> None:
        for paire in zip(mots[i], mots[i][1:]):
            stats[paire] += signe * poids[i]
            if signe > 0:
                ou.setdefault(paire, set()).add(i)

    for i in range(len(mots)):
        _compter(i, 1)

    existants = set(backend.get_vocab())
    fusions: list[tuple[str, str]] = []
    ecartees: set[tuple[str, str]] = set()
    while len(fusions) < nb_fusions:
        candidates = [
            (n, p) for p, n in stats.items() if n >= min_freq and p not in ecartees
        ]
        if not candidates:
            break
        _, paire = max(candidates)
        nouveau = paire[0] + paire[1]
        if paire in interdites or nouveau in existants:
            ecartees.add(paire)
            continue
        fusions.append(paire)
        existants.add(nouveau)
        for i in list(ou.get(paire, ())):
            _compter(i, -1)
            symboles, sortie, j = mots[i], [], 0
            while j < len(symboles):
                if tuple(symboles[j : j + 2]) == paire:
                    sortie.append(nouveau)
                    j += 2
                else:
                    sortie.append(symboles[j])
                    j += 1
            mots[i] = sortie
            _compter(i, 1)
    return fusions


def verifier_identifiants(ancien: Any, etendu: Any) -> None:
    """Aucun token existant (spéciaux compris) ne doit changer de numéro."""
    apres = etendu.get_vocab()
    deplaces = {t: (i, apres.get(t)) for t, i in ancien.get_vocab().items() if apres.get(t) != i}
    if deplaces:
        raise ValueError(f"Tokens déplacés : {list(deplaces.items())[:5]}")
    if len(set(apres.values())) != len(apres):
        raise ValueError("Deux tokens partagent le même numéro")


def mesurer_fertilite(
    tokenizer: Any,
    benchmark: dict[str, list[str]] | None = None,
) -> dict[str, float]:
    """Calcule la fertilité moyenne (tokens / mot) pour chaque catégorie du benchmark."""
    jeu = benchmark or BENCHMARK_PHRASES
    resultats: dict[str, float] = {}
    for categorie, phrases in jeu.items():
        total_tokens = 0
        total_mots = 0
        for phrase in phrases:
            propre = preprocess(phrase)["texte_canonicalise"] if "darija" in categorie else phrase
            mots = propre.split()
            ids = tokenizer.encode(propre, add_special_tokens=False)
            total_tokens += len(ids)
            total_mots += max(1, len(mots))
        resultats[categorie] = round(total_tokens / max(1, total_mots), 3)
    return resultats


def etendre_tokeniseur(
    tokenizer_base: Any,
    corpus: Iterable[str],
    nb_tokens: int = DEFAULT_NUM_TOKENS,
    target_vocab_size: int = TARGET_VOCAB_SIZE,
    mots_references: set[str] | None = None,
) -> tuple[Any, list[str]]:
    """Ajoute jusqu'à ``nb_tokens`` nouveaux tokens sans modifier les anciens IDs.

    Pour ``Qwen2.5-Coder-7B-Instruct``, ``len(tokenizer)`` vaut 151 665 et les
    matrices d'embedding ont 152 064 lignes : 399 emplacements libres exacts !
    """
    tokenizer_etendu = copy.deepcopy(tokenizer_base)
    taille_actuelle = len(tokenizer_base)
    a_ajouter = min(nb_tokens, max(0, target_vocab_size - taille_actuelle))

    backend = tokenizer_base.backend_tokenizer
    interdites = _paires_protegees(backend, mots_references or lexique_protege())
    fusions = apprendre_fusions(backend, corpus, a_ajouter, interdites)

    # Les fusions sont écrites à la FIN de la liste ; les anciennes et leur ordre ne changent pas
    etat = json.loads(backend.to_str())
    modele = etat["model"]
    en_liste = bool(modele["merges"]) and isinstance(modele["merges"][0], list)
    # Les tokens spéciaux doivent garder leur numéro : on le réserve dans le vocabulaire BPE,
    # sinon la bibliothèque les renumérote après les nouvelles fusions.
    for special in etat["added_tokens"]:
        modele["vocab"][special["content"]] = special["id"]
    nouveaux_tokens: list[str] = []
    for rang, (gauche, droite) in enumerate(fusions):
        nouveau = gauche + droite
        modele["vocab"][nouveau] = taille_actuelle + rang
        modele["merges"].append([gauche, droite] if en_liste else f"{gauche} {droite}")
        nouveaux_tokens.append(nouveau)
    tokenizer_etendu._tokenizer = type(backend).from_str(json.dumps(etat))
    verifier_identifiants(backend, tokenizer_etendu._tokenizer)
    return tokenizer_etendu, nouveaux_tokens


def initialiser_embeddings_moyenne(
    model: Any,
    tokenizer_base: Any,
    tokenizer_etendu: Any,
    nouveaux_tokens: list[str],
) -> dict[str, int]:
    """Initialise les nouvelles lignes de ``E`` (embedding) et ``U`` (lm_head) par moyenne.

    Exemple : ``E["wach"] = mean(E["w"], E["ach"])``.
    Ne modifie aucun vecteur des anciens tokens (IDs < len(tokenizer_base)).
    """
    import torch

    taille_base = len(tokenizer_base)
    taille_etendue = len(tokenizer_etendu)

    embed_weight = model.get_input_embeddings().weight
    lm_head = model.get_output_embeddings()
    lm_head_weight = lm_head.weight if lm_head is not None else None
    tied = lm_head_weight is not None and (embed_weight.data_ptr() == lm_head_weight.data_ptr())

    # Si le modèle n'a pas déjà la taille étendue, redimensionne en préservant les anciens poids
    if embed_weight.shape[0] < taille_etendue:
        model.resize_token_embeddings(taille_etendue)
        embed_weight = model.get_input_embeddings().weight
        lm_head = model.get_output_embeddings()
        lm_head_weight = lm_head.weight if lm_head is not None else None
        tied = lm_head_weight is not None and (embed_weight.data_ptr() == lm_head_weight.data_ptr())

    nb_initialises = 0
    with torch.no_grad():
        for tok in nouveaux_tokens:
            new_id = tokenizer_etendu.convert_tokens_to_ids(tok)
            if new_id < taille_base or new_id >= embed_weight.shape[0]:
                continue

            # tok est écrit en octets : on le découpe avec les anciennes fusions de Qwen
            old_ids = [t.id for t in tokenizer_base.backend_tokenizer.model.tokenize(tok)]
            if not old_ids:
                continue

            old_ids_t = torch.tensor(old_ids, device=embed_weight.device, dtype=torch.long)
            embed_weight[new_id].copy_(embed_weight[old_ids_t].mean(dim=0))

            if lm_head_weight is not None and not tied:
                lm_ids_t = old_ids_t.to(lm_head_weight.device)
                lm_head_weight[new_id].copy_(lm_head_weight[lm_ids_t].mean(dim=0))

            nb_initialises += 1

    return {
        "taille_base": taille_base,
        "taille_etendue": taille_etendue,
        "nouveaux_tokens_initialises": nb_initialises,
        "poids_lies": int(tied),
    }


def afficher_comparaison_fertilite(avant: dict[str, float], apres: dict[str, float]) -> None:
    """Affiche un tableau clair de la fertilité avant / après extension."""
    print(f"\n{'Catégorie':<18} {'Avant':>8} {'Après':>8} {'Variation':>11}")
    print("-" * 49)
    for cat in avant:
        v_avant = avant[cat]
        v_apres = apres[cat]
        delta = v_apres - v_avant
        pct = (delta / v_avant * 100.0) if v_avant else 0.0
        print(f"{cat:<18} {v_avant:>8.3f} {v_apres:>8.3f} {delta:>+7.3f} ({pct:+.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Étend le vocabulaire de Qwen2.5-Coder-7B-Instruct (+399 tokens darija)."
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--corpus", type=Path, default=None, help="Fichier texte darija externe (optionnel).")
    parser.add_argument("--num-tokens", type=int, default=DEFAULT_NUM_TOKENS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "tokenizer_darija",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parent / "rapport_fertilite.json",
    )
    parser.add_argument(
        "--dry-run-bpe",
        action="store_true",
        help="Teste uniquement l'apprentissage BPE sur le corpus darija sans télécharger Qwen.",
    )
    args = parser.parse_args()

    corpus = charger_et_nettoyer_corpus(args.corpus)
    print(f"Corpus darija chargé et canonicalisé : {len(corpus)} lignes.")

    if args.dry_run_bpe:
        candidats = apprendre_fusions_bpe_darija(corpus, nb_tokens=args.num_tokens)
        print(f"Dry-run BPE réussi : {len(candidats)} candidats générés.")
        print("Aperçu (25 premiers) :", candidats[:25])
        return

    from transformers import AutoTokenizer

    print(f"Chargement du tokeniseur de base : {args.model_name}")
    tokenizer_base = AutoTokenizer.from_pretrained(args.model_name)
    print(f"Taille vocabulaire initiale : {len(tokenizer_base)}")

    fert_avant = mesurer_fertilite(tokenizer_base)
    mots_ref = charger_mots_references(Path(__file__).resolve().parent / "dataset_sft_iliacode.jsonl")
    tokenizer_etendu, nouveaux_tokens = etendre_tokeniseur(
        tokenizer_base, corpus, nb_tokens=args.num_tokens, mots_references=mots_ref
    )
    fert_apres = mesurer_fertilite(tokenizer_etendu)

    print(f"Tokens ajoutés : {len(nouveaux_tokens)}")
    print(f"Taille vocabulaire étendue : {len(tokenizer_etendu)}")
    afficher_comparaison_fertilite(fert_avant, fert_apres)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_etendu.save_pretrained(args.output_dir)
    (args.output_dir / "nouveaux_tokens_darija.json").write_text(
        json.dumps(nouveaux_tokens, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rapport = {
        "model_name": args.model_name,
        "vocab_avant": len(tokenizer_base),
        "vocab_apres": len(tokenizer_etendu),
        "nb_tokens_ajoutes": len(nouveaux_tokens),
        "fertilite_avant": fert_avant,
        "fertilite_apres": fert_apres,
        "echantillon_tokens": nouveaux_tokens[:30],
    }
    args.report.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTokeniseur étendu sauvegardé dans : {args.output_dir}")
    print(f"Rapport de fertilité sauvegardé dans : {args.report}")


if __name__ == "__main__":
    main()
