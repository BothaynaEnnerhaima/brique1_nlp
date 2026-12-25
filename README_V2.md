# Brique 1 · Adaptateur ILIACode V2

Cette expérience porte sur le LoRA ILIACode entraîné sur Qwen2.5-Coder-7B-Instruct. Le moteur Darija fusionné de V1 reste disponible séparément. Il n'est pas réentraîné ici.

## Entraînement

Ouvrir B1_V2.ipynb dans VS Code, choisir Colab GPU L4 et exécuter les cellules dans l'ordre. La dernière cellule monte le Drive et copie les deux adaptateurs et la meilleure époque dans un nouveau dossier B1_V2_*. La copie est vérifiée octet par octet. Si la connexion Drive échoue, garder le noyau actif et relancer seulement la dernière cellule.

Le modèle de base est chargé en NF4 pour l'entraînement. Le LoRA de rang 8 cible q_proj et v_proj. La perte ignore le système et la question. Deux époques sont comparées par la moyenne des pertes par réponse sur 24 conversations de validation. Le meilleur adaptateur est exporté en FP16 dans lora_iliacode. Ce choix ne mesure pas la réussite fonctionnelle.

Le jeu de 287 conversations comprend 281 exemples du corpus initial et 6 nouvelles explications en darija. Les demandes sont distinctes après normalisation de la casse et des espaces. La vérification ne couvre pas les paraphrases. La séparation est aléatoire avec graine 9270. Les 24 premiers exemples après mélange servent à la validation interne et les 263 suivants à l'entraînement.

Pour reconstruire le notebook, exécuter python preparer_v2.py dans un autre répertoire de travail contenant les sources du clone. Cette commande remplace le notebook et ses sorties. Le script entrainer_v2.py fournit les cellules et dépend des données intégrées par le générateur.

## Comparaison

Dans une nouvelle session L4, ouvrir Comparer_V1_V2.ipynb. Conserver le dossier Drive B1_9270c4e_bc650cecf18e/lora_iliacode pour cette comparaison. Les deux adaptateurs sont chargés sur Qwen original dans le même environnement. Les sorties sont enregistrées dans le dossier V2. Le notebook ne lance aucun code généré. Pour le reconstruire après modification des scripts, utiliser python preparer_eval_v2.py.

Pour la notation des réponses, utiliser une machine jetable hors réseau, sans Drive monté, données privées ni identifiants. Le programme exécute du Python produit par le modèle. Copier les fichiers de générations et les scripts de notation avec jeu_test.json dans cet environnement. Exécuter par exemple

    python noter_v2.py --execution-isolee comparaison_ID_V1.json comparaison_ID_V2.json

Remplacer ID par le suffixe affiché dans le notebook. L'option confirme l'isolation de la machine et ne la met pas en place. Les fichiers .scores.json contiennent les résultats détaillés. Le contrôle des explications est heuristique. Relire les réponses FR et darija à 0,2 et 0,7 et renseigner note_humaine avant de décider. Les 24 demandes JSON portent sur le même outil et différents chemins.

Le score historique de 191/272 concerne V1. Le nouveau contrôle pytest accepte uniquement le code retour 1 comme échec sur le mutant. Il faut donc comparer les deux modèles avec la même version du correcteur. Les réglages de production restent à calibrer sur le gagnant.

## Contrôles locaux

Avec pytest et tokenizers installés, lancer python -m pytest tests -q. Le corpus fixe de perplexité Python contient les 21 extraits de jeu_mesure.json. Les nouvelles mesures de code devront être présentées séparément des anciennes, calculées sur les sources du dépôt.
