# Dataset greeting Fang ↔ français

## Volumes

Le dataset contient **181 paires**, soit **362 lignes** avec les deux directions de traduction.

- `fang_greetings_train.jsonl` : **115 paires / 230 lignes**.
- `fang_greetings_validation.jsonl` : **33 paires / 66 lignes**.
- `fang_greetings_test.jsonl` : **33 paires / 66 lignes**.
- `fang_greetings_all.jsonl` : union des trois partitions, **362 lignes**.
- `fang_greetings_pairs.jsonl` : les 181 paires avec leurs métadonnées.
- `fang_greetings_audit.json` : résultats du contrôle indépendant.

Catégories des paires :

| Partition | Salutation | Comment ça va | Politesse/remerciements | Oui/non | Au revoir | Échange de noms | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 14 | 14 | 17 | 28 | 5 | 37 | 115 |
| Validation | 4 | 4 | 4 | 8 | 1 | 12 | 33 |
| Test | 4 | 4 | 4 | 8 | 1 | 12 | 33 |

Les formes courtes essentielles sont conservées dans le train, notamment `bonjour`, `merci`, `oui`, `non`, `je vais bien`, `comment ça va ?`, `tu vas bien`, `au revoir`, `à bientôt` et `de rien`.

## Sources

- `vocabulary_tsv` : 14 paires.
- `translation_all_unique` : 133 paires.
- `translation_validation` : 4 paires.
- `questions_tsv` : 13 paires.
- `greetings_tsv` : 15 paires.
- `daily_life_tsv` : 2 paires.

Les origines sont `corpus_lexique`, `corpus_translation` et `corpus_atteste`. Les entrées sont préfixées avec `translate Fang to French: ` ou `translate French to Fang: `.

## Normalisation et partitions

La déduplication utilise NFC, les minuscules, les espaces, les apostrophes, les traits d’union et les variantes de ponctuation. Les points d’interrogation et d’exclamation sont conservés : une affirmation et une question ne sont donc pas fusionnées.

Les deux directions d’une même paire restent dans la même partition. Les partitions greeting sont indépendantes des partitions globales ; le script de continued training filtre les données globales pour éviter les fuites entre train, validation et test.

L’audit vérifie notamment :

- 362 entrées canoniques uniques et 362 sorties uniques par direction ;
- aucun chevauchement de groupe ou d’entrée entre les partitions ;
- aucune fuite détectée avec `test.tsv` ou `exclude_from_training.tsv` ;
- la présence des formes courtes essentielles dans le train.

## Relecture linguistique

Les formes issues du lexique, des variantes augmentées ou des traductions existantes doivent être relues par un locuteur natif. Les entrées marquées `native_review_required` ne doivent pas être considérées comme des traductions validées. Les formes `corpus_atteste` sont marquées `native_review_recommended`.

Ce dataset renforce les salutations et les formules courtes, mais ne garantit pas à lui seul la correction de tous les mots isolés. Un lexique d’exact match peut rester un complément utile pour ces cas.

## Continued training

`train_greetings_continued.py` part de :

```text
/kaggle/working/fang_v1.2/checkpoint-4490
```

Il utilise un learning rate de `1e-5`, deux epochs, des batches de 4 avec accumulation de gradient 4, et répète les lignes greeting du train `GREETING_REPETITIONS = 5` fois. Le modèle de sortie est `./fang_v1.4_greetings`.

Le script charge les fichiers JSONL directement, filtre les clés greeting des partitions globales pour éviter les fuites, puis évalue le test greeting et les parties traduction/conversation du test global avec BLEU, chrF et exact match.

Chemins Kaggle attendus :

```text
/kaggle/input/datasets/faryatgk10/global-data/fang_global_train.jsonl
/kaggle/input/datasets/faryatgk10/global-data/fang_global_validation.jsonl
/kaggle/input/datasets/faryatgk10/test-global/fang_global_test (1).jsonl
/kaggle/input/datasets/faryatgk10/greetings/fang_greetings_train.jsonl
/kaggle/input/datasets/faryatgk10/greetings/fang_greetings_validation.jsonl
/kaggle/input/datasets/faryatgk10/greetings/fang_greetings_test.jsonl
```

Le script a été vérifié syntaxiquement, mais son entraînement n’a pas été exécuté dans cet environnement. Les scores du modèle après continued training doivent donc être mesurés sur Kaggle ou sur une GPU avant de conclure à une amélioration.
