# Dataset global Fang ↔ français et conversations

## Volumes

Aucun plafond de lignes n’a été appliqué.

- `fang_global_train.jsonl` : **28 728 lignes** — 24 228 de traduction et 4 500 de conversation.
- `fang_global_validation.jsonl` : **1 250 lignes** — 1 000 de traduction et 250 de conversation.
- `fang_global_test.jsonl` : **970 lignes** — 720 de traduction et 250 de conversation.
- `fang_global_all.jsonl` : **30 948 lignes**, union des trois partitions.
- `fang_global_audit.json` : résultats du contrôle indépendant.

## Sources fusionnées

- Traduction : `fang_francais_train_all_unique.jsonl`, `fang_francais_train_10000.jsonl`, `val.jsonl` et `test.tsv`.
- Conversations : les partitions `fang_conversations_train.jsonl`, `fang_conversations_validation.jsonl` et `fang_conversations_test.jsonl`.
- Thématique : les paires et partitions de `fang_thematiques_pairs.jsonl`.

Les fichiers unions `fang_conversations_5000.jsonl` et `fang_thematiques_5000.jsonl` ont été vérifiés comme identiques à leurs partitions et n’ont pas été comptés une seconde fois.

## Normalisation des variantes

La comparaison utilise NFC, minuscules, espaces, apostrophes, traits d’union et variantes de ponctuation. Les points d’interrogation et d’exclamation sont conservés pour ne pas confondre une affirmation et une question.

Ainsi, les formes suivantes ont la même clé de déduplication :

```text
oui,ça va
oui, ça va
oui ça va
```

Une forme représentative est conservée dans les fichiers ; `variant_count` indique le nombre de formes texte distinctes fusionnées.

## Partitions et contrôle

- Les deux directions d’une paire restent dans la même partition.
- Les tours d’un même dialogue restent dans la même partition.
- La priorité de sélection est test, puis validation, puis train.
- Pour les paires de traduction, les entrées Fang et françaises normalisées sont uniques dans le dataset global.
- Aucun chevauchement de groupes ou d’entrées entre partitions n’a été détecté.
- Aucun chevauchement avec `test.tsv` ou `exclude_from_training.tsv` n’a été détecté dans train/validation.
- 732 paires redondantes ou en conflit de nœuds normalisés ont été écartées du dataset global. Le fichier original `test.tsv` reste inchangé ; quatre variantes françaises dupliquées ont été consolidées uniquement dans le test global.

## Schéma

Chaque ligne contient `input`, `output`, `task`, `domain`, `direction`, `group_id`, `source`, `pair_id`, `dialogue_id`, `theme`, `subtheme`, `origin`, `template`, `review_status`, `langue`, `target_turn` et `variant_count`.

Les colonnes supplémentaires sont compatibles avec les scripts d’entraînement existants qui suppriment les colonnes inutiles.

## Relecture linguistique

Les paires thématiques marquées `synthetic_from_corpus` et `native_review_required` sont synthétiques et doivent être relues par un locuteur natif, particulièrement pour le voyage. Les autres sources sont marquées `native_review_recommended`.
