# Dataset thématique Fang ↔ français

## Contenu

- **5 000 paires uniques**, soit **10 000 lignes** dans `fang_thematiques_5000.jsonl` : une ligne Fang → français et une ligne français → Fang par paire.
- Quotas de paires : **1 000 voyage**, **1 200 travail**, **1 400 cuisine** et **1 400 maison**.
- Partitions disjointes par paire :
  - `fang_thematiques_train.jsonl` : **4 500 paires / 9 000 lignes** ;
  - `fang_thematiques_validation.jsonl` : **250 paires / 500 lignes** ;
  - `fang_thematiques_test.jsonl` : **250 paires / 500 lignes**.
- `fang_thematiques_pairs.jsonl` contient une ligne par paire avec sa partition et ses métadonnées, pour faciliter la relecture.
- `fang_thematiques_audit.json` contient les résultats du contrôle automatique.

## Métadonnées

Chaque ligne de training contient `pair_id`, `theme`, `subtheme`, `origin`, `template`, `review_status`, `direction`, `input` et `output`. Les colonnes supplémentaires sont ignorées par les scripts d’entraînement existants qui suppriment les colonnes inutiles.

- `origin=corpus_lexique` : 132 paires issues du lexique du corpus.
- `origin=synthetic_from_corpus` : 4 868 paires construites à partir du lexique et des conjugaisons attestées.
- `review_status=native_review_required` : la forme synthetic doit être relue par un locuteur natif avant usage linguistique ou publication comme données de référence.
- `review_status=corpus_lexique_review_recommended` : relecture recommandée pour les entrées lexicales.

## Avertissement linguistique

Les phrases synthétiques ne sont **pas des phrases attestées**. Elles servent à élargir les thèmes voyage, travail, cuisine et maison à partir du corpus disponible. Le thème voyage est particulièrement dépendant du lexique et des combinaisons synthétiques. Une validation par un locuteur natif est nécessaire, notamment pour les transports, les lieux et les constructions modales.

## Contrôles effectués

- 5 000 paires et 10 000 lignes dans le fichier complet.
- 5 000 entrées Fang et 5 000 entrées françaises uniques après normalisation.
- 10 000 entrées `input` et 10 000 sorties `output` uniques dans le fichier complet.
- Directions équilibrées : 5 000 dans chaque sens.
- Aucun chevauchement de paires entre train, validation et test.
- Aucun chevauchement canonique détecté avec `fang_francais_train_all_unique.jsonl`, `val.jsonl`, `test.tsv` ou `exclude_from_training.tsv`.
- Aucune discordance de point d’interrogation et aucune paire d’en-tête détectée.
