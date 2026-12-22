# Dataset final Fang ↔ français

## Contenu

- **16199 paires de traduction uniques** avant augmentation de forme.
- **36726 lignes de traduction**, dans les deux directions.
- **5236 lignes de conversation**.
- **9493 entrées lexicales/grammaticales de relecture**.
- **51455 lignes au total** dans `fang_final_all.jsonl`.

Aucun plafond arbitraire de lignes n’a été appliqué.

## Fichiers

- `fang_final_all.jsonl` : dataset riche complet, avec les formes de relecture.
- `fang_final_train.jsonl`, `fang_final_validation.jsonl`, `fang_final_test.jsonl` : partitions utilisables pour l’entraînement et l’évaluation.
- `fang_final_pairs.jsonl` : métadonnées des paires uniques.
- `fang_final_conversations.jsonl` : conversations.
- `fang_final_lexical.jsonl` : vocabulaire et entrées grammaticales à relire.
- `fang_final_review.jsonl` : formes synthétiques, candidates ou en conflit, à ne pas utiliser sans validation.
- `fang_final_audit.json` : contrôles et distributions.

## Volumes des partitions éligibles

- Train : **21501 lignes / 7013 paires**.
- Validation : **2904 lignes / 955 paires**.
- Test : **2875 lignes / 954 paires**.

## Sources

Le dataset consolide les datasets global, thématique et greeting du dépôt, ainsi que les corpus uploadés de phrases simples/complexes, dialogues, questions, conjugaisons, noms, verbes, pronoms, particules, pluriels, possessifs, vocabulaire et animaux. Les doublons canoniques sont fusionnés ; les variantes de forme sont conservées dans les métadonnées.

## Normalisation et augmentation

La déduplication utilise NFC, la casse, les espaces, les apostrophes, les traits d’union et la ponctuation, en conservant la distinction entre `?`, `!` et `.`. L’augmentation est limitée à des variantes de forme sûres : minuscules et, occasionnellement, suppression d’un point final. Elle ne crée aucune nouvelle traduction sémantique.

## Partitions et relecture

Les paires et les dialogues sont assignés au niveau de leur groupe pour éviter les fuites entre partitions. Les formes synthétiques, candidates, faible confiance ou en conflit sont placées dans `review` et ne sont pas incluses dans les partitions d’entraînement. Les entrées marquées `native_review_required` doivent être relues par un locuteur natif.

Les groupes de paires et de dialogues sont rééquilibrés vers une cible approximative de 80 % train, 10 % validation et 10 % test, sans déplacer un groupe partiellement. Les distributions réelles restent documentées dans l’audit. Une égalité parfaite de toutes les catégories exigerait de supprimer des données ou d’inventer des traductions. L exhaustivité de tout le vocabulaire, de toutes les conversations et de tous les temps verbaux ne peut pas être garantie avec les seules sources disponibles.

## Contrôle

Audit : **OK**. Chevauchements de paires : 0. Chevauchements de groupes de conversation : 0. Fuites test/exclusion détectées : 0. Formes essentielles manquantes dans le train : 0.
