import json
import os
import re
import unicodedata
from collections import defaultdict

SEED = 42

GLOBAL_TRAIN_FILE = "/kaggle/input/datasets/faryatgk10/global-data/fang_global_train.jsonl"
GLOBAL_VAL_FILE = "/kaggle/input/datasets/faryatgk10/global-data/fang_global_validation.jsonl"
GLOBAL_TEST_FILE = "/kaggle/input/datasets/faryatgk10/test-global/fang_global_test (1).jsonl"
GREETING_TRAIN_FILE = "/kaggle/input/datasets/faryatgk10/greetings-fang/fang_greetings_train.jsonl"
GREETING_VAL_FILE = "/kaggle/input/datasets/faryatgk10/greetings-fang/fang_greetings_validation.jsonl"
GREETING_TEST_FILE = "/kaggle/input/datasets/faryatgk10/greetings-fang/fang_greetings_test.jsonl"

SOURCE_FILES = {
    "global": {
        "train": GLOBAL_TRAIN_FILE,
        "validation": GLOBAL_VAL_FILE,
        "test": GLOBAL_TEST_FILE,
    },
    "greetings": {
        "train": GREETING_TRAIN_FILE,
        "validation": GREETING_VAL_FILE,
        "test": GREETING_TEST_FILE,
    },
}

PRETRAINED_MODEL = os.environ.get(
    "PRETRAINED_MODEL",
    "/kaggle/working/fang_v1.5/checkpoint-1862",
)
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./fang_translation_only")
GREETING_REPETITIONS = 5

TRANSLATION_INPUT_LENGTH = 128
TRANSLATION_TARGET_LENGTH = 128
EVAL_BATCH_SIZE = 8
FANG_PREFIX = "translate Fang to French: "
FRENCH_PREFIX = "translate French to Fang: "


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def clean_text(value):
    value = unicodedata.normalize("NFC", value or "").strip().replace("’", "'")
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"\s+([?!])", r"\1", value).strip()


def normalize_input(value):
    text = clean_text(value)
    lowered = text.lower()
    for prefix in (FANG_PREFIX, FRENCH_PREFIX):
        if lowered.startswith(prefix.lower()):
            content = clean_text(text[len(prefix):]).lower()
            return prefix + unicodedata.normalize("NFC", content)
    return unicodedata.normalize("NFC", lowered)


def canon_fang(value):
    value = clean_text(value).lower()
    value = re.sub(r"[‐-―−]", "-", value)
    return re.sub(r"[,.;:]+$", "", value).strip()


def canon_french(value):
    value = clean_text(value).lower()
    value = re.sub(r"[‐-―−]", "-", value).replace("-", " ")
    value = re.sub(r'[,.;:/\\()\[\]{}"]+', " ", value)
    value = re.sub(r"\s*'\s*", "'", value)
    value = re.sub(r"\s+([?!])", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def parse_translation(row):
    if row.get("task", "translation") != "translation":
        return None
    text = row.get("input", "")
    lowered = text.lower()
    if lowered.startswith(FANG_PREFIX.lower()):
        fang = text[len(FANG_PREFIX):]
        french = row.get("output", "")
        direction = "fang_to_french"
    elif lowered.startswith(FRENCH_PREFIX.lower()):
        fang = row.get("output", "")
        french = text[len(FRENCH_PREFIX):]
        direction = "french_to_fang"
    else:
        return None
    if not fang or not french:
        return None
    key = canon_fang(fang), canon_french(french)
    if not key[0] or not key[1]:
        return None
    return key, direction


def choose_partition(items):
    if any(item["partition"] == "test" for item in items):
        return "test"
    if any(
        item["source"] == "greetings" and item["partition"] == "validation"
        for item in items
    ):
        return "validation"
    if any(
        item["source"] == "greetings" and item["partition"] == "train"
        for item in items
    ):
        return "train"
    if any(item["partition"] == "validation" for item in items):
        return "validation"
    return "train"


def build_translation_partitions(source_files):
    records_by_key = defaultdict(list)
    source_rows = {}

    for source in ("global", "greetings"):
        for partition in ("train", "validation", "test"):
            path = source_files[source][partition]
            if not os.path.exists(path):
                if source == "global" and partition == "test":
                    continue
                raise FileNotFoundError(f"Fichier introuvable: {path}")
            count = 0
            for row in read_jsonl(path):
                parsed = parse_translation(row)
                if parsed is None:
                    continue
                key, direction = parsed
                records_by_key[key].append({
                    "key": key,
                    "direction": direction,
                    "source": source,
                    "partition": partition,
                    "row": {
                        "input": normalize_input(row["input"]),
                        "output": clean_text(row["output"]),
                        "task": "translation",
                    },
                })
                count += 1
            source_rows[f"{source}_{partition}"] = count

    partitions = {
        "train": [],
        "validation": [],
        "test": [],
    }
    incomplete_pairs = 0

    for key in sorted(records_by_key):
        items = records_by_key[key]
        partition = choose_partition(items)
        candidates = [
            item for item in items
            if item["partition"] == partition
        ]
        candidates.sort(key=lambda item: item["source"] != "greetings")
        by_direction = {}
        for item in candidates:
            by_direction.setdefault(item["direction"], item)
        if len(by_direction) != 2:
            incomplete_pairs += 1

        greeting_train = partition == "train" and any(
            item["source"] == "greetings" and item["partition"] == "train"
            for item in items
        )
        greeting_test = partition == "test" and any(
            item["source"] == "greetings" and item["partition"] == "test"
            for item in items
        )
        global_test = partition == "test" and any(
            item["source"] == "global" and item["partition"] == "test"
            for item in items
        )

        for direction in ("fang_to_french", "french_to_fang"):
            item = by_direction.get(direction)
            if item is None:
                continue
            partitions[partition].append({
                "row": item["row"],
                "key": key,
                "direction": direction,
                "greeting_train": greeting_train,
                "greeting_test": greeting_test,
                "global_test": global_test,
            })

    for partition in partitions:
        partitions[partition].sort(
            key=lambda entry: (entry["key"], entry["direction"])
        )

    keys_by_partition = {
        partition: {entry["key"] for entry in entries}
        for partition, entries in partitions.items()
    }
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        if keys_by_partition[left] & keys_by_partition[right]:
            raise AssertionError(f"Chevauchement entre {left} et {right}")

    for partition, entries in partitions.items():
        directional_keys = [
            (entry["key"], entry["direction"])
            for entry in entries
        ]
        if len(directional_keys) != len(set(directional_keys)):
            raise AssertionError(f"Doublon direction dans {partition}")

    stats = {
        "source_rows": source_rows,
        "unique_pairs": len(records_by_key),
        "incomplete_pairs": incomplete_pairs,
    }
    return partitions, stats


def normalize(text):
    return clean_text(text).lower()


def generate_predictions(tokenizer, model, examples):
    import torch

    predictions = []
    for start in range(0, len(examples), EVAL_BATCH_SIZE):
        batch = examples[start:start + EVAL_BATCH_SIZE]
        inputs = [normalize_input(example["input"]) for example in batch]
        encoded = tokenizer(
            inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=TRANSLATION_INPUT_LENGTH,
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=TRANSLATION_TARGET_LENGTH,
                num_beams=4,
                no_repeat_ngram_size=3,
            )
        predictions.extend(
            tokenizer.batch_decode(output, skip_special_tokens=True)
        )
    return predictions


def evaluate(tokenizer, model, examples, label):
    import sacrebleu

    if not examples:
        print(f"Aucun exemple pour {label}")
        return
    predictions = generate_predictions(tokenizer, model, examples)
    references_text = [example["output"] for example in examples]
    for example, prediction in list(zip(examples, predictions))[:10]:
        print("Entrée    :", example["input"])
        print("Attendu   :", example["output"])
        print("Prédiction:", prediction)
        print("-" * 50)
    references = [references_text]
    bleu = sacrebleu.corpus_bleu(predictions, references).score
    chrf = sacrebleu.corpus_chrf(predictions, references).score
    exact_match = 100 * sum(
        normalize(prediction) == normalize(reference)
        for prediction, reference in zip(predictions, references_text)
    ) / len(examples)
    print(f"BLEU ({label}):", bleu)
    print(f"chrF ({label}):", chrf)
    print(f"Exact match ({label}):", exact_match)


def main():
    import torch
    from datasets import Dataset
    from transformers import (
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        T5ForConditionalGeneration,
        T5Tokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(SEED)
    print(f"GPU disponible: {torch.cuda.is_available()}")
    print(
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if GREETING_REPETITIONS < 1:
        raise ValueError("GREETING_REPETITIONS doit être supérieur ou égal à 1")

    partitions, stats = build_translation_partitions(SOURCE_FILES)
    print("Lignes traduction lues:", stats["source_rows"])
    print("Paires uniques:", stats["unique_pairs"])
    print("Paires avec une seule direction:", stats["incomplete_pairs"])
    for partition, entries in partitions.items():
        print(f"{partition}: {len(entries)} lignes avant répétition")

    train_entries = partitions["train"]
    greeting_train_entries = [
        entry for entry in train_entries
        if entry["greeting_train"]
    ]
    other_train_entries = [
        entry for entry in train_entries
        if not entry["greeting_train"]
    ]
    train_rows = [entry["row"] for entry in other_train_entries]
    for _ in range(GREETING_REPETITIONS):
        train_rows.extend(entry["row"] for entry in greeting_train_entries)

    validation_rows = [
        entry["row"] for entry in partitions["validation"]
    ]
    test_rows = [entry["row"] for entry in partitions["test"]]
    greeting_test_rows = [
        entry["row"] for entry in partitions["test"]
        if entry["greeting_test"]
    ]
    global_test_rows = [
        entry["row"] for entry in partitions["test"]
        if entry["global_test"]
    ]

    print("Greeting train:", len(greeting_train_entries))
    print("Répétitions greeting:", GREETING_REPETITIONS)
    print("Train final:", len(train_rows))
    print("Validation finale:", len(validation_rows))
    print("Test final:", len(test_rows))

    for rows in (train_rows, validation_rows, test_rows):
        if not rows:
            raise ValueError("Une partition est vide")
        if any(row["task"] != "translation" for row in rows):
            raise AssertionError("Une ligne non traduction a été conservée")
        if any(
            not row["input"].startswith((FANG_PREFIX, FRENCH_PREFIX))
            for row in rows
        ):
            raise AssertionError("Une entrée sans préfixe traduction a été conservée")

    train_dataset = Dataset.from_list(train_rows)
    validation_dataset = Dataset.from_list(validation_rows)

    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained(PRETRAINED_MODEL)

    def preprocess(examples):
        inputs = [normalize_input(text) for text in examples["input"]]
        targets = [clean_text(text) for text in examples["output"]]
        model_inputs = tokenizer(
            inputs,
            max_length=TRANSLATION_INPUT_LENGTH,
            truncation=True,
        )
        labels = tokenizer(
            text_target=targets,
            max_length=TRANSLATION_TARGET_LENGTH,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_dataset.map(
        preprocess,
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Tokenisation train",
    )
    tokenized_validation = validation_dataset.map(
        preprocess,
        batched=True,
        remove_columns=validation_dataset.column_names,
        desc="Tokenisation validation",
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        warmup_steps=100,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
        ),
        processing_class=tokenizer,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2,
                early_stopping_threshold=0.0,
            )
        ],
    )

    trainer.train()

    best_checkpoint = trainer.state.best_model_checkpoint
    if best_checkpoint:
        model = T5ForConditionalGeneration.from_pretrained(best_checkpoint)
    else:
        model = trainer.model

    model.to(device)
    model.eval()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("Modèle de base:", PRETRAINED_MODEL)
    print("Meilleur checkpoint:", best_checkpoint)
    print("Meilleure loss de validation:", trainer.state.best_metric)
    print("Modèle traduction sauvegardé:", OUTPUT_DIR)

    if global_test_rows:
        evaluate(tokenizer, model, global_test_rows, "global_test_translation")
    if greeting_test_rows:
        evaluate(tokenizer, model, greeting_test_rows, "greetings_test")
    if test_rows:
        evaluate(tokenizer, model, test_rows, "translation_test_all")


if __name__ == "__main__":
    main()
