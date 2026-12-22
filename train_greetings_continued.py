import json
import os
import re
import unicodedata

import sacrebleu
import torch
from datasets import Dataset, load_dataset
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    T5ForConditionalGeneration,
    T5Tokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

SEED = 42
set_seed(SEED)

print(f"GPU disponible: {torch.cuda.is_available()}")
print(
    f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GLOBAL_TRAIN_FILE = "/kaggle/input/datasets/faryatgk10/global-data/fang_global_train.jsonl"
GLOBAL_VAL_FILE = "/kaggle/input/datasets/faryatgk10/global-data/fang_global_validation.jsonl"
GLOBAL_TEST_FILE = "/kaggle/input/datasets/faryatgk10/test-global/fang_global_test (1).jsonl"
GREETING_TRAIN_FILE = "/kaggle/input/datasets/faryatgk10/greetings/fang_greetings_train.jsonl"
GREETING_VAL_FILE = "/kaggle/input/datasets/faryatgk10/greetings/fang_greetings_validation.jsonl"
GREETING_TEST_FILE = "/kaggle/input/datasets/faryatgk10/greetings/fang_greetings_test.jsonl"

PRETRAINED_MODEL = "/kaggle/working/fang_v1.2/checkpoint-4490"
OUTPUT_DIR = "./fang_v1.4_greetings"
GREETING_REPETITIONS = 5

TRANSLATION_INPUT_LENGTH = 128
TRANSLATION_TARGET_LENGTH = 128
CONVERSATION_INPUT_LENGTH = 512
CONVERSATION_TARGET_LENGTH = 256
EVAL_BATCH_SIZE = 4
FANG_PREFIX = "translate Fang to French: "
FRENCH_PREFIX = "translate French to Fang: "

global_data_files = {
    "train": GLOBAL_TRAIN_FILE,
    "validation": GLOBAL_VAL_FILE,
}
if os.path.exists(GLOBAL_TEST_FILE):
    global_data_files["test"] = GLOBAL_TEST_FILE

global_datasets = load_dataset("json", data_files=global_data_files)
greeting_datasets = load_dataset(
    "json",
    data_files={
        "train": GREETING_TRAIN_FILE,
        "validation": GREETING_VAL_FILE,
        "test": GREETING_TEST_FILE,
    },
)


def clean_text(value):
    value = unicodedata.normalize("NFC", value or "").strip().replace("’", "'")
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"\s+([?!])", r"\1", value).strip()


def canon_fang(value):
    value = clean_text(value).lower()
    value = re.sub(r"[‐-―−]", "-", value)
    return re.sub(r"[,.;:]+$", "", value).strip()


def canon_french(value):
    value = clean_text(value).lower()
    value = re.sub(r"[‐-―−]", "-", value).replace("-", " ")
    value = re.sub(r"[,.;:/\\()\[\]{}\"]+", " ", value)
    value = re.sub(r"\s*'\s*", "'", value)
    value = re.sub(r"\s+([?!])", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def canon_any(value):
    value = clean_text(value).lower()
    value = re.sub(r"[‐-―−]", "-", value)
    value = re.sub(r"[^\w\s'?!]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s*'\s*", "'", value)
    value = re.sub(r"\s+([?!])", r"\1", value)
    return re.sub(r"\s+", " ", value).strip()


def row_key(row):
    if row.get("task") == "conversation":
        return "conversation", canon_any(row["input"])
    text = row["input"]
    if text.startswith(FANG_PREFIX):
        fang = text[len(FANG_PREFIX):]
        french = row["output"]
    elif text.startswith(FRENCH_PREFIX):
        fang = row["output"]
        french = text[len(FRENCH_PREFIX):]
    else:
        return "other", canon_any(text), canon_any(row["output"])
    return "translation", canon_fang(fang), canon_french(french)


def simplify(row):
    return {
        "input": row["input"],
        "output": row["output"],
        "task": row.get("task", "translation"),
    }


greeting_train_keys = {
    row_key(row) for row in greeting_datasets["train"]
}
greeting_eval_keys = {
    row_key(row)
    for row in list(greeting_datasets["validation"])
    + list(greeting_datasets["test"])
}

global_train = global_datasets["train"].filter(
    lambda row: row_key(row) not in greeting_eval_keys
)
global_validation = global_datasets["validation"].filter(
    lambda row: row_key(row) not in greeting_train_keys
)
if "test" in global_datasets:
    global_test = global_datasets["test"].filter(
        lambda row: row_key(row) not in greeting_train_keys | greeting_eval_keys
    )
else:
    global_test = None

train_rows = [simplify(row) for row in global_train]
for _ in range(GREETING_REPETITIONS):
    train_rows.extend(simplify(row) for row in greeting_datasets["train"])
validation_rows = [simplify(row) for row in global_validation]
validation_rows.extend(simplify(row) for row in greeting_datasets["validation"])

train_dataset = Dataset.from_list(train_rows)
validation_dataset = Dataset.from_list(validation_rows)

train_translation_keys = {
    row_key(row) for row in train_rows if row["task"] == "translation"
}
validation_translation_keys = {
    row_key(row) for row in validation_rows if row["task"] == "translation"
}
assert not train_translation_keys & validation_translation_keys

if global_test is not None:
    global_test_rows = [simplify(row) for row in global_test]
    global_test_keys = {
        row_key(row) for row in global_test_rows if row["task"] == "translation"
    }
    assert not train_translation_keys & global_test_keys
    assert not validation_translation_keys & global_test_keys
else:
    global_test_rows = []

greeting_test_rows = [simplify(row) for row in greeting_datasets["test"]]
print("Global train filtré:", len(global_train))
print("Global validation filtrée:", len(global_validation))
print("Greeting train:", len(greeting_datasets["train"]))
print("Greeting validation:", len(greeting_datasets["validation"]))
print("Greeting test:", len(greeting_datasets["test"]))
print("Train final:", len(train_dataset))
print("Validation finale:", len(validation_dataset))
print("Répétitions greeting:", GREETING_REPETITIONS)

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained(PRETRAINED_MODEL)


def preprocess(examples):
    raw_tasks = examples.get("task") or [
        "translation"
    ] * len(examples["input"])
    tasks = [
        task if task in {"translation", "conversation"} else "translation"
        for task in raw_tasks
    ]
    input_ids = [None] * len(tasks)
    attention_mask = [None] * len(tasks)
    labels = [None] * len(tasks)
    configurations = [
        ("translation", TRANSLATION_INPUT_LENGTH, TRANSLATION_TARGET_LENGTH),
        ("conversation", CONVERSATION_INPUT_LENGTH, CONVERSATION_TARGET_LENGTH),
    ]
    for task, input_limit, target_limit in configurations:
        indices = [
            index
            for index, example_task in enumerate(tasks)
            if example_task == task
        ]
        if not indices:
            continue
        inputs = [examples["input"][index] for index in indices]
        targets = [examples["output"][index] for index in indices]
        encoded = tokenizer(
            inputs,
            max_length=input_limit,
            truncation=True,
        )
        encoded_labels = tokenizer(
            text_target=targets,
            max_length=target_limit,
            truncation=True,
        )
        for position, index in enumerate(indices):
            input_ids[index] = encoded["input_ids"][position]
            attention_mask[index] = encoded["attention_mask"][position]
            labels[index] = encoded_labels["input_ids"][position]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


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
    num_train_epochs=2,
    learning_rate=1e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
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

print("Meilleur checkpoint:", best_checkpoint)
print("Meilleure loss de validation:", trainer.state.best_metric)
print("Modèle sauvegardé:", OUTPUT_DIR)


def generate_predictions(examples):
    predictions = []
    for start in range(0, len(examples), EVAL_BATCH_SIZE):
        batch = examples[start:start + EVAL_BATCH_SIZE]
        is_conversation = any(
            example.get("task") == "conversation" for example in batch
        )
        if is_conversation:
            input_limit = CONVERSATION_INPUT_LENGTH
            max_new_tokens = CONVERSATION_TARGET_LENGTH
        else:
            input_limit = TRANSLATION_INPUT_LENGTH
            max_new_tokens = TRANSLATION_TARGET_LENGTH
        encoded = tokenizer(
            [example["input"] for example in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=input_limit,
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                no_repeat_ngram_size=3,
            )
        predictions.extend(
            tokenizer.batch_decode(output, skip_special_tokens=True)
        )
    return predictions


def normalize(text):
    text = clean_text(text).lower()
    return re.sub(r"\s+", " ", text)


def evaluate(examples, label):
    if not examples:
        print(f"Aucun exemple pour {label}")
        return
    predictions = generate_predictions(examples)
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


evaluate(greeting_test_rows, "greetings_test")
if global_test_rows:
    evaluate(
        [row for row in global_test_rows if row["task"] == "translation"],
        "global_test_translation",
    )
    evaluate(
        [row for row in global_test_rows if row["task"] == "conversation"],
        "global_test_conversation",
    )
