from .core import to_bio

DATASET = "DFKI-SLT/few-nerd"
DATASET_CONFIG = "supervised"


def load_data(level, train_limit, validation_limit, test_limit, seed):
    from datasets import load_dataset

    raw = load_dataset(DATASET, DATASET_CONFIG)
    column = "fine_ner_tags" if level == "fine" else "ner_tags"
    labels = raw["train"].features[column].feature.names
    limits = {"train": train_limit, "validation": validation_limit, "test": test_limit}
    samples = {}
    for split, limit in limits.items():
        part = raw[split].shuffle(seed=seed)
        if limit:
            part = part.select(range(min(limit, len(part))))
        samples[split] = []
        for item in part:
            tokens = item["tokens"]
            tags = to_bio([labels[i] for i in item[column]])
            if len(tags) != len(tokens):
                raise ValueError(f"Token/label lengths differ in {split}, id {item['id']}")
            samples[split].append({"id": item["id"], "tokens": tokens, "tags": tags})
    return samples, labels
