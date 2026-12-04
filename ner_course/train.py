"""Train a CRF and save the model together with its evaluation metrics."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import features, spans
from .data import DATASET, DATASET_CONFIG, load_data
from .metrics import evaluate
from .models import DictionaryBaseline, predict_crf


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def positive(value):
    number = nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def select_crf(train, validation, iterations):
    from sklearn_crfsuite import CRF

    x_train = [features(row["tokens"]) for row in train]
    y_train = [row["tags"] for row in train]
    x_validation = [features(row["tokens"]) for row in validation]
    y_validation = [row["tags"] for row in validation]

    best_model, best_f1 = None, -1.0
    for c2 in (0.1, 0.5):
        model = CRF(algorithm="lbfgs", c1=0.1, c2=c2, max_iterations=iterations,
                    all_possible_transitions=True)
        model.fit(x_train, y_train)
        f1 = evaluate(y_validation, predict_crf(model, x_validation))["f1"]
        print(f"c2={c2}: validation F1={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_model, best_f1 = model, f1
    return best_model, best_f1


def save_results(out, bundle, metrics, *, test_rows, predictions):
    import joblib

    # Publish the directory only after all evaluation files have been written.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        joblib.dump(bundle, staged / "model.joblib")
        (staged / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        with (staged / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row, tags in zip(test_rows, predictions, strict=True):
                record = {**row, "predicted_tags": tags, "gold_entities": spans(row["tags"]),
                          "predicted_entities": spans(tags)}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        staged.rename(out)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a Few-NERD CRF on CPU")
    parser.add_argument("--level", choices=("fine", "coarse"), default="fine")
    parser.add_argument("--train-limit", type=nonnegative, default=300, help="0 = full training split")
    parser.add_argument("--validation-limit", type=nonnegative, default=150, help="0 = full validation split")
    parser.add_argument("--test-limit", type=nonnegative, default=150, help="0 = full test split")
    parser.add_argument("--iterations", type=positive, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="New output directory (default: outputs/run-<timestamp>)")
    args = parser.parse_args()
    out = args.output or Path("outputs") / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    out = out.absolute()
    if out.exists():
        parser.error(f"Output directory already exists: {out}. Choose a new path with --output.")

    print("Loading Few-NERD (SUP)...", flush=True)
    data, labels = load_data(args.level, args.train_limit, args.validation_limit, args.test_limit, args.seed)
    model, validation_f1 = select_crf(data["train"], data["validation"], args.iterations)
    baseline = DictionaryBaseline().fit(data["train"])

    test = data["test"]
    y_test = [row["tags"] for row in test]
    predictions = predict_crf(model, [features(row["tokens"]) for row in test])
    experiment = {
        "dataset": DATASET,
        "dataset_config": DATASET_CONFIG,
        "level": args.level,
        "seed": args.seed,
        "sentences": {split: len(rows) for split, rows in data.items()},
        "iterations": args.iterations,
        "c1": model.c1,
        "c2": model.c2,
        "validation_f1": validation_f1,
    }
    results = {"CRF": evaluate(y_test, predictions), "Dictionary": evaluate(y_test, baseline.predict(test))}
    save_results(out, {"model": model, "level": args.level, "labels": labels, "config": experiment},
                 {"experiment": experiment, **results}, test_rows=test, predictions=predictions)

    print(json.dumps({name: {metric: value for metric, value in scores.items() if metric != "per_type"}
                      for name, scores in results.items()}, indent=2))
    print(f"Saved model.joblib, metrics.json and predictions.jsonl to {out}", flush=True)


if __name__ == "__main__":
    main()
