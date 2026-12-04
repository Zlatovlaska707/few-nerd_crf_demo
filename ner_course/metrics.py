from .core import normalize_bio


def evaluate(gold, predicted):
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
    from seqeval.scheme import IOB2

    if len(gold) != len(predicted) or any(len(g) != len(p) for g, p in zip(gold, predicted)):
        raise ValueError("Prediction and gold lengths differ")
    predicted = [normalize_bio(tags) for tags in predicted]
    kwargs = {"mode": "strict", "scheme": IOB2, "zero_division": 0}
    total = sum(map(len, gold))
    report = classification_report(gold, predicted, output_dict=True, **kwargs)
    # seqeval/sklearn can return numpy int64 supports, which JSON cannot encode.
    report = {label: {key: value.item() if hasattr(value, "item") else value
                      for key, value in scores.items()} for label, scores in report.items()}
    return {"precision": float(precision_score(gold, predicted, **kwargs)),
            "recall": float(recall_score(gold, predicted, **kwargs)),
            "f1": float(f1_score(gold, predicted, **kwargs)),
            "token_accuracy": sum(a == b for g, p in zip(gold, predicted)
                                  for a, b in zip(g, p)) / max(1, total),
            "per_type": report}
