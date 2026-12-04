import argparse
import json
from pathlib import Path

from .core import features, normalize_bio, spans, to_bio, tokenize


def format_prediction(text, tokens, offsets, tags):
    entities = [{"text": text[offsets[a][0]:offsets[b - 1][1]], "type": kind,
                 "start": offsets[a][0], "end": offsets[b - 1][1]}
                for a, b, kind in spans(tags)]
    return json.dumps({"text": text, "tokens": tokens, "tags": tags,
                       "entities": entities}, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="NER prediction with a trained Few-NERD CRF")
    parser.add_argument("--model", type=Path, default=Path("pretrained/model.joblib"))
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    import joblib

    # Only load locally trained/trusted joblib files (pickle format).
    bundle = joblib.load(args.model)
    tokens, offsets = tokenize(args.text)
    raw_tags = bundle["model"].predict_single(features(tokens)) if tokens else []
    tags = to_bio(raw_tags) if bundle.get("label_scheme") == "IO" else normalize_bio(raw_tags)
    print(format_prediction(args.text, tokens, offsets, tags))


if __name__ == "__main__":
    main()
