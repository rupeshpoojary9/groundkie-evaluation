"""Score adapted documents (JSONL) and a document-keyed prediction map (JSON)."""
import argparse
import json
from pathlib import Path

from groundkie.scorer import score_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('documents', type=Path)
    parser.add_argument('predictions', type=Path)
    options = parser.parse_args()
    with options.documents.open(encoding='utf-8') as fh:
        documents = [json.loads(line) for line in fh if line.strip()]
    predictions = json.loads(options.predictions.read_text(encoding='utf-8'))
    result = score_all(documents, predictions)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
