# Eval placeholder
import argparse
import json
from pathlib import Path
from src.controller import ControllerAgent


def load_dataset(path: str):
    data = []
    with open(path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def evaluate(dataset_path: str):
    agent = ControllerAgent()
    dataset = load_dataset(dataset_path)

    total = 0
    correct = 0
    results = []

    for item in dataset:
        q = item.get("query") or item.get("question")
        gold = item.get("answer")

        if not q or not gold:
            continue

        pred = agent.answer(q)

        total += 1
        is_correct = str(gold).strip().lower() in str(pred).strip().lower()
        if is_correct:
            correct += 1

        results.append({
            "query": q,
            "gold": gold,
            "pred": pred,
            "correct": is_correct
        })

        print(f"Q: {q}\nGold: {gold}\nPred: {pred}\n✓ Correct={is_correct}\n{'-'*50}")

    acc = (correct / total * 100) if total > 0 else 0
    print(f"\nDataset: {dataset_path}")
    print(f"Total={total} | Correct={correct} | Accuracy={acc:.2f}%")

    # Save results
    out_file = Path(dataset_path).with_suffix(".results.jsonl")
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"Saved detailed results → {out_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True,
                    help="Path to dataset JSONL file (e.g., data/lama_subset.jsonl)")
    args = ap.parse_args()

    evaluate(args.dataset)


if __name__ == "__main__":
    main()

