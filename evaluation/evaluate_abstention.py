
import json

from pathlib import Path
from src.rag import RAGPipeline


dataset = json.loads(
    Path("evaluation/golden.json").read_text(
        encoding="utf-8"
    )
)

pipeline = RAGPipeline()

counts = {
    "correct_answer_action": 0,
    "correct_abstention": 0,
    "false_abstention": 0,
    "unsupported_answer_action": 0,
    "system_error": 0
}

for example in dataset:

    try:
        result = pipeline.ask(example["question"])

        if result["status"] not in {"ok", "no_evidence"}:
            counts["system_error"] += 1
            continue

        abstained = result["insufficient_evidence"]

        if example["answerable"]:

            key = (
                "false_abstention"
                if abstained
                else "correct_answer_action"
            )

        else:

            key = (
                "correct_abstention"
                if abstained
                else "unsupported_answer_action"
            )

        counts[key] += 1

    except Exception:
        counts["system_error"] += 1

print(json.dumps(counts, indent=2))
