
import json

from pathlib import Path
from statistics import mean, median
from time import perf_counter

from src.retrieval import RetrievalPipeline
from evaluation.metrics import evaluate_ranking


dataset = json.loads(
    Path("evaluation/golden.json").read_text(
        encoding="utf-8"
    )
)

pipeline = RetrievalPipeline()

K = 5

strategies = {
    "dense": lambda q: pipeline.retriever.dense_search(
        q, top_k=K
    ),

    "hybrid": lambda q: pipeline.retriever.search(
        q,
        top_k=K,
        candidate_k=40
    ),

    "reranked": lambda q: pipeline.search(
        q,
        top_k=K,
        candidate_k=20
    )["results"]
}


def evaluate_strategy(name, search):

    records = []

    # Warm up the models
    search("What is the research methodology?")

    for example in dataset:

        if not example["answerable"]:
            continue

        start = perf_counter()

        results = search(example["question"])

        latency = (perf_counter() - start) * 1000

        ranking = [
            str(result["chunk_id"])
            for result in results
        ]

        scores = evaluate_ranking(
            ranking,
            example["relevance"],
            k=K
        )

        records.append({
            "question_id": example["id"],
            "ranking": ranking,
            "latency_ms": latency,
            **scores
        })

    if not records:
        raise ValueError("No answerable evaluation cases")

    metric_names = [
        "precision", "recall", "f1",
        "rr", "ndcg", "hit_rate"
    ]

    summary = {
        metric: mean(
            record[metric]
            for record in records
        )
        for metric in metric_names
    }

    summary["median_latency_ms"] = median(
        record["latency_ms"]
        for record in records
    )

    return {
        "strategy": name,
        "k": K,
        "summary": summary,
        "records": records
    }


report = []

for name, search in strategies.items():

    result = evaluate_strategy(name, search)

    report.append(result)

    print(f"\n{name.upper()}")

    for metric, value in result["summary"].items():
        print(f"{metric}: {value:.4f}")


output = Path("evaluation/results")
output.mkdir(parents=True, exist_ok=True)

(output / "benchmark.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)
