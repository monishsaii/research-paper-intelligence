
from src.rag import RAGPipeline

pipeline = RAGPipeline()

while True:

    question = input("\nQuestion: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    result = pipeline.ask(question)

    print(f"\nStatus: {result['status']}")

    if result["insufficient_evidence"]:
        print("(Model reports insufficient evidence)")

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")

    for source_id, source in result["sources"].items():

        print(
            f"[{source_id}] "
            f"{source['source']} | "
            f"Page {source['page']}"
        )

    print("\nMetrics:")

    for key, value in result.get("metrics", {}).items():

        print(f"{key}: {value:.2f}")
