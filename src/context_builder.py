import json
import tiktoken

class ContextBuilder:

    def __init__(self):

        self.encoder = tiktoken.get_encoding(
            "cl100k_base"
        )

    def count_tokens(self, text):

        return len(self.encoder.encode(text))

    def build(self, results, max_tokens = 2500):

        evidence = []
        sources = {}
        seen = set()

        for result in results:

            payload = result["payload"]
            chunk_id = result["chunk_id"]

            if chunk_id in seen:
                continue

            source_id = f"S{len(sources) + 1}"

            entry = {
                "id": source_id,
                "source": payload["source"],
                "page": payload["page"],
                "text": payload["text"]
            }

            proposed = json.dumps(
                evidence + [entry],
                ensure_ascii=False
            )

            if self.count_tokens(proposed) > max_tokens:
                continue

            evidence.append(entry)
            seen.add(chunk_id)

            sources[source_id] = {
                "chunk_id": chunk_id,
                "source": payload["source"],
                "page": payload["page"],
                "text": payload["text"]
            }

        context = json.dumps(
            evidence, 
            ensure_ascii=False
        )

        return {
            "context": context,
            "sources": sources,
            "estimated_tokens": self.count_tokens(context)
        }
