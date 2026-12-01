import re
from time import perf_counter

from src.retrieval import RetrievalPipeline
from src.context_builder import ContextBuilder
from src.generator import Generator


# Cross-encoder (ms-marco-MiniLM-L6-v2) logit below which a chunk is
# treated as irrelevant. Measured on sample.pdf: chunks that answer
# the question scored -8.5 or higher; the best chunk for off-topic
# questions scored -9.4 or lower. Re-check if the model or corpus changes.
MIN_RERANK_SCORE = -9.0

# Matches citation groups like [S1], [S1, S2] or [S1; S3].
CITATION_GROUP = re.compile(r"\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]")
SOURCE_ID = re.compile(r"S\d+")


def extract_inline_ids(text):
    return {
        source_id
        for group in CITATION_GROUP.findall(text)
        for source_id in SOURCE_ID.findall(group)
    }


def normalize_citation(citation):
    # Accept "S1", "[S1]", " s1 " as the same ID.
    return citation.strip().strip("[]").strip().upper()


class RAGPipeline:

    def __init__(self):

        self.retrieval = RetrievalPipeline()
        self.context_builder = ContextBuilder()
        self.generator = Generator()

    def ask(self, question, source=None):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        start = perf_counter()

        retrieved = self.retrieval.search(
            query=question,
            top_k=5,
            candidate_k=20,
            source=source,
            min_score=MIN_RERANK_SCORE
        )

        context = self.context_builder.build(
            retrieved["results"],
            max_tokens=2500
        )

        sources = context["sources"]

        if not sources:

            return {
                "answer": "No usable evidence was retrieved.",
                "citations":[],
                "insufficient_evidence": True,
                "sources": {},
                "status": "no_evidence"
            }

        generation_start = perf_counter()

        generated = self.generator.generate(
            question=question,
            context=context["context"]
        )

        generation_ms = (
            perf_counter() - generation_start
        ) * 1000

        inline_ids = extract_inline_ids(generated.answer)

        citations = list(dict.fromkeys(
            normalize_citation(c)
            for c in generated.citations
        ))

        declared_ids = set(citations)

        # Any ID that is not one of the provided sources means the
        # model invented a reference: reject the whole answer.
        invalid_ids = (
            inline_ids | declared_ids
        ) - set(sources)

        # Inline markers are the authoritative per-claim citations.
        # Small models often fill the citations list but omit the
        # markers; then accept the (validated) declared list rather
        # than discarding a grounded answer.
        if inline_ids:
            citations = [
                c for c in citations if c in inline_ids
            ] + sorted(inline_ids - declared_ids)

        citation_error = (
            bool(invalid_ids)
            or (
                not generated.insufficient_evidence
                and not citations
            )
        )

        if citation_error:

            return {
                "answer": (
                    "Unable to produce a response "
                    "with valid source references."
                ),
                "citations": [],
                "insufficient_evidence": (
                    generated.insufficient_evidence
                ),
                "sources": {},
                "status": "citation_validation_failed"
            }

        return {
            "answer": generated.answer,
            "citations": citations,
            "insufficient_evidence": (
                generated.insufficient_evidence
            ),
            "sources": {
                key: sources[key]
                for key in citations
            },
            "status": "ok",
            "metrics": {
                "candidate_count": (
                    retrieved["candidate_count"]
                ),
                "retrieval_ms": (
                    retrieved["retrieval_ms"]
                ),
                "rerank_ms": (
                    retrieved["rerank_ms"]
                ),
                "generated_ms": generation_ms,
                "estimated_context_tokens": (
                    context["estimated_tokens"]
                ),
                "total_ms": (
                    perf_counter() - start
                ) * 1000                            
            }
        }
