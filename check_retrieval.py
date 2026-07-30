"""Query-side check: embed a question, search Qdrant, print what comes back.

Run this whenever an answer in n8n looks wrong. It isolates retrieval from
the agent — if titles and dates print here, the vectors and payload shape are
fine and the problem is in n8n (credentials, payload keys, prompt).

    python check_retrieval.py "n8n webhook setup"
"""

import sys

from qdrant_client import QdrantClient

from ingest import COLLECTION, QDRANT_URL, embed

DEFAULT_QUERIES = [
    "n8n webhook setup",
    # No answer exists for this one. It still returns five hits — that is the
    # point. Similarity search always returns its closest matches, so a low
    # score is the only signal of "nothing relevant", and the agent's system
    # prompt has to do the judging.
    "underwater basket weaving competitions",
]


def main():
    queries = sys.argv[1:] or DEFAULT_QUERIES
    client = QdrantClient(url=QDRANT_URL)

    for query in queries:
        hits = client.query_points(
            collection_name=COLLECTION, query=embed(query), limit=5, with_payload=True
        ).points
        assert hits, f"no hits at all for {query!r} — is the collection populated?"

        print(f"\n=== {query!r}")
        for hit in hits:
            metadata = hit.payload.get("metadata", {})
            # The n8n Qdrant node reads citations from metadata.title/.date.
            # If these are missing, every answer will be uncitable.
            assert "title" in metadata, f"no metadata.title on point {hit.id}"
            assert "date" in metadata, f"no metadata.date on point {hit.id}"
            assert hit.payload.get("text"), f"empty text payload on point {hit.id}"
            print(f"  {hit.score:.3f}  [{metadata['title'][:60]} - {metadata['date'][:10]}]")


if __name__ == "__main__":
    main()
