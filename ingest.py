"""
Phase 1 ingest: parse Claude conversation exports, chunk by Q&A exchange,
embed with nomic-embed-text via Ollama, upsert into Qdrant.
"""

import glob
import json
import os
import uuid
from itertools import groupby

import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm

load_dotenv()

OLLAMA_URL = os.environ["OLLAMA_URL"]
QDRANT_URL = os.environ["QDRANT_URL"]
EMBED_MODEL = os.environ["EMBED_MODEL"]
COLLECTION = os.environ["QDRANT_COLLECTION"]
EMBED_DIM = int(os.environ["EMBED_DIM"])
EXPORT_GLOB = os.environ["EXPORT_GLOB"]

# Fixed namespace so the same conversation+chunk always produces the same
# point ID. Re-running ingest overwrites existing points instead of
# duplicating them.
POINT_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def extract_text(message: dict) -> str:
    """Join only the text-type content blocks.

    The top-level `text` field on a message is polluted with
    "This block is not supported..." placeholders wherever a tool_use,
    tool_result, or artifact sat in the original conversation. Content
    blocks with type == "text" are the only clean source of prose.
    """
    blocks = message.get("content") or []
    parts = [b["text"] for b in blocks if b.get("type") == "text" and b.get("text")]
    return " ".join(parts).strip()


def build_chunks(conversations: list, source_file: str) -> list:
    """Turn a list of conversation objects into Q&A chunks.

    Messages don't strictly alternate human/assistant (retries and edits
    produce consecutive same-sender messages), so consecutive messages
    from the same sender are grouped into a "run" first. Adjacent runs
    always differ in sender by construction. A human run followed by an
    assistant run becomes one chunk; any run that doesn't fit that
    pattern (e.g. a conversation ending on an unanswered question) is
    skipped rather than guessed at.
    """
    chunks = []
    for convo in conversations:
        title = convo.get("name") or "(untitled)"
        account_uuid = convo.get("account", {}).get("uuid", "")

        messages = []
        for m in convo.get("chat_messages", []):
            text = extract_text(m)
            if text:
                messages.append((m["sender"], m["created_at"], text))

        runs = [(sender, list(group)) for sender, group in groupby(messages, key=lambda x: x[0])]

        i = 0
        chunk_index = 0
        while i < len(runs):
            sender, group = runs[i]
            if sender == "human" and i + 1 < len(runs) and runs[i + 1][0] == "assistant":
                question = " ".join(t for _, _, t in group)
                question_date = group[0][1]
                _, answer_group = runs[i + 1]
                answer = " ".join(t for _, _, t in answer_group)

                chunks.append({
                    "id": str(uuid.uuid5(POINT_NAMESPACE, f"{convo['uuid']}:{chunk_index}")),
                    "text": f"Q: {question}\nA: {answer}",
                    "title": title,
                    "date": question_date,
                    "conversation_uuid": convo["uuid"],
                    "account_uuid": account_uuid,
                    "source_file": source_file,
                })
                chunk_index += 1
                i += 2
            else:
                i += 1
    return chunks


def embed(text: str) -> list:
    """Embed text, shrinking it on context-length errors.

    `ollama show nomic-embed-text` reports num_ctx=8192 but the model's
    real architecture limit is 2048 tokens, and chars-per-token varies by
    language (French/accented text is denser than English). Rather than
    guess a safe character budget, retry with progressively shorter text
    until Ollama accepts it.
    """
    attempt_text = text
    for _ in range(10):
        resp = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": attempt_text},
            timeout=60,
        )
        if resp.status_code == 200:
            return resp.json()["embedding"]
        if "context length" not in resp.text.lower():
            resp.raise_for_status()
        attempt_text = attempt_text[: int(len(attempt_text) * 0.8)]
    raise RuntimeError(f"embed: could not fit text into context window (original length {len(text)})")


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        print(f"Created collection '{COLLECTION}' ({EMBED_DIM}-dim, cosine)")
    else:
        print(f"Collection '{COLLECTION}' already exists — upserting into it")


def main():
    files = sorted(glob.glob(EXPORT_GLOB))
    if not files:
        raise SystemExit(f"No export files matched {EXPORT_GLOB!r} — check data/raw/")

    print(f"Found {len(files)} export file(s): {[os.path.basename(f) for f in files]}")

    all_chunks = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            conversations = json.load(f)
        chunks = build_chunks(conversations, os.path.basename(path))
        print(f"  {os.path.basename(path)}: {len(conversations)} conversations -> {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"Total chunks to embed: {len(all_chunks)}")

    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client)

    batch_size = 50
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="Embedding + upserting"):
        batch = all_chunks[i:i + batch_size]
        points = [
            PointStruct(
                id=chunk["id"],
                vector=embed(chunk["text"]),
                # n8n's Qdrant node reads the document body from one flat key
                # (contentPayloadKey -> "text") but expects everything else
                # under a single nested key (metadataPayloadKey -> "metadata").
                # Flat title/date would simply never reach the agent, so the
                # citation fields have to live inside "metadata".
                payload={
                    "text": chunk["text"],
                    "metadata": {
                        "title": chunk["title"],
                        "date": chunk["date"],
                        "conversation_uuid": chunk["conversation_uuid"],
                        "account_uuid": chunk["account_uuid"],
                        "source_file": chunk["source_file"],
                    },
                },
            )
            for chunk in batch
        ]
        client.upsert(collection_name=COLLECTION, points=points)

    count = client.count(collection_name=COLLECTION).count
    print(f"Done. Collection '{COLLECTION}' now has {count} points.")


if __name__ == "__main__":
    main()
