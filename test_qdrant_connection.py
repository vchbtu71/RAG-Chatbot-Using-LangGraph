"""Check the configured Qdrant endpoint without changing any collections."""
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient


def main():
    load_dotenv()
    url = os.getenv("QDRANT_URL")
    if not url:
        print("No QDRANT_URL configured. The app uses embedded Qdrant.")
        return 0
    try:
        with_client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=15)
        try:
            collection = os.getenv("CONTEXTIQ_COLLECTION", "contextiq_bge_v1")
            exists = with_client.collection_exists(collection)
        finally:
            with_client.close()
    except Exception as exc:
        print(f"Qdrant connection failed ({type(exc).__name__}).")
        return 1
    print(f"Qdrant connected. {collection} " + ("exists." if exists else "will be created on first upload."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
