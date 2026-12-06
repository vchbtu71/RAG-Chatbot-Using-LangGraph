
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

url = os.getenv("QDRANT_URL")
api_key = os.getenv("QDRANT_API_KEY")

if not url or not api_key:
    print("Missing QDRANT_URL or QDRANT_API_KEY in .env")
    raise SystemExit(1)

try:
    print("Connecting to Qdrant Cloud...")

    client = QdrantClient(
        url=url,
        api_key=api_key,
        timeout=15
    )

    collections = client.get_collections()

    print("\nConnection successful!")
    print("Available collections:")

    for collection in collections.collections:
        print("-", collection.name)

    name = "rag-chatbot-documents"

    if any(c.name == name for c in collections.collections):
        info = client.get_collection(name)

        print("\nTarget collection found!")
        print("Vector configuration:")
        print(info.config.params.vectors)
    else:
        print("\nTarget collection not found!")

except Exception as e:
    print("\nConnection failed!")
    print(type(e).__name__, str(e))
