import os

from celery import Celery
from dotenv import load_dotenv

load_dotenv()
from document_index import index_document

worker = Celery("contextiq", broker=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
worker.conf.update(task_serializer="json", accept_content=["json"], worker_prefetch_multiplier=1)
run_index = worker.task(name="contextiq.index")(index_document)
