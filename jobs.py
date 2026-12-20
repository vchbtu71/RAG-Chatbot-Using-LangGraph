import os

from celery import Celery
from dotenv import load_dotenv

load_dotenv()
from document_index import index_document

worker = Celery("contextiq", broker=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
worker.conf.update(
    task_serializer="json", accept_content=["json"], worker_prefetch_multiplier=1,
    task_acks_late=True, task_reject_on_worker_lost=True, task_track_started=True,
    broker_connection_retry_on_startup=True, broker_connection_max_retries=5,
)
run_index = worker.task(name="contextiq.index")(index_document)
