"""Repeatable local dense embedding benchmark; run with `uv run python docs/benchmark_embeddings.py`."""
import argparse
import json
import os
import statistics
import time
import tracemalloc

import document_index as di

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--sizes", default="1,2,4,8,16")
    args = parser.parse_args()
    texts = [f"benchmark passage {i}: retrieval quality remains unchanged" for i in range(args.count)]
    results = []
    for size in map(int, args.sizes.split(",")):
        if size not in {1, 2, 4, 8, 16}:
            raise SystemExit(f"unsupported batch size: {size}")
        os.environ["EMBEDDING_BATCH_SIZE"] = str(size)
        times, peak = [], 0
        for _ in range(args.runs):
            tracemalloc.start()
            start = time.perf_counter()
            vectors = di.embed_passages(texts)
            times.append(time.perf_counter() - start)
            _, measured_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak = max(peak, measured_peak)
            if len(vectors) != len(texts):
                raise RuntimeError("provider returned an unexpected vector count")
        results.append({"batch_size": size, "runs": args.runs, "count": len(texts),
                        "seconds": times, "median_seconds": statistics.median(times),
                        "texts_per_second": len(texts)/statistics.median(times),
                        "python_peak_bytes": peak, "provider": di.EMBEDDING_PROVIDER})
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
