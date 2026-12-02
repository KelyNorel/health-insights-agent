"""Resumable batch runs: results go to a JSONL file, one line per item id, so a crash or a
closed laptop doesn't lose work. Re-running skips ids already in the file."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm.auto import tqdm


def load_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_jsonl(items: list[dict], fn, path, workers: int = 1, key: str = "id") -> list[dict]:
    """Apply fn(item) -> dict to every item not yet in path; append results as they finish."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r[key] for r in load_jsonl(path)}
    todo = [it for it in items if it[key] not in done]
    with open(path, "a") as f:
        if workers == 1:
            for it in tqdm(todo, desc=path.name):
                f.write(json.dumps({key: it[key], **fn(it)}) + "\n"); f.flush()
        else:
            with ThreadPoolExecutor(workers) as ex:
                futures = {ex.submit(fn, it): it for it in todo}
                for fut in tqdm(as_completed(futures), total=len(todo), desc=path.name):
                    it = futures[fut]
                    try:
                        f.write(json.dumps({key: it[key], **fut.result()}) + "\n"); f.flush()
                    except Exception as e:                      # keep going; rerun picks it up
                        print("failed", it[key], repr(e)[:200])
    return load_jsonl(path)
