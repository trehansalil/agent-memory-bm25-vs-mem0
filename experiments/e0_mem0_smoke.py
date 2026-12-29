"""E0: can Mem0 OSS add(infer=False) and search() run with no LLM key, on CPU? Does the entity store fill?"""
import os
import shutil
import tempfile
import time

os.environ.setdefault("OPENAI_API_KEY", "unused-no-call-is-made")  # constructor may demand one; infer=False never calls it
from mem0 import Memory

EMB = "BAAI/bge-small-en-v1.5"


def make_memory(tmp: str, collection: str = "m") -> Memory:
    cfg = {
        "embedder": {"provider": "fastembed", "config": {"model": EMB}},
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": os.path.join(tmp, "qdrant"), "collection_name": collection, "embedding_model_dims": 384},
        },
        "history_db_path": os.path.join(tmp, "history.db"),
    }
    return Memory.from_config(cfg)


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    try:
        m = make_memory(tmp)
        msgs = [
            {"role": "user", "content": "My dog is called Biscuit and she is a beagle."},
            {"role": "assistant", "content": "Nice! Beagles need a lot of walking."},
            {"role": "user", "content": "I moved to Lisbon in March 2024."},
        ]
        t = time.time()
        res = m.add(msgs, user_id="u1", infer=False)
        print("add", time.time() - t, res)
        out = m.search("What is the name of my dog?", filters={"user_id": "u1"}, top_k=3)
        print("search", out)
        try:
            ents = m.entity_store.list(filters={"user_id": "u1"}, top_k=100)
            print("entity store rows:", ents)
        except Exception as e:  # noqa: BLE001
            print("entity store check failed:", repr(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
