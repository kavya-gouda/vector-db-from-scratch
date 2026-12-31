import time
from pathlib import Path

import numpy as np

from corpus import DOCS, META
from vector_db import VectorDB

WIDTH = 64


def header(title):
    print(f"\n{title}\n{'─' * len(title)}")


def show(results):
    if not results:
        print("  (no matches)")
    for hit in results:
        text = hit.text if len(hit.text) <= WIDTH else hit.text[: WIDTH - 1] + "..."
        print(f"  {hit.score:+.3f}  [{hit.meta['topic']:<7}]  {text}")
    print()


# Step 2 ---------------------------------------------------------------------
header("2. Building the index")

t0 = time.perf_counter()
db = VectorDB()
load_seconds = time.perf_counter() - t0

t0 = time.perf_counter()
db.add(DOCS, META)
encode_seconds = time.perf_counter() - t0

print(f"  {db!r}")
print(f"  model load:  {load_seconds:5.2f}s")
print(f"  encoding:    {encode_seconds:5.2f}s   for {len(db)} documents "
      f"({encode_seconds / len(db) * 1000:.0f} ms each)")
print(f"  index size:  {db.vectors.nbytes / 1024:5.1f} KiB  "
      f"{db.vectors.shape} of {db.vectors.dtype}")

# Step 3 ---------------------------------------------------------------------
header("3. A first search")

query = "what keeps a cell supplied with energy?"
print(f'  query: "{query}"\n')
show(db.search(query, k=3))

# Step 4 ---------------------------------------------------------------------
header("4. Searching without sharing a single word")

for query in ("why does my loaf taste sour", "superheroes"):
    print(f'  query: "{query}"\n')
    show(db.search(query, k=3))

# Step 5 ---------------------------------------------------------------------
header("5. Reading the scores")

query = "the best way to change a tyre"
print(f'  query: "{query}"\n')
show(db.search(query, k=3))

# Step 6 ---------------------------------------------------------------------
header("6. Narrowing results with metadata")

query = "what keeps a cell supplied with energy?"
print(f'  query: "{query}"  (no filter)\n')
show(db.search(query, k=4))

print(f'  query: "{query}"  where={{"topic": "bio"}}\n')
show(db.search(query, k=4, where={"topic": "bio"}))

# Step 7 ---------------------------------------------------------------------
header("7. A filter narrower than k")

print('  query: "bread"  where={"topic": "music"}, k=5\n')
results = db.search("bread", k=5, where={"topic": "music"})
show(results)
print(f"  asked for 5, got {len(results)}\n")

print('  query: "bread"  where={"topic": "astrology"}\n')
show(db.search("bread", k=5, where={"topic": "astrology"}))

# Step 8 ---------------------------------------------------------------------
header("8. Guard rails")

for label, texts, metadata in [
    ("a single string instead of a list", "one document", None),
    ("metadata that does not line up", ["a", "b", "c"], [{"topic": "x"}]),
]:
    try:
        db.add(texts, metadata)
    except (TypeError, ValueError) as err:
        print(f"  {label}:\n    {type(err).__name__}: {err}\n")

# Step 9 ---------------------------------------------------------------------
header("9. Saving and loading")

db.save("index")
for path in sorted(Path("index").iterdir()):
    print(f"  {path}  {path.stat().st_size / 1024:6.1f} KiB")

reopened = VectorDB()
reopened.load("index")
print(f"\n  reopened: {reopened!r}")
print(f"  vectors identical:  {np.array_equal(db.vectors, reopened.vectors)}")
print(f"  same top hit:       {reopened.search('superheroes', k=1)[0].text[:44]}...")

# Step 10 --------------------------------------------------------------------
header("10. How this scales")

runs = 50
t0 = time.perf_counter()
for _ in range(runs):
    db.search("memory safety without a garbage collector", k=5)
print(f"  {(time.perf_counter() - t0) / runs * 1000:.1f} ms per query "
      f"over {len(db)} documents\n")

rng = np.random.default_rng(0)
big = rng.random((100_000, db.dim), dtype=np.float32)
big /= np.linalg.norm(big, axis=1, keepdims=True)
query_vector = big[0]


def milliseconds(work, repeats=20):
    work()  # warm-up: the first NumPy matmul spins up its thread pool
    t0 = time.perf_counter()
    for _ in range(repeats):
        work()
    return (time.perf_counter() - t0) / repeats * 1000


print(f"  {'documents':>12}  {'memory':>9}  {'scan':>9}  {'rank':>9}")
for n in (1_000, 10_000, 100_000):
    rows = big[:n]
    scores = rows @ query_vector
    scan_ms = milliseconds(lambda: rows @ query_vector)
    rank_ms = milliseconds(lambda: np.argsort(scores)[::-1][:5])
    print(f"  {n:>12,}  {rows.nbytes / 1024**2:>7.1f} MB  "
          f"{scan_ms:>6.2f} ms  {rank_ms:>6.2f} ms")
