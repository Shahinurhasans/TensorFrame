"""
benchmark.py
============
Head-to-head comparison across three systems on a large embedding dataset.

Systems under test
------------------
  System A  —  Trivial Pandas (object dtype)
               The most common approach: store each tensor as a Python
               object inside a pandas Series.  No Arrow, no contiguous
               memory block.

  System B  —  NumPy + manual pandas
               Keep a raw NumPy matrix outside the DataFrame and stitch
               metadata back in manually.  Efficient numerics but no
               DataFrame integration, no Parquet support.

  System C  —  TensorFrame (ours)
               Apache Arrow FixedSizeList backing, .tensor accessor,
               native Parquet, native DataLoader.

Dataset
-------
  100 000 rows × 1 024-D float32 embeddings
  + 4 scalar metadata columns (patient_id, age, bmi, label)
  Raw embedding data: 100 000 × 1 024 × 4 B ≈ 400 MB

Metrics
-------
  • Peak memory allocation (tracemalloc, MB)
  • Column memory footprint (MB)
  • Data creation time (ms)
  • L2 normalisation time (ms)
  • Dot-product + row filter time (ms)
  • Parquet write time (ms)
  • Parquet read time (ms)
  • One full DataLoader epoch time (ms)
  • Lines of code required
"""

# ── CELL 1 ───────────────────────────────────────────────────────────────────
# !pip install tensorframe -q

# ── CELL 2 ───────────────────────────────────────────────────────────────────
import gc
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import tensorframe as tf

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
N          = 100_000        # rows
D          = 1_024          # embedding dimension
BATCH      = 256            # DataLoader batch size
PARQUET_PATH = "/kaggle/working/benchmark.parquet"
SEP        = "─" * 72

np.random.seed(42)
torch.manual_seed(42)

print(SEP)
print("  TensorFrame Benchmark")
print(f"  Dataset : {N:,} rows × {D}-D float32")
print(f"  Raw size: {N * D * 4 / 1024**2:.0f} MB")
print(f"  PyTorch : {torch.__version__}  |  NumPy: {np.__version__}  |  "
      f"pandas: {pd.__version__}")
print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class Timer:
    def __enter__(self):
        self._t = time.perf_counter()
        return self
    def __exit__(self, *_):
        self.ms = (time.perf_counter() - self._t) * 1_000

def peak_mb(fn):
    """Run fn(), return (result, peak_alloc_MB)."""
    gc.collect()
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1024**2

def col_mb_object(series):
    """Approximate memory of a pandas object-dtype tensor column."""
    per_row = sys.getsizeof(np.zeros(D, dtype=np.float32))   # 4112 B typically
    return (per_row * len(series)) / 1024**2

def col_mb_numpy(matrix):
    return matrix.nbytes / 1024**2

def col_mb_tf(arr):
    return tf.tensor_array_nbytes(arr) / 1024**2

# ─────────────────────────────────────────────────────────────────────────────
# Shared ground-truth data  (generated once, reused by all systems)
# ─────────────────────────────────────────────────────────────────────────────
print("\nGenerating ground-truth data …")
_raw    = np.random.randn(N, D).astype(np.float32)
_ages   = np.random.randint(18, 90, N).astype(np.float32)
_bmi    = np.random.uniform(18.0, 40.0, N).astype(np.float32)
_labels = np.random.randint(0, 2, N)
_ids    = np.arange(N)
_query  = np.random.randn(D).astype(np.float32)
_query /= np.linalg.norm(_query)
print("  Done.\n")

# Containers for results
results = {}


# ═════════════════════════════════════════════════════════════════════════════
# SYSTEM A — Trivial Pandas (object dtype)
# ═════════════════════════════════════════════════════════════════════════════
print("▶  System A — Trivial Pandas (object dtype)")

# ── A1: Creation ──────────────────────────────────────────────────────────
def sysA_create():
    rows = [_raw[i] for i in range(N)]          # list of numpy arrays
    return pd.DataFrame({
        "id"    : _ids,
        "age"   : _ages,
        "bmi"   : _bmi,
        "label" : _labels,
        "embed" : rows,                          # object column
    })

with Timer() as t:
    dfA, peak_create_A = peak_mb(sysA_create)
creation_ms_A = t.ms
mem_col_A     = col_mb_object(dfA["embed"])
print(f"   creation      : {creation_ms_A:>8.1f} ms   peak alloc: {peak_create_A:>6.1f} MB")

# ── A2: L2 normalisation ──────────────────────────────────────────────────
def sysA_normalise():
    return dfA["embed"].apply(lambda x: x / (np.linalg.norm(x) + 1e-12))

with Timer() as t:
    normed_A, peak_norm_A = peak_mb(sysA_normalise)
norm_ms_A = t.ms
print(f"   l2_normalise  : {norm_ms_A:>8.1f} ms   peak alloc: {peak_norm_A:>6.1f} MB")

# ── A3: Dot product + filter ──────────────────────────────────────────────
def sysA_dotfilter():
    scores = normed_A.apply(lambda x: float(np.dot(x, _query)))
    return dfA[scores > 0.0]

with Timer() as t:
    filtA, peak_dot_A = peak_mb(sysA_dotfilter)
dot_ms_A = t.ms
print(f"   dot + filter  : {dot_ms_A:>8.1f} ms   peak alloc: {peak_dot_A:>6.1f} MB  "
      f"rows kept: {len(filtA):,}")

# ── A4: Parquet write ─────────────────────────────────────────────────────
# Standard pandas cannot serialise object-dtype numpy arrays to Parquet.
# This is a known hard limitation — we log it as N/A.
parquet_write_ms_A = float("nan")
parquet_read_ms_A  = float("nan")
print(f"   parquet write : {'N/A (object dtype unsupported)':>40s}")

# ── A5: DataLoader ────────────────────────────────────────────────────────
def sysA_dataloader():
    emb_t = torch.from_numpy(np.stack(dfA["embed"].values))
    lbl_t = torch.tensor(_labels, dtype=torch.long)
    ds    = TensorDataset(emb_t, lbl_t)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False)
    total  = 0
    for xb, yb in loader:
        total += xb.shape[0]
    return total

with Timer() as t:
    rows_A, peak_dl_A = peak_mb(sysA_dataloader)
dl_ms_A = t.ms
print(f"   dataloader ep : {dl_ms_A:>8.1f} ms   peak alloc: {peak_dl_A:>6.1f} MB")

results["A"] = dict(
    creation=creation_ms_A, peak_create=peak_create_A,
    col_mb=mem_col_A,
    norm=norm_ms_A,         peak_norm=peak_norm_A,
    dot=dot_ms_A,           peak_dot=peak_dot_A,
    pq_write=parquet_write_ms_A,
    pq_read=parquet_read_ms_A,
    dataloader=dl_ms_A,     peak_dl=peak_dl_A,
)
del dfA, normed_A, filtA
gc.collect()


# ═════════════════════════════════════════════════════════════════════════════
# SYSTEM B — NumPy matrix + manual pandas
# ═════════════════════════════════════════════════════════════════════════════
print("\n▶  System B — NumPy matrix + manual pandas")

# ── B1: Creation ──────────────────────────────────────────────────────────
def sysB_create():
    meta = pd.DataFrame({"id": _ids, "age": _ages, "bmi": _bmi, "label": _labels})
    emb  = _raw.copy()             # separate numpy matrix — not in DataFrame
    return meta, emb

with Timer() as t:
    (metaB, embB), peak_create_B = peak_mb(sysB_create)
creation_ms_B = t.ms
mem_col_B     = col_mb_numpy(embB)
print(f"   creation      : {creation_ms_B:>8.1f} ms   peak alloc: {peak_create_B:>6.1f} MB")

# ── B2: L2 normalisation ──────────────────────────────────────────────────
def sysB_normalise():
    norms = np.linalg.norm(embB, axis=1, keepdims=True)
    return embB / np.maximum(norms, 1e-12)

with Timer() as t:
    normedB, peak_norm_B = peak_mb(sysB_normalise)
norm_ms_B = t.ms
print(f"   l2_normalise  : {norm_ms_B:>8.1f} ms   peak alloc: {peak_norm_B:>6.1f} MB")

# ── B3: Dot product + filter ──────────────────────────────────────────────
def sysB_dotfilter():
    scores = normedB @ _query          # BLAS matmul
    mask   = scores > 0.0
    return metaB[mask], normedB[mask]

with Timer() as t:
    (filtB_meta, filtB_emb), peak_dot_B = peak_mb(sysB_dotfilter)
dot_ms_B = t.ms
print(f"   dot + filter  : {dot_ms_B:>8.1f} ms   peak alloc: {peak_dot_B:>6.1f} MB  "
      f"rows kept: {len(filtB_meta):,}")

# ── B4: Parquet write / read ──────────────────────────────────────────────
# NumPy matrix cannot be written to Parquet alongside metadata without
# either flattening into many columns or using a custom serialiser.
parquet_write_ms_B = float("nan")
parquet_read_ms_B  = float("nan")
print(f"   parquet write : {'N/A (no native numpy→Parquet path)':>40s}")

# ── B5: DataLoader ────────────────────────────────────────────────────────
def sysB_dataloader():
    emb_t = torch.from_numpy(embB)
    lbl_t = torch.tensor(_labels, dtype=torch.long)
    ds    = TensorDataset(emb_t, lbl_t)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False)
    total  = 0
    for xb, yb in loader:
        total += xb.shape[0]
    return total

with Timer() as t:
    rows_B, peak_dl_B = peak_mb(sysB_dataloader)
dl_ms_B = t.ms
print(f"   dataloader ep : {dl_ms_B:>8.1f} ms   peak alloc: {peak_dl_B:>6.1f} MB")

results["B"] = dict(
    creation=creation_ms_B, peak_create=peak_create_B,
    col_mb=mem_col_B,
    norm=norm_ms_B,         peak_norm=peak_norm_B,
    dot=dot_ms_B,           peak_dot=peak_dot_B,
    pq_write=parquet_write_ms_B,
    pq_read=parquet_read_ms_B,
    dataloader=dl_ms_B,     peak_dl=peak_dl_B,
)
del metaB, embB, normedB, filtB_meta, filtB_emb
gc.collect()


# ═════════════════════════════════════════════════════════════════════════════
# SYSTEM C — TensorFrame
# ═════════════════════════════════════════════════════════════════════════════
print("\n▶  System C — TensorFrame (ours)")

# ── C1: Creation ──────────────────────────────────────────────────────────
def sysC_create():
    return pd.DataFrame({
        "id"    : _ids,
        "age"   : _ages,
        "bmi"   : _bmi,
        "label" : _labels,
        "embed" : pd.Series(tf.TensorArray(_raw)),   # Arrow-backed column
    })

with Timer() as t:
    dfC, peak_create_C = peak_mb(sysC_create)
creation_ms_C = t.ms
mem_col_C     = col_mb_tf(dfC["embed"].array)
print(f"   creation      : {creation_ms_C:>8.1f} ms   peak alloc: {peak_create_C:>6.1f} MB")

# ── C2: L2 normalisation ──────────────────────────────────────────────────
def sysC_normalise():
    dfC["norm_emb"] = dfC["embed"].tensor.l2_normalize()
    return dfC["norm_emb"]

with Timer() as t:
    normedC, peak_norm_C = peak_mb(sysC_normalise)
norm_ms_C = t.ms
print(f"   l2_normalise  : {norm_ms_C:>8.1f} ms   peak alloc: {peak_norm_C:>6.1f} MB")

# ── C3: Dot product + filter ──────────────────────────────────────────────
def sysC_dotfilter():
    scores = dfC["norm_emb"].tensor.dot(_query)
    return dfC[scores > 0.0]

with Timer() as t:
    filtC, peak_dot_C = peak_mb(sysC_dotfilter)
dot_ms_C = t.ms
print(f"   dot + filter  : {dot_ms_C:>8.1f} ms   peak alloc: {peak_dot_C:>6.1f} MB  "
      f"rows kept: {len(filtC):,}")

# ── C4: Parquet write ─────────────────────────────────────────────────────
def sysC_pq_write():
    tf.write_parquet(dfC, PARQUET_PATH)

with Timer() as t:
    _, peak_pqw_C = peak_mb(sysC_pq_write)
parquet_write_ms_C = t.ms
print(f"   parquet write : {parquet_write_ms_C:>8.1f} ms   peak alloc: {peak_pqw_C:>6.1f} MB")

# ── C5: Parquet read ──────────────────────────────────────────────────────
def sysC_pq_read():
    return tf.read_parquet(PARQUET_PATH)

with Timer() as t:
    dfC2, peak_pqr_C = peak_mb(sysC_pq_read)
parquet_read_ms_C = t.ms
print(f"   parquet read  : {parquet_read_ms_C:>8.1f} ms   peak alloc: {peak_pqr_C:>6.1f} MB")
assert isinstance(dfC2["embed"].array, tf.TensorArray)
del dfC2

# ── C6: DataLoader ────────────────────────────────────────────────────────
def sysC_dataloader():
    loader = tf.to_pytorch_dataloader(
        dfC, features=["embed"], targets="label",
        batch_size=BATCH, shuffle=False,
    )
    total = 0
    for batch in loader:
        total += batch["embed"].shape[0]
    return total

with Timer() as t:
    rows_C, peak_dl_C = peak_mb(sysC_dataloader)
dl_ms_C = t.ms
print(f"   dataloader ep : {dl_ms_C:>8.1f} ms   peak alloc: {peak_dl_C:>6.1f} MB")

results["C"] = dict(
    creation=creation_ms_C, peak_create=peak_create_C,
    col_mb=mem_col_C,
    norm=norm_ms_C,                 peak_norm=peak_norm_C,
    dot=dot_ms_C,                   peak_dot=peak_dot_C,
    pq_write=parquet_write_ms_C,
    pq_read=parquet_read_ms_C,
    dataloader=dl_ms_C,             peak_dl=peak_dl_C,
)
del dfC, normedC, filtC
gc.collect()


# ═════════════════════════════════════════════════════════════════════════════
# RESULTS TABLE
# ═════════════════════════════════════════════════════════════════════════════

def fmt(v, unit="ms"):
    if v != v:   # NaN
        return "     N/A"
    return f"{v:>8.1f} {unit}"

def speedup(base, ours):
    if base != base or ours != ours or ours == 0:
        return "    N/A"
    return f"  {base/ours:>5.1f}×"

A, B, C = results["A"], results["B"], results["C"]

print(f"\n{SEP}")
print("  BENCHMARK RESULTS — 100 000 rows × 1 024-D float32")
print(SEP)
print(f"  {'Metric':<30} {'Sys A (Pandas obj)':>18} {'Sys B (NumPy)':>18} "
      f"{'Sys C (TensorFrame)':>20} {'A/C speedup':>12} {'B/C speedup':>12}")
print("  " + "─"*110)

rows_table = [
    ("Column memory (MB)",       fmt(A['col_mb'],'MB'),      fmt(B['col_mb'],'MB'),      fmt(C['col_mb'],'MB'),      speedup(A['col_mb'],C['col_mb']),      speedup(B['col_mb'],C['col_mb'])),
    ("Creation time",            fmt(A['creation']),          fmt(B['creation']),          fmt(C['creation']),          speedup(A['creation'],C['creation']),   speedup(B['creation'],C['creation'])),
    ("Peak mem — creation (MB)", fmt(A['peak_create'],'MB'),  fmt(B['peak_create'],'MB'),  fmt(C['peak_create'],'MB'),  "        —",                           "        —"),
    ("L2 normalise",             fmt(A['norm']),               fmt(B['norm']),               fmt(C['norm']),               speedup(A['norm'],C['norm']),           speedup(B['norm'],C['norm'])),
    ("Peak mem — norm (MB)",     fmt(A['peak_norm'],'MB'),    fmt(B['peak_norm'],'MB'),    fmt(C['peak_norm'],'MB'),    "        —",                           "        —"),
    ("Dot product + filter",     fmt(A['dot']),                fmt(B['dot']),                fmt(C['dot']),                speedup(A['dot'],C['dot']),             speedup(B['dot'],C['dot'])),
    ("Peak mem — dot (MB)",      fmt(A['peak_dot'],'MB'),     fmt(B['peak_dot'],'MB'),     fmt(C['peak_dot'],'MB'),     "        —",                           "        —"),
    ("Parquet write",            fmt(A['pq_write']),           fmt(B['pq_write']),           fmt(C['pq_write']),           "     N/A",                            "     N/A"),
    ("Parquet read",             fmt(A['pq_read']),            fmt(B['pq_read']),            fmt(C['pq_read']),            "     N/A",                            "     N/A"),
    ("DataLoader 1 epoch",       fmt(A['dataloader']),         fmt(B['dataloader']),         fmt(C['dataloader']),         speedup(A['dataloader'],C['dataloader']),speedup(B['dataloader'],C['dataloader'])),
    ("Peak mem — DL (MB)",       fmt(A['peak_dl'],'MB'),      fmt(B['peak_dl'],'MB'),      fmt(C['peak_dl'],'MB'),      "        —",                           "        —"),
]

for label, a, b, c, su_ac, su_bc in rows_table:
    print(f"  {label:<30} {a:>18} {b:>18} {c:>20} {su_ac:>12} {su_bc:>12}")

print("  " + "─"*110)
print(f"\n  Notes:")
print(f"  • Sys A Parquet: pandas cannot serialise object-dtype numpy arrays to Parquet.")
print(f"  • Sys B Parquet: no native NumPy→Parquet path without manual column explosion.")
print(f"  • Speedup > 1× means TensorFrame is faster; N/A means baseline cannot do it.")
print(f"  • Column memory for Sys A includes Python object overhead per row (~4.0 KB/row).")
print(SEP)


# ═════════════════════════════════════════════════════════════════════════════
# LINES-OF-CODE COMPARISON
# ═════════════════════════════════════════════════════════════════════════════
print("\n  LINES-OF-CODE COMPARISON (task: create → normalise → filter → train)\n")

snippets = {
"System A (Pandas object)": """\
rows    = [embedding_matrix[i] for i in range(N)]       # 1
df      = pd.DataFrame({"embed": rows, ...})             # 2
normed  = df["embed"].apply(                             # 3
              lambda x: x / np.linalg.norm(x))          # 4
scores  = normed.apply(lambda x: np.dot(x, query))      # 5
filtered = df[scores > threshold]                        # 6
# Parquet: not supported for object dtype               # 7
emb_t   = torch.from_numpy(np.stack(df["embed"]))       # 8
ds      = TensorDataset(emb_t, labels_t)                 # 9
loader  = DataLoader(ds, batch_size=256)                 # 10
""",

"System B (NumPy + manual)": """\
emb     = embedding_matrix.copy()                        # 1
df      = pd.DataFrame({"age": ages, ...})               # 2  (no embed col)
norms   = np.linalg.norm(emb, axis=1, keepdims=True)    # 3
normed  = emb / np.maximum(norms, 1e-12)                 # 4
scores  = normed @ query                                 # 5
mask    = scores > threshold                             # 6
filtered_df, filtered_emb = df[mask], normed[mask]      # 7  (two objects)
# Parquet: would need to flatten emb into N cols or pickle
emb_t   = torch.from_numpy(emb)                         # 8
ds      = TensorDataset(emb_t, labels_t)                 # 9
loader  = DataLoader(ds, batch_size=256)                 # 10
""",

"System C (TensorFrame)": """\
df      = pd.DataFrame({                                 # 1
    "embed": pd.Series(tf.TensorArray(emb)), ...})       # 2
df["norm"] = df["embed"].tensor.l2_normalize()           # 3
scores  = df["norm"].tensor.dot(query)                   # 4
filtered = df[scores > threshold]                        # 5
tf.write_parquet(df, "data.parquet")                     # 6  (Sys A/B: N/A)
df2     = tf.read_parquet("data.parquet")                # 7  (Sys A/B: N/A)
loader  = tf.to_pytorch_dataloader(                      # 8
    df, features=["norm"], targets="label",              # 9
    batch_size=256)                                      # 10
""",
}

for name, code in snippets.items():
    loc = len([l for l in code.strip().splitlines() if l.strip()])
    print(f"  ── {name} ({loc} lines) ──")
    for line in code.strip().splitlines():
        print(f"    {line}")
    print()

print(SEP)
print("  Benchmark complete.")
print(SEP)
