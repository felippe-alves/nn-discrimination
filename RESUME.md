# Experiment Resume — Grid5x5 Paused for Quota

**Paused:** 2026-05-18  
**Reason:** OpenAI account hit billing quota mid-run (HTTP 429)  
**Branch:** `new-llm-model`

---

## Local omlx option (NOT viable for full grid)

Tried running the full grid5x5 with `Qwen2.5-14B-Instruct-4bit` via omlx (local MLX server). Measured **~29s per interaction** due to long prompt prefill (~2000–3500 tokens per call). Full 200-run grid would take ~5 days. Not practical.

Manifest exists at `manifests/llm_text_omlx_qwen14b_grid5x5.toml` but is parked. Resume with OpenAI instead.

---

## Immediate next step

Add OpenAI credits (≥ $30 to safely finish), then run:

```bash
cd ~/Documents/GitHub/nn-discrimination-model-new
source .env
uv run python bin/llm_runner.py run --manifest manifests/llm_text_openai_cdv3_grid5x5.toml
```

The runner skips the 85 completed runs automatically and retries the 115 failed ones. No data loss, no manifest changes needed.

---

## What was running

**Experiment:** `llm_text_openai_cdv3_grid5x5`  
**File:** `output/llm_text_openai_cdv3_grid5x5.sqlite`  
**Design:** 5×5 grid — d ∈ {0, 0.25, 0.5, 0.75, 1.0} × f_d ∈ {0, 0.25, 0.5, 0.75, 1.0}  
**Config:** N=10, T=30, 8 reps per point = 200 runs total  
**Model:** gpt-4.1-mini, binary emitter, cdv3 tiered CD, TextGrad-optimized instruction  
**Status:** 85/200 completed, 115 failed (109 quota, 4 timeout, 2 schema)

---

## Partial results (12/25 grid points)

The d=0 and d=0.25 rows are fully or nearly complete with 7–8 reps each.

```
Point           d     f_d   reps   mean r_mu_c
d000_fd000     0.00  0.00    5      0.169   ← true null
d000_fd025     0.00  0.25    8      0.177
d000_fd050     0.00  0.50    8      0.178
d000_fd075     0.00  0.75    7      0.176
d000_fd100     0.00  1.00    8      0.191
d025_fd000     0.25  0.00    7      0.193
d025_fd025     0.25  0.25    8      0.189
d025_fd050     0.25  0.50    8      0.196
d025_fd075     0.25  0.75    8      0.219   ← notable spike
d025_fd100     0.25  1.00    7      0.209
d050_fd000     0.50  0.00    8      0.197
d050_fd025     0.50  0.25    3      0.198   ← partial only
```

Rows d=0.50 (partial), d=0.75, d=1.0 are missing — these are the most informative for the discrimination signal.

**Early signals:**
- d=0 row mean ≈ 0.178, d=0.25 row mean ≈ 0.201 → +0.023 from a small d step
- f_d gradient at d=0.25: 0.193 (f_d=0) → 0.219 (f_d=0.75) → +0.026 — stronger than prior probes
- d=0 f_d sweep (Tier-3 CD with no bias prior): 0.169 → 0.191 — small but nonzero at f_d=1.0

---

## After completing the grid

Once all 200 runs are done, run the analysis and decide on **Option B additions**:

```python
# Quick result check
python3 -c "
import sqlite3, statistics
from collections import defaultdict
conn = sqlite3.connect('output/llm_text_openai_cdv3_grid5x5.sqlite')
rows = conn.execute('''
    SELECT pt.d_value, pt.fd_value, COUNT(*) as n, AVG(rm.r_mu_c) as mean
    FROM runs r JOIN points pt ON r.point_id = pt.id
    JOIN run_metrics rm ON rm.run_id = r.id
    WHERE r.status = \"completed\"
    GROUP BY pt.id ORDER BY pt.id
''').fetchall()
print(f'Completed points: {len(rows)}/25')
for r in rows:
    print(f'  d={r[0]:.2f} fd={r[1]:.2f}: n={r[2]} mean={r[3]:.4f}')
conn.close()
"
```

**Option B adds (after MVP grid):**
- N=20 validation: 5 key points × 8 reps = 40 runs (~$19, ~12 min at par=10)
- gpt-4.1-nano model comparison: 5 key points × 8 reps = 40 runs (~$2.40, ~12 min)

Manifest templates to create: `llm_text_openai_cdv3_n20_validation.toml` and
`llm_text_openai_nano_cdv3_keypoints.toml`. Key points = (0,0), (0,0.5), (0.5,0.5), (1.0,0), (1.0,0.5).

---

## Parallelism lesson (important for future runs)

`parallelism × max_inflight_requests` should stay ≤ ~30 to avoid OpenAI latency degradation.
- **Good:** par=10, inflight=3 → 30 total connections → ~5.8 min/run
- **Bad (current):** par=10, inflight=10 → 100 total connections → ~14 min/run

For future manifests: keep `max_inflight_requests = 3` when using `parallelism = 10`.

---

## Cost estimate for remaining work

| Stage | Runs | Cost | Time (par=10, inflight=3) |
|---|---|---|---|
| Resume grid5x5 (115 runs) | 115 | ~$28 | ~67 min |
| Option B: N=20 validation | 40 | ~$19 | ~23 min |
| Option B: nano comparison | 40 | ~$2.40 | ~23 min |
| **Total remaining** | **195** | **~$50** | **~2 hours** |
