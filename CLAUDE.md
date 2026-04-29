# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Generate a report against a directory containing `baseline/` and `treatment/` JMH JSON files (and optionally a `details` file):

```bash
python3 generate_report.py <experiment-directory>
```

Output is written to `<experiment-directory>/benchmark_comparison_report.html`.

Sandboxed run on macOS (denies network, restricts writes to TMPDIR + experiment dir):

```bash
./run_sandboxed.sh [-v] <experiment-directory> [extra-write-dir ...]
```

Requires Python 3.6+. **No external dependencies** — pure standard library. Chart.js is loaded by the generated HTML from a CDN at view time, not at generation time.

## Architecture

Single-file generator (`generate_report.py`, ~2450 lines). The pipeline is linear:

1. **Parse** — `parse_jmh_json` reads each `*.json` in `baseline/` and `treatment/` into `BenchmarkResult` dataclasses. `raw_data` preserves per-fork measurement-iteration samples (used for violin plots).
2. **Aggregate** — `create_comparison_data` groups results by the composite key `f"{benchmark}_{mode}_{threads}_{params}"` (params sorted alphabetically, joined with `&`). When the same key appears in multiple JSON files, `aggregate_benchmark_results` pools them: mean of scores, pooled-variance standard error weighted by `measurement_iterations * forks`, summed iteration/fork counts, concatenated `raw_data`. **This is why duplicate runs across files merge transparently** — touching the key format will silently break aggregation.
3. **Compare** — `calculate_performance_comparison` computes improvement % and speedup. Direction depends on mode: only `thrpt` / `Throughput` are higher-is-better; everything else (`avgt`, `sample`, `ss`) is lower-is-better.
4. **Significance** — `calculate_statistical_significance` runs an approximate two-sample t-test using `scoreError` as SE, with df capped at 30 and hardcoded critical values (`t_critical_05=2.042`, `t_critical_01=2.750`). Returns `insufficient_data: True` (rendered as `?`) when either side has ≤1 measurement iteration.
5. **Render** — `generate_html_report` emits a self-contained HTML file by string-concatenating CSS/JS/data into a template. The full comparison dataset is JSON-serialized and embedded inline; client-side JS handles sorting, filtering, CSV export, bar charts, and violin plots.

### Things to know before editing

- `generate_report.py` mixes Python logic with large embedded HTML/CSS/JS strings inside `generate_html_report`. When changing the report UI, you are editing client-side code inside Python triple-quoted strings — watch for `{` / `}` collisions with `.format()` if used, and for accidental f-string interpolation.
- The `details` file format is custom: section headers are lines starting with `-`, with the trailing `:` optional. All following lines (including blank ones) belong to that section until the next `-` line. See `parse_details_file`.
- `.gitignore` excludes `baseline/`, `treatment/`, and the generated HTML — these are user data, not source. Don't commit them.
- `run_sandboxed.sh` rewrites `/tmp/jmh-sandbox.*.sb` on each run and resolves `EXPERIMENT_DIR` / `TMPDIR` through `realpath` because `sandbox-exec` does not follow symlinks.
- NEVER COMMIT CHANGES
