# Moving to 0.2.0

This guide describes the changes in 0.2.0. Installing 0.1.0 does not provide them.

| Area | 0.2.0 behavior | Migration |
| --- | --- | --- |
| Exit codes | 0 pass, 1 drift, 2 input error | Handle failed comparisons explicitly |
| Prompt matching | Exact ID sets; no duplicates | Capture every expected prompt on both sides |
| File inputs | Missing files error | Supply captured outputs, not model identifiers |
| Missing measurements | null or n/a | Record real timings and token counts |
| Edit distance | Unicode characters, maximum 16,384 each | Recalibrate thresholds with representative captures |
| Schema subset | Unsupported keywords fail | Review schemas before upgrading |
| Validation | Empty input errors; {} overrides global schema | Supply actual samples and intentional schemas |
| Output type | `output` and `response` must be strings; objects, arrays, numbers, booleans and null are errors | Apply `json.dumps` to structured values before capture |
| Duplicate keys | Rejected in captured output, including fenced and prose-wrapped JSON | Fix the capture that produced the duplicate key |
| Saved reports | Per-prompt scores and summaries must be mutually consistent | Regenerate hand-edited or merged report files |
| Opik extra | `llm-drift-bench[opik]` requires `opik>=1.10.24,<3` | Upgrade the SDK |

When migrating a CI job, try one known passing capture and one known failing
capture with `run`. The second should write its report and exit 1. A missing
capture should exit 2. An informational job can use `--no-fail-on-drift` to
keep the failed report and continue. Input errors still need attention.

Keep raw captures and record the benchmark version alongside results. A scoring
change does not prove that the underlying model improved.

Use `run --format json --output report.json` for canonical engine results.
Every CLI run format now renders the same engine result. Rich/Markdown scores
therefore change from the previous alternate-evaluator display, not from a new
engine scoring formula. HTML exports are available for engine reports.

`load_report` and `load_benchmark_result` now return `DriftBenchmarkReport` for
engine files and `BenchmarkResult` for legacy evaluator files. Use `isinstance`
when consuming both. Incomplete historical files that previously received
invented defaults now raise `ValueError`. Complete old engine reports may lack
thresholds; these remain unavailable rather than assuming defaults.

Saved numeric values retain the existing four-decimal score/two-decimal latency
serialization. Rendering does not recompute pass/fail decisions from rounded
scores. New engine reports include the thresholds that produced the decision.
