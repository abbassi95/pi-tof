# Phase 9: report layer

OGW 1, 40 kHz, 28 damage positions. Run with

```powershell
$env:RAPIDW_DATA_DIR = "D:\path\to\arrays"
python experiments/phase9/facts.py
python experiments/phase9/report.py --backend both
python experiments/phase9/plot_phase9.py
```

`report.py` needs a local Ollama server with the model `qwen2.5:14b` (`ollama pull qwen2.5:14b`);
`--backend template` runs without it. It needs the results of Phases 5 to 8. The reports are in
`results/reports/<backend>/`, the checks in `results/report_eval.json`.

## Method

For every damage, a short inspection report with four sections (Location, Confidence, Evidence, Caveats)
is written from three parts.

Facts (`facts.py`). All numbers a report may state are computed first, without the damage labels:
the held-out estimate of the fused particle filter (Phase 8), the 50 % and 90 % regions of the Phase 7
posterior (area, number of separate parts, length, width and angle of the largest part), whether the 90 %
region reaches the plate edge, the distances to the nearest edge and transducer, the maxima of the TOF
and RAPID-W maps and their distance, the three paths with the strongest echo score at the estimate and the
three with the largest RAPID-W signal difference coefficient, and the validation summary (mean error
3.7 cm, 24 of 28 damages inside the 90 % region). Warnings follow fixed rules: estimate within 8 cm of an
edge, 90 % region reaching the edge, region in several parts, TOF and RAPID-W maxima more than 10 cm
apart. The posterior temperature of a damage is fitted on the other 27 damages, as in Phase 7.

Retrieval (`knowledge.py`). The README and the reports PHASE0 to PHASE8 are split at their headings into
passages of at most about 150 words; sections such as Files or License are left out (108
passages in the run below). The documentation is read when the reports are written, so a later run
sees later versions of it. For each damage a fixed set of queries, extended by
its warnings, retrieves up to 6 passages with BM25.

Writing (`report.py`). Two writers get the same facts and passages:

- template: fixed sentences filled with the facts, no language model;
- qwen: the local model qwen2.5:14b through Ollama, temperature 0, fixed seed. It is told to use only
  numbers from the facts, to cite the passages as [S1] to [S6], and to mention every warning.

Checks. Every number in a report must appear in the facts or in a passage cited in the same sentence
(identifiers such as T4, D10 or M0 are ignored, numbers match within 0.05). Every citation must refer to a
given passage, every warning must be mentioned in the Caveats section, and all four sections must be
present. When a Qwen report fails, the list of problems is sent back and the model rewrites the report,
at most twice.

## Results

| | Template | Qwen, first draft | Qwen, after repair |
|---|---|---|---|
| Reports in which every number is grounded | 28 of 28 | 19 of 28 | 24 of 28 |
| Ungrounded numbers (of about 670) | 0 | 13 | 4 |
| Warnings missed (of 31) | 0 | 1 | 0 |
| Invalid citations | 0 | 0 | 0 |
| Citations | 46 | | 104 |
| Mean length | 135 words | | 184 words |

Qwen needs 1.6 drafts per report on average (28 s per report on the test machine). The template report is
correct by construction; the Qwen reports are longer and explain where the numbers come from, with about
four citations each. The errors of the first drafts are numbers the model derived itself: the fusion share
0.2 written as "80 % and 20 %", and 24 of 28 written as "86 %", correct but not taken from the facts.
After the repair step, three reports still end with a line giving their own word count, and one still gives
the fusion share as a percentage.

![Phase 9 reports](results/phase9_reports.png)

Limits of the checks:

- They test numbers, not what is said about them. In one report "17 damages within 3 cm of the
  estimate" has the right numbers but should say "of the true position".
- A number made up by the model passes if it equals some other fact by chance.
- The warnings are matched by keywords.
- Style rules are not checked. Three reports call the method "robust", against the instruction
  to avoid such words.

## Consequences

1. The report layer is usable as a description of a result, with its sources, but its text is not
   guaranteed to be correct. The checker finds most errors and the repair step removes most of them.
2. The template report is the safe choice when correctness matters more than explanation.

## Files

- `facts.py`: the facts of every damage (`results/facts.json`).
- `knowledge.py`: passages and BM25 search.
- `report.py`: the two writers, the checks and the repair step.
- `plot_phase9.py`: `results/phase9_reports.png`.
