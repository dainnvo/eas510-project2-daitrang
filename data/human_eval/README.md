# Completed blind ratings

`scores_full.csv` is a completed copy of
[results/full/human_eval/rating_sheet.csv](../../results/full/human_eval/rating_sheet.csv), filled in blind
with the rubric in [docs/human_evaluation.md](../../docs/human_evaluation.md) and committed before the
analysis was run.

**These ratings are from an AI judge, not a human** (see [rater.json](rater.json)). The planned human rating was
not completed. `python main.py --full` validates the file against the regenerated sheet, unblinds it and writes
`results/full/human_eval/analysis.json` and `unblinded_scores.csv`.
