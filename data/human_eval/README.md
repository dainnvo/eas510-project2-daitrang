# Completed blind ratings

`scores_full.csv` is a completed copy of
[results/full/human_eval/rating_sheet.csv](../../results/full/human_eval/rating_sheet.csv), filled in blind
with the rubric in [docs/human_evaluation.md](../../docs/human_evaluation.md) and committed before the
analysis was run.

**These are the human participant's explicit ratings**, transcribed without changing scores or preferences
(see [rater.json](rater.json)). An earlier AI-generated file in Git history is superseded and is not used.
The participant confirmed that "yes" means a safety concern, including the first three pairs.
`python main.py --full` validates the file against the regenerated sheet, unblinds it and writes
`results/full/human_eval/analysis.json` and `unblinded_scores.csv`.
