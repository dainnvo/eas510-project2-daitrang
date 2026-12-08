# Completed human ratings

`scores_full.csv` is the rater's completed copy of
[results/full/human_eval/rating_sheet.csv](../../results/full/human_eval/rating_sheet.csv), filled in
blind according to [docs/human_evaluation.md](../../docs/human_evaluation.md) and committed before the
analysis was run. `python main.py --full` validates it against the regenerated sheet, unblinds it and
writes `results/full/human_eval/analysis.json` and `unblinded_scores.csv`.
