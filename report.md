# Predicting Support Strategies in Emotional-Support Conversations and Using Them to Choose a Reply

**Dai Trang Vo (`daitrang`) · EAS 510 The Basics of AI, Fall 2026 · Project 2 final report**

Repository: <https://github.com/dainnvo/eas510-project2-daitrang> · How to run: [README.md](README.md)

## Abstract

Emotional-support systems often choose a *support strategy* (asking a question, reflecting a feeling, offering a
suggestion) before writing a reply. I studied whether the strategy of a supporter's next reply in ESConv can be
predicted from earlier messages only, and whether the predicted strategy helps a simple offline responder.
After removing replies with no earlier context, ESConv's 1,300 conversations yield 17,693 supporter replies. I
split them by conversation (70/15/15) and compared three models: a majority baseline, my interim TF-IDF + Logistic
Regression model, and a refinement chosen by pre-registered, conversation-grouped 5-fold cross-validation over
class weighting, model family, regularisation, context length and features. On the held-out test split, the
chosen model (balanced class weights, C = 0.1, four messages of context) reached macro-F1 0.262 (95% CI
0.244–0.277). The baseline reached 0.039 and the interim model 0.195, with similar accuracy (0.290 vs 0.306). Class
weighting produced most of the gain; position features and character n-grams did not help, and the learning
curve was flat. In a retrieval responder that reuses training replies, restricting candidates to the predicted
strategy raised strategy agreement with the real reply from 0.205 to 0.291 but did not change word overlap
(token-F1 0.125 vs 0.126). One human rater preferred each method eight times, with one tie. Strategy prediction is learnable but weak (29% accuracy over
eight labels), and nothing here measures clinical helpfulness.

## 1. Introduction

Hill's helping-skills model (Hill, 2009) describes emotional support as moving through exploration, comforting
and action. ESConv (Liu et al., 2021) put this into a dataset: crowd-workers acting as supporters labelled each
reply with one of eight strategies. Many systems plan a strategy and then generate a reply conditioned on it
(Liu et al., 2021; Tu et al., 2022; Cheng et al., 2022). That design depends on a step rarely examined on its own:
how well can the next strategy be predicted from what has been said so far, and does a predicted strategy help
choose a reply?

My proposal planned a strategy classifier, a language-model generator, a chat interface and a scenario
comparison. I kept the classifier, interface and comparison but replaced the generator with an **offline
retrieval responder** that reuses training-set supporter replies. This keeps the workflow runnable on a CPU with
no downloads, credentials or paid APIs, and it isolates the strategy's effect: guided and generic responders
differ only in whether candidates are filtered by strategy. The planned CBT material was not implemented.

- **RQ1.** Using only messages before the target reply, can a TF-IDF linear classifier predict its ESConv strategy
  better than a majority baseline? Which refinements (class weighting, model family, regularisation, context
  length, features) help, measured by macro-F1 so that every strategy counts?
- **RQ2.** Does restricting a retrieval responder to the predicted strategy give better replies than the same
  responder without it, judged by reference-based metrics on held-out ESConv and by blind human ratings?

## 2. Background and related work

Liu et al. (2021) showed that giving a generator the gold ESConv strategy improves its replies. Gold strategies are
unavailable when a system is actually used, so later systems predict them. MISC mixes strategies using
commonsense knowledge (Tu et al., 2022), and Cheng et al. (2022) plan strategies by looking ahead at the seeker's
state. Both rely on large pretrained encoders and report strategy accuracy only as one part of a larger model. My
contribution is a narrower, fully reproducible study. I build a past-only strategy predictor with grouped
evaluation, report it per strategy with uncertainty, and test its downstream use in one controlled setting.

TF-IDF features with linear classifiers are strong baselines for short text (Joachims, 1998). I compare Logistic
Regression, a linear SVM (Fan et al., 2008) and Complement Naive Bayes, which targets imbalanced classes (Rennie
et al., 2003), all in scikit-learn (Pedregosa et al., 2011). Retrieval-based response selection returns the stored
reply whose context best matches the current one (Ji et al., 2014). Word-overlap metrics such as ROUGE (Lin, 2004)
correlate poorly with human judgements of dialogue (Liu et al., 2016), so I pair them with blind ratings and
distinct-n diversity (Li et al., 2016). Intervals come from a conversation-level cluster bootstrap (Efron &
Tibshirani, 1993; Field & Welsh, 2007). The one-standard-error rule follows Hastie et al. (2009), and the leakage
safeguards follow Kapoor and Narayanan (2023).

## 3. Data

**Source and permissions.** ESConv comes from the official CoAI repository, pinned to commit `f262d06` and
checked by SHA-256 ([acquisition.json](data/source/acquisition.json)). It is licensed CC BY-NC 4.0 and limited to
academic research ([DATA_USAGE.md](DATA_USAGE.md)). It has 1,300 conversations and 38,365 messages (19,989
seeker, 18,376 supporter), with 16–120 messages per conversation (mean 29.5).

**Observation, target and features.** One observation is the moment just before a supporter replies; the target
is that reply's strategy (eight labels). The input is up to *k* earlier messages with speaker roles, built with
the slice `dialog[max(0, i−k):i]`, whose exclusive upper bound keeps the target and later messages out. Strategy
labels, situation text and surveys never enter the input, and a unit test confirms that editing the target or
future messages leaves the input unchanged. The only optional non-text feature is a bin of the reply's index *i*;
position relative to conversation length would leak the future and is not used.

**Cleaning and missingness.** Inspection ([dataset_summary.json](results/full/dataset_summary.json)) found no empty
messages, missing labels or duplicate conversations. The only exclusion is the 683 supporter replies that open a
conversation and have no earlier message. **18,376 replies → 17,693 examples.** The same rows are used for every
context length, and the code checks this.

**Labels.** The strategies are imbalanced, from Question (3,801 replies, 21%) to Restatement or Paraphrasing
(1,089, 6%), and the mix changes over a conversation (Figure 1).

![Stacked bars of the eight strategies' shares by message-index bin in the training split: Question dominates early, Suggestions peak mid-conversation, Others grows late.](results/full/figures/strategy_by_position.png)

*Figure 1. Strategy mix by conversation position (full data, training split). Question makes up 64% of replies
at message index 0–2; Others (greetings, thanks, farewells) makes up 34% after message 30.*

**Splits.** Conversation IDs are shuffled with seed 510 and split 70/15/15 **by conversation**:

| Split | Conversations | Examples |
|---|---:|---:|
| Train | 910 | 12,382 |
| Validation | 195 | 2,722 |
| Test | 195 | 2,589 |

The code rejects any conversation or transcript that appears in more than one split. ESConv has no participant
IDs, so I cannot rule out the same crowd-worker appearing in different splits.

**Sample vs full data.** The repository bundles 100 whole training-partition conversations (1,383 supporter
replies, all eight strategies), with situation text, surveys and feedback removed
([selection.json](data/sample/selection.json)). They replace the interim sample of 80 greeting excerpts, which
had no reply text. `python main.py` runs the same protocol on this sample. That run checks that the code works;
it is not evidence about model quality.

**Limitations and biases.** The conversations come from paid, English-speaking crowd-workers, and supporters had
only brief training. Each reply has one self-chosen label, and there is no agreement study for this field. Several
strategies can be reasonable at the same moment, which limits any classifier's measured accuracy. The pool also
contains low-quality and inappropriate replies (Section 6.3).

## 4. Methodology

**Baselines.** The *majority baseline* always predicts the most common training label, Question. The *interim
model* is my checkpoint configuration:
- word uni- and bigram TF-IDF with 20,000 terms;
- Logistic Regression with C = 1 and no class weights;
- six messages of context.

Every new configuration has to beat it.

**Pre-registered staged selection.** I committed the search space and decision rules to
[config.py](config.py) before running them (commit `f33b854`). Selection uses grouped 5-fold cross-validation
on **training conversations only**. Each candidate is a scikit-learn `Pipeline`, so vectorizers are refit inside
every fold. The stages run in order, each starting from the previous winner:

| Stage | Setting | Candidates (simplest first) |
|---|---|---|
| A1 | class weights | none, balanced |
| A2 | model family | Complement NB, Logistic Regression, linear SVM |
| A3 | regularisation | C ∈ {0.1, 0.3, 1, 3, 10} |
| A4 | context messages | 1, 2, 4, 6, 8, 12 |
| A5 | features | word; + position; + character 2–5-grams; + both |

Each stage keeps the first candidate whose mean CV macro-F1 is within one standard error of the best
(SE = fold SD/√5). This avoids changing to a more complex setting for a gain within noise. Validation makes one
decision: the CV-selected model replaces the interim model only if its validation macro-F1 is higher. I fixed the
final model in `config.py` in one commit (`b41f77a`) and scored the test split once in the next (`40c855a`).
The commit history therefore shows that no choice depended on the test split.

**Metrics.** The primary metric is **macro-F1** over all eight labels, which weights each strategy equally, so
predicting only frequent strategies cannot score well. I also report accuracy, weighted F1 and per-strategy
scores; higher is better throughout. 95% intervals come from 1,000 bootstrap replicates that resample
conversations. All models share the same replicates, so differences between them are paired.

**Retrieval responder.** The pool is every training-split supporter reply with at least three words (12,006
replies), and a query is the final model's four-message context.
- *Generic*: returns the reply whose own context is most similar to the query (TF-IDF cosine).
- *Guided*: does the same among replies with the predicted strategy.
- *Oracle*: uses the gold strategy instead; analysis only.
- *Random*: a floor.

I measure strategy match, token-F1 and ROUGE-L against the real reply, plus distinct-2. The design was committed
before any retrieval evaluation (`420c4ba`).

**Human evaluation.** The protocol ([docs/human_evaluation.md](docs/human_evaluation.md)) and 30 fictional
scenarios (ESConv-like problems at early, middle and late stages, no crisis content) were committed before any
reply was generated for them. Guided and generic replies appear as A/B in seeded random order, and identical
pairs are excluded. A human participant rated each reply from 1 to 5 for empathy, relevance and helpfulness, flagged safety
concerns, and chose a preference. The primary test is an exact sign test on preferences; the secondary analysis
uses paired differences with bootstrap intervals and Wilcoxon tests.

**Configuration.** Seeds, hyperparameters and the locked model are in `config.py`. Each run saves its
configuration and environment. The full run reports any re-selection difference and evaluates the locked model.

## 5. Results

### 5.1 Model selection (RQ1)

![Five bar panels of mean grouped-CV macro-F1 with standard-error bars for each selection stage; the kept candidate is orange and a dashed line marks the one-SE threshold.](results/full/figures/cv_sweep.png)

*Figure 2. Staged grouped 5-fold CV on the 910 training conversations (full data). Higher is better.*

| Stage | Mean CV macro-F1 per candidate | Kept |
|---|---|---|
| A1 class weights | none 0.186 · **balanced 0.236** | balanced |
| A2 family | CNB 0.181 · **LR 0.236** · SVM 0.213 | LR |
| A3 C | **0.1: 0.232** · 0.3: 0.236 · 1: 0.236 · 3: 0.227 · 10: 0.215 | 0.1 (one-SE) |
| A4 context | 1: 0.211 · 2: 0.232 · **4: 0.237** · 6: 0.232 · 8: 0.225 · 12: 0.225 | 4 |
| A5 features | **word 0.237** · +position 0.204 · +char 0.235 · +both 0.219 | word |

Standard errors were 0.002–0.005 ([cv_sweep.csv](results/full/classification/cv_sweep.csv)).
- **Class weights:** balanced weights were the largest effect (+0.050, about ten standard errors).
- **Model family:** the linear SVM and Complement NB were clearly worse than Logistic Regression.
- **Regularisation:** the one-SE rule chose C = 0.1 over the nominal best C = 0.3, a difference of 0.004.
- **Context:** one message was too little. Contexts longer than four messages were slightly worse, probably
  because older messages add vocabulary unrelated to the next reply.
- **Features:** character n-grams added 50,000 features for no gain. Position features *lowered* macro-F1 by
  0.033, which I traced to an interaction with the regularisation chosen earlier (Section 5.3).

### 5.2 Validation decision and the single test evaluation

| Split | Model | Accuracy | Macro-F1 [95% CI] | Weighted F1 |
|---|---|---:|---:|---:|
| Validation (2,722) | Majority baseline | 0.196 | 0.041 [0.038, 0.044] | 0.064 |
| | Interim LR | **0.305** | 0.189 [0.177, 0.202] | **0.256** |
| | CV-selected LR | 0.258 | **0.224** [0.209, 0.239] | 0.254 |
| Test (2,589) | Majority baseline | 0.185 | 0.039 [0.036, 0.042] | 0.058 |
| | Interim LR | **0.306** | 0.195 [0.182, 0.208] | 0.259 |
| | **Final LR** | 0.290 | **0.262** [0.244, 0.277] | **0.290** |

*Table 2. Full data; higher is better; 95% conversation-bootstrap intervals
([comparison.csv](results/full/classification/comparison.csv), [test_bootstrap.json](results/full/classification/test_bootstrap.json)).*

The CV-selected model beat the interim model on validation macro-F1 (+0.035, paired CI [0.020, 0.051]), so it
became the final model. On test its paired gain was **+0.067 [0.049, 0.083]** over the interim model and +0.223
[0.204, 0.240] over the baseline. Accuracy did not improve: −0.047 on validation (CI [−0.063, −0.030]) and −0.016
on test (CI [−0.033, 0.002]). Test macro-F1 (0.262) is well above validation (0.224) for the final model but not
for the interim model (0.189 → 0.195). With 195 conversations per split, the exact level is uncertain; the
direction of the paired comparison is consistent.

![Grouped bars of macro-F1 and accuracy with 95% CIs for majority, interim and final models on validation and test.](results/full/figures/model_comparison.png)

*Figure 3. Classifier comparison (full data).*

### 5.3 Error analysis

**Per strategy.** Class weights shift predictions away from frequent strategies (Table 3, Figure 4). On test,
recall rose from almost zero to about 0.2–0.36 for four strategies the interim model rarely predicted: Reflection
(0.005 → 0.198), Self-disclosure (0.023 → 0.237), Restatement (0.052 → 0.364) and Information (0 → 0.195). The cost
falls on Affirmation and Reassurance (recall 0.240 → 0.068) and on Question (0.495 → 0.317, though precision rose
to 0.553).

| Test F1 | Question | Restate. | Reflection | Self-discl. | Affirm. | Suggest. | Inform. | Others |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Interim LR | **0.427** | 0.093 | 0.010 | 0.041 | **0.219** | **0.341** | 0.000 | 0.430 |
| Final LR | 0.403 | **0.262** | **0.189** | **0.218** | 0.105 | 0.309 | **0.153** | **0.456** |

![Per-strategy F1 bars on the test split for majority, interim and final models.](results/full/figures/per_class_f1.png)

*Figure 4. Per-strategy test F1 (full data).*

![Row-normalised confusion matrix of the final model on the test split; the Suggestions column collects many errors.](results/full/figures/confusion_matrix.png)

*Figure 5. Final model, test split, row-normalised (each row sums to 1).*

**Where errors go.** *Providing Suggestions* absorbs many errors: it is predicted 690 times for 469 true cases,
and the three most frequent confusions all land in it (Affirmation 122, Question 90, Others 85;
[test_error_analysis.json](results/full/classification/test_error_analysis.json)). Mid-conversation, a seeker
describing a problem is plausibly followed by reassurance, a question or a suggestion, and the earlier words do
not separate them. The highest-weighted n-grams point to *conversation phase*: greetings for Question ("hello",
"how are"), closings for Others ("thank you", "hope"), relationship words for Reflection ("my girlfriend"), and
only generic words for Affirmation ("okay", "just"). Macro-F1 is lowest in the first replies (0.137) and highest
after message 30 (0.217), and the final model beats the interim model in every position bin (Figure 6).

![Left: validation macro-F1 against number of training conversations for interim and final models. Right: test macro-F1 by message-index bin.](results/full/figures/learning_curve_and_position.png)

*Figure 6. Learning curve (validation) and test macro-F1 by position (full data).*

**Learning curve.** The interim model improves with more data (0.155 with 91 conversations → 0.189 with 910); the
final model is flat (0.222 → 0.224). The bag-of-n-grams representation, not data quantity, appears to be the
bottleneck.

**Why position features hurt (post-hoc, train-only CV, not used for selection;
[Appendix B](#appendix-b-post-hoc-position-diagnostic)).** At C = 0.1, adding position lowered macro-F1 from 0.237
to 0.204 and Affirmation recall fell to 0. At C = 1 it slightly helped (0.238 vs 0.235). Under strong L2
regularisation, seven unscaled one-hot indicators are cheaper to use than small TF-IDF weights, so the model falls
back on each bin's typical strategy. Because the staged search fixed C before testing features, it could not
detect this interaction.

### 5.4 Retrieval responder (RQ2, automatic)

| Test (2,589 contexts) | Strategy match | Token-F1 | ROUGE-L | Distinct-2 |
|---|---:|---:|---:|---:|
| Random reply | 0.134 | 0.104 | 0.084 | 0.428 |
| Generic | 0.205 | 0.125 | 0.104 | 0.358 |
| **Guided** | **0.291** | 0.126 | 0.104 | 0.364 |
| Oracle | 1.000 | **0.139** | **0.116** | 0.396 |

*Table 4. Full data, test split, higher is better ([test_retrieval_metrics.json](results/full/retrieval/test_retrieval_metrics.json)).*

Guidance raised strategy match by **+0.085 [0.064, 0.108]**, which equals the classifier's accuracy, as it must.
It did **not** change overlap with the real reply: token-F1 +0.001 [−0.003, 0.005] and ROUGE-L −0.001 [−0.004,
0.003]. Validation showed the same pattern. Even the oracle gained only 0.014 [0.009, 0.019] token-F1, because
filtering by strategy lowers how closely the retrieved reply's context matches (mean cosine 0.237 → 0.208). All
systems sit only about 0.02 above a random reply, which shows how little these metrics can distinguish (Liu et
al., 2016).

![Three bar panels (strategy match, token F1, ROUGE-L) with 95% CIs for random, generic, guided and oracle retrieval on the test split.](results/full/figures/retrieval_comparison.png)

*Figure 7. Retrieval systems on the test split (full data).*

<a id="human-evaluation"></a>
### 5.5 Human evaluation (RQ2, blind)

Of 30 scenarios, 13 produced identical replies and were excluded as planned. On the remaining 17 pairs,
the participant preferred guided retrieval **8 times**, generic retrieval **8 times**, and recorded **1 tie**
(two-sided exact sign test, **p = 1.0**). There is no preference advantage in this small sample.

| Criterion (1–5, higher is better) | Guided | Generic | Paired difference [95% CI] |
|---|---:|---:|---:|
| Empathy | 2.53 | 2.41 | +0.12 [−0.65, 0.88] |
| Relevance | 2.94 | 2.88 | +0.06 [−1.12, 1.18] |
| Helpfulness | 2.00 | 2.06 | −0.06 [−0.88, 0.71] |

Every secondary interval includes zero. Safety concerns were flagged for two guided and four generic replies;
these counts are descriptive, not a safety validation.

The participant supplied the scores in chat; Copilot transcribed them unchanged, including confirmation that
"yes" meant a safety concern for the first three pairs. An earlier AI-generated file was superseded and is not
used. System identities were hidden, but assistant commentary highlighted an offensive reply before rating.
This was not an independently administered study.

Sources: [human scores](data/human_eval/scores_full.csv),
[analysis](results/full/human_eval/analysis.json), [rater disclosure](data/human_eval/rater.json).

![Human preferences are tied at eight wins per method with one tie; mean criterion ratings are similar.](results/full/figures/human_eval.png)

<a id="reproducibility-checks"></a>
### 5.6 Reproducibility

Fresh clones in offline, 8 GB `python:3.14-slim` Linux containers passed all 9 tests and reproduced the
results. On arm64 every headline metric matched exactly (sample 14 s, full run 213 s). On x86-64 the locked
model's test macro-F1 was 0.2622 instead of 0.2620, and every reported metric moved by at most 0.0015. Because the
lbfgs solver stops at slightly different points on different CPUs, I state a tolerance of 0.005 instead of my
interim README's incorrect 10⁻⁵. One consequence was more serious: on x86-64 the A3 one-SE decision **flipped**.
C = 0.1 scored 0.2317 against a threshold of 0.2326, so the protocol kept C = 0.3 (validation macro-F1 0.229
vs 0.224). The run now reports this and still evaluates the locked model
([Appendix A](#appendix-a-reproducibility-measurements)). My selection rule was decided by a margin smaller than
numerical noise.

## 6. Discussion

### 6.1 Answering the questions

**RQ1: yes, but the predictor is weak.** Past-only text predicts the next strategy far better than the baseline
(test macro-F1 0.262 vs 0.039). The pre-registered refinements beat my interim model by 0.067, almost entirely
through **balanced class weights**. That matters because macro-F1 rewards finding rare strategies. A four-message
context and stronger regularisation added a little; model family, character n-grams and position features did
not. Still, the classifier is right on only 29% of test replies. It recognises the phase of a conversation better
than it predicts what a supporter will actually do.

**RQ2: no measurable gain in reply overlap.** Guided retrieval picks replies of the predicted strategy far more
often, but they resemble the real reply no more than generic retrieval's do. Even a perfect classifier would help
little, because restricting by strategy gives up context match. Human preferences were also tied (8–8, one tie);
the wide rating intervals do not establish equivalence.

### 6.2 Trade-offs and unsuccessful attempts

Class weighting trades accuracy on frequent strategies for recall on rare ones (4.7 points of accuracy on
validation; not significant on test). A planner that should use the whole range of strategies benefits; a system
that needs only the most likely strategy would prefer the interim model. The loss on Affirmation and Reassurance
matters in emotional support, where reassurance is a core skill: a guided responder built on this model would
rarely reassure.

Unsuccessful attempts, beyond the model choices in Section 5.1:
- Position features hurt at the chosen regularisation; scaling them or a joint search would have avoided this.
- Guided retrieval did not improve word overlap.
- The interim greeting sample could not exercise the pipeline and was replaced.
- The interim split had a rounding bug (909 instead of 910 training conversations), fixed before the checkpoint.
- My interim 10⁻⁵ tolerance claim did not hold across platforms.

The lesson I take is that a pre-registered search makes failures visible, but a staged design can also create
them.

### 6.3 Limitations: what the results do not establish

- **Labels.** Each reply has one self-chosen label with no agreement study, so some "errors" may be equally valid
  strategies. Macro-F1 understates how reasonable the predictions are, by an unknown amount.
- **One split.** The test conclusion rests on 195 conversations, and the jump from validation to test shows that
  split composition matters. Repeated grouped splits would give a better estimate.
- **Representation.** Bag-of-n-grams ignores meaning and word order, and the flat learning curve points to
  representation as the limit.
- **Safety.** Retrieved replies are unfiltered crowd-worker text. One reply in the human evaluation was a profane,
  misogynistic remark copied verbatim from ESConv's training data. Without filtering, this kind of system is unsafe
  for distressed users.
- **Human evaluation.** One participant rated a small fictional sample through AI-assisted administration;
  no clinical expertise or independent assessment was established.
- **Scope.** Nothing here shows that strategy-guided replies help real people.

### 6.4 Next steps

1. Use a frozen sentence encoder and repeated grouped splits.
2. Run a joint hyperparameter search.
3. Add a safety filter to the reply pool.
4. Retrieve within the classifier's top two strategies rather than its single prediction.
5. Repeat the human evaluation with several independent raters.

## 7. Conclusion

The strategy of a supporter's next reply in ESConv can be predicted from earlier messages better than chance, but
only moderately. A conversation-grouped, pre-registered selection improved test macro-F1 from 0.195 to 0.262,
mainly through balanced class weights. That made four rare strategies usable, at the cost of reassurance and with
no gain in accuracy. Using predicted strategies to filter an offline retrieval responder changed which strategy
its replies used, but not how closely they matched real replies. Strategy prediction is a measurable, useful
component; on its own it does not make reused replies better.

## References

Cheng, Y., Liu, W., Li, W., Wang, J., Zhao, R., Liu, B., Liang, X., & Zheng, Y. (2022). Improving multi-turn emotional support dialogue generation with lookahead strategy planning. In *Proceedings of EMNLP 2022* (pp. 3014–3026). Association for Computational Linguistics.

CoAI Group, Tsinghua University. (2021). *Emotional-Support-Conversation* [Dataset and code repository], commit f262d062ad74cb39b17ea476facc81568ddcba24. https://github.com/thu-coai/Emotional-Support-Conversation (CC BY-NC 4.0; retrieved November 23, 2026).

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Fan, R.-E., Chang, K.-W., Hsieh, C.-J., Wang, X.-R., & Lin, C.-J. (2008). LIBLINEAR: A library for large linear classification. *Journal of Machine Learning Research, 9*, 1871–1874.

Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. *Journal of the Royal Statistical Society: Series B, 69*(3), 369–390.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning* (2nd ed.). Springer.

Hill, C. E. (2009). *Helping skills: Facilitating exploration, insight, and action* (3rd ed.). American Psychological Association.

Ji, Z., Lu, Z., & Li, H. (2014). *An information retrieval approach to short text conversation* (arXiv:1408.6988). arXiv.

Joachims, T. (1998). Text categorization with support vector machines: Learning with many relevant features. In *Machine Learning: ECML-98* (pp. 137–142). Springer.

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804.

Li, J., Galley, M., Brockett, C., Gao, J., & Dolan, B. (2016). A diversity-promoting objective function for neural conversation models. In *Proceedings of NAACL-HLT 2016* (pp. 110–119).

Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. In *Text Summarization Branches Out* (pp. 74–81). Association for Computational Linguistics.

Liu, C.-W., Lowe, R., Serban, I., Noseworthy, M., Charlin, L., & Pineau, J. (2016). How NOT to evaluate your dialogue system: An empirical study of unsupervised evaluation metrics for dialogue response generation. In *Proceedings of EMNLP 2016* (pp. 2122–2132).

Liu, S., Zheng, C., Demasi, O., Sabour, S., Li, Y., Yu, Z., Jiang, Y., & Huang, M. (2021). Towards emotional support dialog systems. In *Proceedings of ACL-IJCNLP 2021* (pp. 3469–3483). https://aclanthology.org/2021.acl-long.269/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of naive Bayes text classifiers. In *Proceedings of ICML 2003* (pp. 616–623).

Tu, Q., Li, Y., Cui, J., Wang, B., Wen, J.-R., & Yan, R. (2022). MISC: A mixed strategy-aware model integrating COMET for emotional support conversation. In *Proceedings of ACL 2022* (pp. 308–319).

## Contributions and AI Assistance

This is an individual project. I wrote the proposal, chose ESConv and the research direction, decided the scope
change from a generator to a retrieval responder, approved each methodological decision before it was run, and
obtained explicit human ratings through the project conversation. The rater is described in
[rater.json](data/human_eval/rater.json); the scores are not attributed to an AI.

**AI tools used.**
- **OpenAI Codex** (before the November 23 checkpoint) helped implement the original data pipeline, leakage
  tests and interim baseline, inspect ESConv and its license, and draft the interim write-up.
- **GitHub Copilot CLI** (an AI coding agent, model Claude Opus 5.5; December 7–9) proposed the final-project plan
  and the pre-registered selection protocol. It wrote most of the final code: grouped CV sweep, cluster
  bootstrap, retrieval responder, human-evaluation tooling, error analysis, figures and chat demo. It ran the
  experiments and the Docker verification, drafted the 30 fictional scenarios and the rubric, and drafted
  README.md and this report.

**How the outputs were checked.**
- Unit tests cover leakage, fold grouping, context-length invariance and agreement of the fast macro-F1 with
  scikit-learn.
- The full run re-derives the selection and reports platform differences while evaluating the locked model.
- Metrics were recomputed from the saved prediction files.
- Fresh-clone runs in Linux containers were offline and memory-limited.
- The human participant supplied every rating explicitly; Copilot transcribed those values and preferences.
- The reported classifier metrics were recalculated from saved predictions. Reference verification and the
  student's final review remain outstanding.

An earlier AI-generated ratings file was committed, then superseded by explicit human responses. Only the human
responses are used in the reported rating analysis. All aggregate results are calculated by repository code.

## Appendix A. Reproducibility measurements

| Environment | Run | Wall time | Peak memory | Result |
|---|---|---:|---:|---|
| Linux arm64, Docker `python:3.14-slim`, `--network none`, 8 GB | sample | 13.9 s | 237 MiB | identical metrics to macOS |
| same | tests | 1.1 s | 127 MiB | 9/9 passed |
| same | full | 212.8 s | 618 MiB | identical headline metrics; one non-selected CV candidate (C = 10) 0.2161 vs 0.2149 |
| macOS 26.6 arm64, Python 3.13.7 | full | 195 s | 1.2 GB | development run |
| Linux x86-64 (same image, emulated with `DOCKER_PLATFORM=linux/amd64`) | sample | 25.3 s | 281 MiB | interim validation macro-F1 0.1206 vs 0.1210; all else identical |
| same | full | 442 s | 708 MiB | locked final test macro-F1 0.2622 (vs 0.2620), interim test 0.1945 (vs 0.1950), interim validation 0.1901 (vs 0.1890); re-selection keeps C = 0.3 (see below) |
| Windows 11, Python 3.14.7 (interim, Nov 23) | interim model | – | – | validation macro-F1 0.1901, same as x86-64 Linux |

**Selection flip on x86-64.** In stage A3, C = 0.3 scored 0.2370 ± 0.0044 and C = 0.1 scored 0.2317, below that
platform's one-SE threshold of 0.2326. On arm64 the threshold was 0.2312, so C = 0.1 was kept. On x86-64 the
protocol therefore continues with C = 0.3: context 4, word features, validation macro-F1 0.2291 vs 0.2243 for the
locked model. The run logs a warning, saves both choices in `selection_decision.json`, and evaluates the locked
model. I did not evaluate the C = 0.3 model on the test split.

Commands: `scripts/verify_fresh_clone.sh` (set `DOCKER_PLATFORM=linux/amd64` for x86-64). x86-64 was emulated on
an Apple-silicon host, so its wall times are slower than native.

## Appendix B. Post-hoc position diagnostic

Train-only grouped 5-fold CV, final model's other settings, run after the model was locked and not used for any
decision ([posthoc_position_interaction.json](results/full/classification/posthoc_position_interaction.json)):

| Features | C | CV macro-F1 (± SE) | Affirmation recall | Others recall |
|---|---:|---:|---:|---:|
| word | 0.1 | 0.237 ± 0.003 | 0.061 | 0.436 |
| word + position | 0.1 | 0.204 ± 0.002 | 0.000 | 0.600 |
| word | 1.0 | 0.235 ± 0.005 | 0.134 | 0.405 |
| word + position | 1.0 | 0.238 ± 0.006 | 0.104 | 0.480 |

## Appendix C. Evidence timeline (commits)

| Commit | Content |
|---|---|
| `0521e9b` | 100-conversation sample replaces the greeting excerpts |
| `f33b854` | selection protocol committed before running it |
| `b41f77a` | final model locked from CV + validation; test not evaluated |
| `40c855a` | single test evaluation |
| `420c4ba` | retrieval design, scenarios and rubric committed before any scenario reply existed |
| `f9f0b4a` | blind rating sheet generated |
| `0ec64e0` | explicit human ratings committed, superseding AI-generated scores, before the human-score analysis |
