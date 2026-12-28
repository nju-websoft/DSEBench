# DSEBench corrections

## Figure 3(a) · Query relevance

The [corrected left panel of Figure 3 (PDF)](Figures/fig3a.pdf) shows that 68.19% of the 7,415 judgments were labeled irrelevant to the query (5,056 judgments), consistent with Table 2.

## Table 4 · Retrieval results

We reran coCondenser after correcting the second-stage training labels and isolating each fold’s checkpoints. Only candidates with positive relevance scores enter the positive lists. Both splits selected a learning rate of 1e−5 and a batch size of 8. Five-fold coCondenser remains the top performer on all six metrics.

The two linked rows contain the new top-20 rankings for all 141 test cases. See the [training instructions](../Code/Retrieval/README.md#cocondenser) for reproduction details.

| Setting | Model | MAP@5 | MAP@10 | NDCG@5 | NDCG@10 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| Unsupervised | BM25 | 0.0982 | 0.1739 | 0.3059 | 0.3416 | 0.1705 | 0.2769 |
| Unsupervised | TF-IDF | 0.0921 | 0.1615 | 0.2971 | 0.3227 | 0.1572 | 0.2576 |
| Unsupervised | BGE | 0.1045 | 0.1834 | 0.3233 | 0.3598 | 0.1756 | 0.2887 |
| Unsupervised | GTE | 0.1104 | 0.1921 | 0.3267 | 0.3649 | 0.1820 | 0.2983 |
| No fine-tuning | DPR | 0.1072 | 0.1757 | 0.3248 | 0.3472 | 0.1706 | 0.2695 |
| No fine-tuning | ColBERTv2 | 0.1072 | 0.1799 | 0.3206 | 0.3510 | 0.1687 | 0.2720 |
| No fine-tuning | coCondenser | 0.1029 | 0.1671 | 0.3142 | 0.3326 | 0.1597 | 0.2525 |
| Five-fold | DPR | 0.1204 | 0.1929 | 0.3574 | 0.3769 | 0.1833 | 0.2967 |
| Five-fold | ColBERTv2 | 0.1247 | 0.2052 | 0.3449 | 0.3779 | 0.1909 | 0.3066 |
| Five-fold | [coCondenser](Retrieval/coCondenser_5_fold_results.json) | **0.1319** | **0.2232** | **0.3661** | **0.4082** | **0.2062** | **0.3391** |
| Annotator | DPR | 0.1194 | 0.1936 | 0.3551 | 0.3757 | 0.1851 | 0.2914 |
| Annotator | ColBERTv2 | 0.1109 | 0.1925 | 0.3360 | 0.3760 | 0.1800 | 0.3033 |
| Annotator | [coCondenser](Retrieval/coCondenser_annotators_results.json) | 0.1255 | 0.2134 | 0.3635 | 0.4015 | 0.1928 | 0.3232 |
| Relevance feedback | Rocchio-P | 0.1033 | 0.1782 | 0.3139 | 0.3452 | 0.1713 | 0.2837 |
| Relevance feedback | Rocchio-PN | 0.1023 | 0.1773 | 0.3125 | 0.3441 | 0.1696 | 0.2828 |

## Table 6 · Feature ablation

We recalculated the F1 scores for feature ablation.

| Feature ablation F1 | BM25 | DPR (no fine-tuning) | coCondenser (five-fold) | coCondenser (annotator) |
|---|---:|---:|---:|---:|
| Query relevance | 0.4819 | 0.4282 | 0.4193 | 0.4754 |
| Target similarity | 0.4750 | 0.3296 | 0.3351 | 0.3675 |

## Table 7 · Field preferences by frequency

We recounted how often each field was selected. The results are shown below.

| Method | Fields from most to least frequently selected |
|---|---|
| Feature ablation | description > summary > title > tags > author |
| LIME | description > title > tags > summary > author |
| SHAP | description > summary > title > tags > author |
| LLM (zero-shot) | tags > description > summary > author > title |
| LLM (few-shot) | description > tags > title > author > summary |

**Section 5, paragraph following Table 7.** Replace “All methods prioritize description, likely due to its rich information.” with the following sentence.

> Feature ablation, LIME, SHAP, and the few-shot LLM select description most often, while the zero-shot LLM selects tags most often.
