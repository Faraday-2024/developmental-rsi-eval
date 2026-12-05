# Analytic design sensitivity (assumptions, not model results)

SD is the unknown SD of question-level paired Brier differences,
after pooling both models within each question. Two-sided normal
approximation; family alpha=.05, two comparisons, target power=.80.
Bootstrap intervals, non-normality and probability missingness can differ.

| Unique questions | Assumed paired SD | CI half-width | Approx. 80% MDE |
|---:|---:|---:|---:|
| 300 | 0.10 | 0.0129 | 0.0178 |
| 300 | 0.20 | 0.0259 | 0.0356 |
| 300 | 0.30 | 0.0388 | 0.0534 |
| 300 | 0.40 | 0.0518 | 0.0712 |
| 600 | 0.10 | 0.0092 | 0.0126 |
| 600 | 0.20 | 0.0183 | 0.0252 |
| 600 | 0.30 | 0.0275 | 0.0378 |
| 600 | 0.40 | 0.0366 | 0.0503 |
| 1200 | 0.10 | 0.0065 | 0.0089 |
| 1200 | 0.20 | 0.0129 | 0.0178 |
| 1200 | 0.30 | 0.0194 | 0.0267 |
| 1200 | 0.40 | 0.0259 | 0.0356 |

Target absolute Brier difference: 0.020.
These assumptions do not change the frozen sample size or authorize more compute.
