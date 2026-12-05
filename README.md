# Isolation Forest from Scratch: Reproduction on Credit Card Fraud

COMP3314 Introduction to Machine Learning (HKU) — Group 31 course project.

> Fork of the team repository [Ismayil06/COMP3314_Isolation_Forest](https://github.com/Ismayil06/COMP3314_Isolation_Forest).
> Commit history and authorship are unchanged. My contributions are listed under [Team and Contributions](#team-and-contributions).

We implement **Isolation Forest** (Liu, Ting & Zhou, ICDM 2008) from scratch in Python and test
the paper's main claims on the Kaggle credit card fraud data set (284,807 transactions, 0.17% fraud).
We also implement **SCiForest** (Liu, Ting & Zhou, ECML PKDD 2010) from scratch as an extension.

**Main findings (our results, not the paper's):**
- Our implementation matches scikit-learn's `IsolationForest` (AUC within 0.01 on three synthetic
  data sets) and reaches ROC-AUC 0.949 on the fraud data with the paper's defaults (t = 100, ψ = 256).
- The paper's convergence claim holds: AUC flattens by about t = 50–100 trees.
- ROC-AUC hides what matters for fraud review: AUC stays at about 0.95 for every ψ from 32 to 32,768,
  while average precision roughly doubles (0.12 at ψ = 128, 0.24 at ψ = 2048).
- On this data, sub-sampling buys speed, not accuracy. Using the whole data set beats ψ = 256 on
  average precision (0.236 vs 0.162), and a direct test finds no masking between frauds. SCiForest,
  designed for clustered anomalies, does worse than iForest here. Together this suggests the frauds
  are scattered rather than clustered.

## Team and Contributions

Four-person team. Each member owned separate parts of the code, as the commit history shows.

| Member | GitHub | Owned |
|---|---|---|
| Tom Xu | [@tieronedistribution](https://github.com/tieronedistribution) | Core Isolation Forest (`src/iforest/`): c(n), iTree, PathLength, iForest, anomaly score; check against scikit-learn; core unit tests; final README |
| Anthony Willyam | [@anthonylyam](https://github.com/anthonylyam) | Credit card data loader; C3 (sub-sampling size ψ) and C4 (number of trees) experiments |
| Ismayil | [@Ismayil06](https://github.com/Ismayil06) | Repository setup; C1 (paper defaults on fraud data) |
| Buen Hoxha | [@BHoxhaAL](https://github.com/BHoxhaAL) | C8 and C11, below |

**My work (Buen Hoxha):**
- **SCiForest extension (C11).** Implemented SCiForest from scratch (`src/sciforest/`): hyperplane
  splits chosen by Sdgain, with the acceptable-range rule. Verified it on synthetic data, where it keeps
  AUC 0.86 at 30% clustered contamination while iForest falls to 0.21. Then showed it does *worse* than
  iForest on the fraud data (AP 0.035 vs 0.148) and traced why: a 256-row sample holds 0.4 frauds on
  average, so SCiForest isolates extreme genuine transactions instead (94% of its top 0.1%).
- **Masking and sub-sampling (C8).** Designed a direct masking test (path-length slope per extra fraud
  in a tree's sample, 500 trees per ψ), found no masking, and showed the whole data set beats ψ = 256
  on average precision (0.236 vs 0.162), the opposite of the paper's Fig. 4. Showed that the paper's
  s ≥ 0.6 cut-off flags different shares of transactions as ψ changes.
- **Fraud metrics** (`src/utils/metrics.py`): precision@k and recall at a review budget, used by
  every experiment, plus plotting helpers.
- **16 unit tests** (`tests/test_sciforest.py`, `tests/test_metrics.py`).

---

## 1. Paper

| Field   | Value |
|---------|-------|
| Title   | Isolation Forest |
| Authors | Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou |
| Venue   | 2008 Eighth IEEE International Conference on Data Mining (ICDM 2008), pp. 413–422 |
| DOI     | [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17) |

The algorithm is implemented from scratch following Algorithms 1–3 and Equations 1–2 of the paper.
No official code was used. scikit-learn's `IsolationForest` is used only as a reference to check
our results.

Paper defaults, used throughout unless stated: t = 100 trees, sub-sampling size ψ = 256 (drawn
without replacement), tree height limit l = ⌈log₂ ψ⌉, anomaly score s(x, ψ) = 2^(−E[h(x)] / c(ψ))
with c(n) = 2H(n − 1) − 2(n − 1)/n.

## 2. Data

| Property | Value |
|----------|-------|
| Name | Credit Card Fraud Detection (ULB Machine Learning Group / Worldline) |
| Source | [Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Size | 284,807 transactions over two days (September 2013), 492 frauds (0.172%) |
| Attributes | 30: `Time`, `V1`–`V28` (PCA components, anonymised), `Amount` |
| Label | `Class` (1 = fraud). Used **only for evaluation**, never for training |

This data set is not in the paper, so our comparison with the paper is about trends, not exact numbers.

**Download:** the file is not included in this repository. Download `creditcard.csv` from the Kaggle
page above and place it at `data/raw/creditcard.csv`.

## 3. Setup

Requires **Python 3.9 or newer**.

```bash
git clone https://github.com/BHoxhaAL/COMP3314_Isolation_Forest.git
cd COMP3314_Isolation_Forest
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. How to Run

Run everything from the repository root. Results are written to `results/tables/` (CSV) and
`results/figures/` (PNG). Run times are approximate, measured on our machine.

```bash
pytest                                                   # 59 unit tests, about 20 s
python experiments/cc_main.py                            # C1: paper defaults on fraud data, under 1 min
python experiments/cc_trees.py                           # C4: number of trees, about 2 min
python experiments/cc_psi.py                             # C3: sub-sampling size, about 10 min
python experiments/cc_scores.py                          # C8: masking, whole data vs sub-sample, cut-offs, about 8 min
python experiments/cc_sciforest.py                       # C11: SCiForest extension, about 4 min
```

**Check against scikit-learn** (synthetic data, about 1 min). This script needs `src` on the
Python path, so the command depends on your system:

```bash
# Mac / Linux
PYTHONPATH=src python experiments/sanity_check_sklearn.py
```

```bat
:: Windows Command Prompt
set PYTHONPATH=src
python experiments/sanity_check_sklearn.py
```

```powershell
# Windows PowerShell
$env:PYTHONPATH = "src"
python experiments/sanity_check_sklearn.py
```

`cc_scores.py` and `cc_sciforest.py` accept `--parts` and `--seeds` to run one part at a time,
e.g. `python experiments/cc_scores.py --parts fullsample --seeds 1 2`.

## 5. What Is Implemented

```
src/iforest/core.py      c(n), iTree (Algorithm 2), iForest (Algorithm 1), PathLength (Algorithm 3), score (Eq. 2)
src/sciforest/core.py    SCiForest: hyperplane splits chosen by Sdgain, acceptable range
src/datasets/            credit card loader
src/utils/               fraud metrics (precision@k, recall at a review budget), plotting helpers
experiments/             one script per experiment
tests/                   unit tests
```

**Implementation choice not fixed by the paper:** a node is split only on attributes that are not
constant within that node. If every attribute is constant, the node becomes a leaf.

**What the tests check (all 59 pass):**
- c(n) against hand-computed values (c(2) = 1, c(3) = 5/3, c(4) = 13/6) and against the recurrence
  c(n + 1) − c(n) = 2/(n + 1).
- Tree structure: a fully grown tree on 256 points has 2ψ − 1 = 511 nodes, the height limit is
  respected, and no point is lost or duplicated.
- Our fast path-length code against a literal implementation of Algorithm 3.
- By simulation (2,000 trees), that the i-th of n evenly spaced points has expected path length
  H(i − 1) + H(n − i), a result we derive in the report.
- Scores lie in (0, 1), an obvious outlier gets the highest score, and results match scikit-learn.

## 6. Results

All numbers in this section are **our results**. Unless stated, the whole data set is both fitted
and scored (as in the paper's Table 3), with t = 100, ψ = 256, and mean ± standard deviation over
5 seeds (0–4).

Because only 0.17% of transactions are fraud, ROC-AUC alone can look good while most top-ranked
transactions are genuine. We therefore also report average precision (AP), precision among the
492 highest scores (P@492), and recall when the top 0.1%, 0.5% or 1% of transactions are reviewed.

### 6.1 Check against scikit-learn

Three synthetic data sets, 5 seeds each (`sanity_check_sklearn.py`):

| Data set | AUC (ours) | AUC (scikit-learn) | Rank correlation, ours vs sklearn | Rank correlation, ours vs ours (other seed) |
|---|---:|---:|---:|---:|
| 2-D Gaussian + scattered anomalies | 0.995 ± 0.001 | 0.996 ± 0.001 | 0.969 | 0.965 |
| 10-D Gaussian + wider anomalies | 0.889 ± 0.005 | 0.897 ± 0.006 | 0.931 | 0.925 |
| Two clusters + clustered anomalies | 0.831 ± 0.012 | 0.835 ± 0.018 | 0.951 | 0.952 |

Our scores agree with scikit-learn's as closely as they agree with themselves under a different
random seed.

### 6.2 C1: Paper defaults on fraud data

| ROC-AUC | AP | P@492 | Recall, top 0.1% | Recall, top 0.5% | Recall, top 1% |
|---:|---:|---:|---:|---:|---:|
| 0.949 ± 0.003 | 0.148 ± 0.025 | 0.26 ± 0.03 | 0.17 ± 0.04 | 0.42 ± 0.03 | 0.59 ± 0.04 |

![ROC and precision-recall curves](results/figures/cc_main.png)

### 6.3 C4: Number of trees

| t | 1 | 5 | 10 | 50 | 100 | 300 |
|---|---:|---:|---:|---:|---:|---:|
| AUC | 0.848 | 0.924 | 0.930 | 0.947 | 0.949 | 0.950 |

AUC flattens by about t = 50–100 trees, as the paper reports (Fig. 5).

![AUC vs number of trees](results/figures/cc_trees.png)

### 6.4 C3: Sub-sampling size ψ

| ψ | 32 | 128 | 256 | 512 | 2048 | 8192 | 32768 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AUC | 0.946 | 0.947 | 0.949 | 0.951 | 0.953 | 0.951 | 0.951 |
| AP | 0.13 | 0.12 | 0.15 | 0.18 | 0.24 | 0.25 | 0.24 |

- AUC is flat from ψ ≈ 32 upwards, which agrees with the paper (Fig. 6).
- AP keeps rising until ψ ≈ 2048. The paper chose ψ using AUC only, which misses this.
- ψ = 2 gives AUC 0.5: every tree has a single split, so almost all scores are equal.
- Time: from ψ = 256 to 16,384 (64×), total time grows 2.9× (5.2 s → 15.0 s), against 1.6× in the
  paper (Sec. 6). Scoring all 284,807 rows dominates the total; training alone grows about 29×.

![AUC, AP and time vs psi](results/figures/cc_psi.png)

### 6.5 C8: Sub-sampling, masking and score cut-offs

**Whole data vs sub-sample** (3 seeds). The paper's Fig. 4 shows sub-sampling *raising* AUC by
reducing masking. We find the opposite direction on this data:

| Sample | AUC | AP | P@492 | Recall, top 1% | Training time |
|---|---:|---:|---:|---:|---:|
| ψ = 256 | 0.950 ± 0.003 | 0.162 ± 0.014 | 0.28 | 0.61 | 0.1 s |
| Whole data (ψ = n) | 0.953 ± 0.003 | 0.236 ± 0.013 | 0.32 | 0.72 | 68 s |

**Direct masking test.** Each tree's sample holds a random number of frauds. If frauds masked each
other, unseen frauds would get longer paths in trees that saw more frauds. Slope of fraud path
length (in units of c(ψ)) per extra fraud in the sample, 500 trees each, 95% CI:

| ψ | Mean frauds per sample | Slope |
|---|---:|---:|
| 256 | 0.4 | −0.009 ± 0.026 |
| 2048 | 3.6 | +0.007 ± 0.009 |
| 8192 | 14.1 | +0.002 ± 0.004 |

All confidence intervals include zero, so we find no masking.

![Masking test](results/figures/cc_scores_masking.png)

**Fixed score cut-offs change meaning with ψ** (seed 0). The paper reads s ≥ 0.6 as a potential
anomaly (Fig. 3), but what that cut-off flags depends on ψ:

| ψ | Share flagged by s ≥ 0.6 | Precision | Recall |
|---|---:|---:|---:|
| 256 | 0.57% | 0.15 | 0.49 |
| 8192 | 0.21% | 0.29 | 0.35 |

![Score distributions](results/figures/cc_scores_distributions.png)

**Irrelevant attributes dilute the score.** An iForest trained on only the two attributes that
separate fraud best on their own (V14 and V4) reaches AUC 0.964 and AP 0.580, against AP 0.15 with
all 30 attributes. The pair was chosen *using labels*, so this is an upper bound, not a valid
unsupervised result. It illustrates how irrelevant attributes hurt iForest (the curse of
dimensionality the paper addresses in Sec. 5.3).

![Score map on V14 and V4](results/figures/cc_scores_contour.png)

### 6.6 C11 Extension: SCiForest

SCiForest replaces iForest's random axis-parallel cuts with hyperplane cuts chosen to separate
clusters (q = 2 attributes per hyperplane, τ = 10 candidates, as in its paper).

**Synthetic check.** With one dense anomaly cluster, SCiForest keeps AUC 0.86 at 30% contamination
while iForest falls to 0.21. With scattered anomalies both reach about 0.998. This reproduces the
SCiForest paper's main claim, so the implementation works.

**Fraud data** (t = 100, ψ = 256, 5 seeds):

| | iForest (ours) | SCiForest (ours) |
|---|---:|---:|
| ROC-AUC | 0.949 ± 0.003 | 0.926 ± 0.001 |
| AP | 0.148 ± 0.025 | 0.035 ± 0.004 |
| P@492 | 0.26 | 0.05 |
| Recall, top 1% | 0.59 | 0.26 |
| Genuine share of the top 0.1% | 0.71 | 0.94 |
| Mean leaf depth | 6.8 | 32.1 |
| Large-node splits that cut off a single point | 22% | 68% |
| Fit + score time | 2.2 s | 20.5 s |

At a 0.5% review budget, 82 frauds are caught by both methods, 143 by iForest only and 1 by
SCiForest only.

**Why SCiForest loses here:** a 256-row sample holds on average 0.4 frauds, so there is rarely a
fraud cluster to separate. Instead it cuts off extreme *genuine* transactions one at a time, which
is why 94% of its top 0.1% are genuine. On the two attributes V14 and V4 alone, it does not lose
(AP 0.643 ± 0.006 vs 0.606 ± 0.023 for iForest), so the loss on the full data comes with the other
28 attributes.

![SCiForest vs iForest](results/figures/cc_sciforest_main.png)

## 7. Comparison with the Paper's Claims

| Paper claim | Paper evidence | Our finding on credit card fraud | Agrees? |
|---|---|---|---|
| AUC converges at a small number of trees | Fig. 5 | Flat by t ≈ 50–100 | Yes |
| A small ψ (128–512) is near-optimal | Fig. 6, Sec. 5.2 | AUC: flat from ψ ≈ 32. AP: keeps rising until ψ ≈ 2048 | AUC yes, AP no |
| Time grows slowly with ψ | Sec. 6: 64× ψ → 1.6× time | 64× ψ → 2.9× total time | Partly |
| Sub-sampling reduces masking and raises accuracy | Sec. 3, Fig. 4: Mulcross AUC 0.67 → 0.91 | Whole data beats ψ = 256; no masking found | No, on this data |

**Not covered:** comparison with ORCA, LOF and Random Forest (paper Table 3), training on normal
instances only (Sec. 5.4), and Kurtosis attribute selection for high-dimensional data (Sec. 5.3).

## 8. Limitations of Our Experiments

- **One data set, not from the paper.** Only trends can be compared with the paper, not exact numbers.
- **ψ also sets tree depth.** The height limit is ⌈log₂ ψ⌉ (8 at ψ = 256, 19 on the whole data), so
  the gains from larger ψ may come from more data, deeper trees, or both. We did not separate the two.
- **Run times** come from a pure-Python implementation on one machine. Only relative trends are
  comparable with the paper.
- **The masking test has little power at ψ = 256**, where a sample holds only 0.4 frauds on average.
  The evidence comes mainly from ψ = 2048 and 8192.
- **`Time` is kept as an attribute.** Dropping it changes AUC by less than 0.01 and AP by about +0.02
  (5 seeds).
- **The 2-D results (V14 and V4) use labels to choose the attributes**, so they are optimistic for
  both methods.
- Seeds: 5 for most experiments, 3 for the whole-data runs.

## 9. Own Work vs Reused Code

| Component | Source |
|---|---|
| iTree, iForest, PathLength, anomaly score (`src/iforest/`) | Own implementation from scratch (paper Algorithms 1–3, Eq. 1–2) |
| SCiForest (`src/sciforest/`) | Own implementation from scratch (SCiForest paper Algorithms 1–2, Eq. 2–3) |
| Data loader, fraud metrics, plotting helpers, experiment scripts, tests | Own code |
| ROC-AUC and average precision | `sklearn.metrics` (reused) |
| Reference iForest for checking | scikit-learn `IsolationForest` (reused, comparison only) |
| Data handling and plots | `numpy`, `pandas`, `matplotlib` |

## 10. References

1. F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation Forest. *ICDM 2008*, pp. 413–422.
2. F. T. Liu, K. M. Ting, Z.-H. Zhou. On Detecting Clustered Anomalies Using SCiForest.
   *ECML PKDD 2010*, LNAI 6322, pp. 274–290.
3. A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. Calibrating Probability with
   Undersampling for Unbalanced Classification. *IEEE SSCI 2015*. (Credit card data set; see the
   Kaggle page for the full list of requested citations.)
4. F. Pedregosa et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning
   Research* 12, pp. 2825–2830, 2011.
