# Music Popularity-Bias Recommender

## Overview

This project compares different methods for reducing popularity bias in music recommendation systems.

Music recommender systems often recommend popular artists more frequently than lesser-known artists. The goal of this research is to determine how popularity bias can be reduced without losing too much recommendation accuracy. The project also examines how these methods perform for users with different listening preferences.

## Recommendation Methods

The project compares four recommendation methods using the same ALS model and candidate artists.

1. **ALS Baseline:** Generates recommendations without any popularity bias correction.
2. **Popularity Penalty:** Reduces the recommendation scores of popular artists.
3. **Binary xQuAD:** Balances recommendations between popular and less popular artists.
4. **Calibrated Popularity:** Adjusts recommendations to match each user's historical popularity preferences.

## Dataset

The project uses the Last.fm-360K dataset, which contains approximately 360,000 users, 290,000 artists, and 17.5 million user-artist interactions.

Listening counts are treated as implicit feedback. The dataset is downloaded automatically and is not included in the GitHub repository.

## Experimental Setup

- Recommendation model: Alternating Least Squares (ALS)
- Interaction weighting: BM25
- ALS factors: 64
- Training iterations: 12
- Candidate artists per user: 80
- Final recommendations per user: 10
- Evaluation sample size: 3,000 users
- Lambda values: 0.0, 0.1, 0.3, 0.5, 0.7, and 1.0

The Week 10 experiment uses an approximately 70/10/20 training, validation, and testing split.

The validation set is used to select lambda values, while the testing set is used to evaluate the selected settings. Artist popularity and user popularity preferences are calculated using training data only.

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Recall@10 | Measures how many relevant artists are recommended |
| NDCG@10 | Measures how well relevant artists are ranked |
| Average Recommendation Popularity (ARP) | Measures the average popularity of recommended artists |
| Catalog Coverage | Measures how much of the artist catalog is recommended |
| Gini Index | Measures inequality in artist recommendation exposure |
| Calibration KL | Measures how closely recommendations match users' historical popularity preferences |

The project also uses the Wilcoxon signed-rank test with Holm correction to evaluate statistical significance.

## Week 10 Results

The following results were obtained using the selected lambda values on the primary test sample of 3,000 users.

| Method | Lambda | Recall | NDCG | ARP | Calibration KL | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| ALS | 0.0 | 0.1129 | 0.1184 | 6004.52 | 0.6248 | 1.91% |
| Popularity Penalty | 0.1 | 0.1109 | 0.1156 | 5432.99 | 0.6218 | 1.95% |
| Binary xQuAD | 1.0 | 0.1103 | 0.1145 | 5079.43 | 0.5523 | 1.93% |
| Calibrated Popularity | 1.0 | 0.1112 | 0.1148 | 5280.41 | 0.0274 | 2.02% |

### Key Findings

- All three popularity bias reduction methods significantly reduced average recommendation popularity.
- Binary xQuAD achieved the largest reduction in average artist popularity.
- Calibrated Popularity reduced calibration error by approximately 95.6% on the primary test sample.
- Calibrated Popularity was the only mitigation method whose decrease in recall was not statistically significant on the primary test sample.
- All three mitigation methods experienced a statistically significant decrease in NDCG.
- The main popularity and calibration findings remained consistent across three user samples.
- Recommendation performance varied across niche, moderate, and mainstream listeners.

## Project Structure

```
music-popularity-bias-recommender/
├── requirements.txt
├── README.md
├── data/
├── notebooks/
│   ├── 01_explore_longtail.py
│   └── 02_baseline.py
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── popularity.py
│   ├── model.py
│   ├── metrics.py
│   ├── rerank.py
│   ├── experiment.py
│   └── validation.py
├── results/
├── app/
│   └── demo.py
├── paper/
│   └── outline.md
├── run_experiment.py
├── run_group_analysis.py
├── run_week10.py
├── test_cp.py
└── test_validation.py
```

## Setup

Python 3.12.9 was used for the Week 10 experiment.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Experiments

Run the earlier recommendation comparison:

```bash
python run_experiment.py
```

Run the listener-group analysis:

```bash
python run_group_analysis.py
```

Run the Week 10 validation and evaluation pipeline:

```bash
python run_week10.py
```

Results and figures are saved in the `results/` directory.

## Testing

Run the Calibrated Popularity tests:

```bash
python test_cp.py
```

Run the dataset validation tests:

```bash
python test_validation.py
```

## Limitations

The experiments use historical listening data rather than feedback from real-time users.

The sampling consistency checks use the same trained ALS model with different user samples. They do not measure variation caused by retraining the model.

The methods are also limited to the candidate artists generated by ALS.

## Next Steps

The next phase of the project will focus on developing an interactive visual application that allows users to explore the recommendation methods, popularity distributions, and accuracy-bias trade-offs.

The final phase will focus on completing the research paper and presentation.