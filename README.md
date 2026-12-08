# Music Popularity-Bias Recommender

## Overview

This project compares methods for reducing popularity bias in music recommendation systems. The goal is to determine how exposure to less popular artists can be increased while maintaining recommendation accuracy. The project also examines how these methods perform for listeners with different popularity preferences.

## Recommendation Methods

All four methods use the same Alternating Least Squares (ALS) model and candidate artists.

1. **ALS Baseline:** Generates recommendations without popularity bias correction.
2. **Popularity Penalty:** Reduces the recommendation scores of popular artists.
3. **Binary xQuAD:** Balances recommendations between head and non-head artists based on user preferences.
4. **Calibrated Popularity (CP):** Adjusts recommendations to match each user's historical distribution of head, mid-tier and tail artists.

## Dataset

The project uses the Last.fm-360K dataset.

| Dataset characteristic | Count |
|---|---:|
| Users | 358,868 |
| Artists | 292,385 |
| User-artist interactions | 17,535,606 |
| Training interactions | 12,593,742 |
| Validation interactions | 1,578,515 |
| Testing interactions | 3,363,349 |
| Users eligible for evaluation | 358,657 |

Listening counts are treated as implicit feedback. The dataset is downloaded automatically and is not included in the repository.

The final experiment uses an approximately 70/10/20 training, validation and testing split. Users with fewer than five artist interactions are retained in the training data but excluded from held-out evaluation.

## Experimental Setup

| Parameter | Value |
|---|---|
| Recommendation model | ALS |
| Interaction weighting | BM25 |
| BM25 K1 | 100 |
| BM25 B | 0.8 |
| ALS factors | 64 |
| Training iterations | 12 |
| ALS random seed | 0 |
| Dataset split seed | 0 |
| Candidates per user | 80 |
| Recommendations per user | 10 |
| Users per evaluation sample | 3,000 |
| Evaluation sample seeds | 1, 2, 3 |
| Lambda values | 0.0, 0.1, 0.3, 0.5, 0.7, 1.0 |

Lambda values are selected using the validation set, subject to a maximum relative recall reduction of 5% compared with ALS.

Popularity Penalty and Binary xQuAD minimize average recommendation popularity within this constraint. Calibrated Popularity minimizes calibration error.

The selected settings are evaluated on the held-out test set. Artist popularity and user popularity preferences are calculated using training data only.

## Artist Popularity

Artist popularity is defined as the number of distinct training users who listened to an artist.

Artists are ranked by popularity and divided into three tiers based on cumulative training interaction share.

| Tier | Artists | Observed listener range | Interaction share |
|---|---:|---:|---:|
| Head | 161 | 8,930–55,490 | 20.06% |
| Mid | 1,054 | 1,745–8,827 | 29.94% |
| Tail | 291,170 | 0–1,744 | 50.00% |

Binary xQuAD uses head and non-head categories, while Calibrated Popularity uses all three tiers.

## Listener Groups

Listeners are ranked by the mean popularity of the artists in their training histories. The full listener population is divided into three approximately equal groups using rank-based tertiles.

The implementation uses `argsort(argsort(mean_popularity))` to obtain listener ranks and assigns groups using `rank * 3 // n_users`.

| Group | Population | Minimum score | Maximum score |
|---|---:|---:|---:|
| Niche | 119,623 | 1.0000 | 3722.7619 |
| Moderate | 119,623 | 3722.7714 | 6603.0000 |
| Mainstream | 119,622 | 6603.0323 | 54664.0000 |

These are observed boundaries from the final experiment. Equal popularity scores may span groups because ties follow NumPy's default sorting order.

The complete group definitions are saved in `results/week10_group_boundaries.json`.

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Recall@10 | Fraction of held-out relevant artists retrieved |
| NDCG@10 | Ranking quality of relevant recommendations |
| Average Recommendation Popularity (ARP) | Mean training popularity of recommended artists |
| Catalog Coverage | Fraction of the artist catalog recommended |
| Gini Index | Inequality in recommendation exposure across the catalog |
| Calibration KL | Difference between historical and recommended popularity distributions |

Higher recall, NDCG and coverage are preferred. Lower ARP, Gini and calibration KL indicate lower popularity, exposure concentration and calibration error, respectively.

## Final Experimental Results

The following results were obtained using the validation-selected lambda values on the primary test sample of 3,000 listeners.

| Method | Lambda | Recall | NDCG | ARP | KL | Coverage | Gini |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALS | 0.0 | 0.11293 | 0.11837 | 6004.52 | 0.62479 | 1.911% | 0.99247 |
| Popularity Penalty | 0.1 | 0.11087 | 0.11565 | 5432.99 | 0.62176 | 1.950% | 0.99211 |
| Binary xQuAD | 1.0 | 0.11031 | 0.11446 | 5079.43 | 0.55234 | 1.928% | 0.99217 |
| Calibrated Popularity | 1.0 | 0.11121 | 0.11475 | 5280.41 | 0.02737 | 2.016% | 0.99118 |

### Key Findings

- All three mitigation methods reduced average recommendation popularity significantly.
- Binary xQuAD achieved the largest average popularity reduction, approximately 15.4%.
- Calibrated Popularity reduced calibration error by approximately 95.6%.
- Calibrated Popularity had the highest catalog coverage and lowest Gini index on the primary test sample.
- Calibrated Popularity was the only mitigation method whose recall reduction was not statistically significant after correction.
- All three mitigation methods experienced statistically significant reductions in NDCG.
- The main popularity and calibration findings remained consistent across three user samples.
- Recommendation performance varied across niche, moderate and mainstream listeners.

## Statistical Analysis

Paired Wilcoxon signed-rank tests compare each mitigation method with ALS using per-user recall, NDCG, ARP and calibration KL.

Holm correction is applied across the 12 comparisons using a significance threshold of 0.05.

Rank-biserial correlation is reported as an effect size. Differences are calculated as the mitigation method's metric minus the corresponding ALS metric. Zero differences are excluded from the signed-rank effect-size calculation.

| Method | Metric | Adjusted p-value | Rank-biserial |
|---|---|---:|---:|
| Penalty | Recall | 9.341e-4 | -0.2913 |
| Penalty | NDCG | 4.435e-15 | -0.3278 |
| Penalty | ARP | 4.227e-182 | -1.0000 |
| Penalty | KL | 0.09594 | -0.0773 |
| xQuAD | Recall | 1.190e-4 | -0.3271 |
| xQuAD | NDCG | 4.346e-12 | -0.3677 |
| xQuAD | ARP | 1.303e-122 | -1.0000 |
| xQuAD | KL | 9.126e-69 | -0.7500 |
| CP | Recall | 0.09594 | -0.0649 |
| CP | NDCG | 5.517e-4 | -0.1009 |
| CP | ARP | 6.047e-17 | -0.1860 |
| CP | KL | Below numerical precision | -1.0000 |

Complete statistical results, including raw p-values, adjusted p-values, mean differences, median differences and nonzero pair counts, are saved in `results/week10_significance.json`.

A nonsignificant result does not establish statistical equivalence.

## Interactive Application

The Streamlit application, Beyond Popularity, allows users to explore the recommendation methods using exported Last.fm listener profiles and ALS candidates.

The application includes three sections:

- **Recommendation Explorer:** Select a listener, recommendation method and lambda value. Compare recommendations, popularity distributions and individual evaluation metrics.
- **Research Results:** View aggregate experimental results, statistical comparisons and research figures.
- **Experimental Details:** View dataset splits, popularity definitions, listener-group results, robustness results and reproduction instructions.

The application reuses the project's recommendation algorithms and does not retrain the ALS model during interaction.

Individual listener examples illustrate method behavior and should not be interpreted as aggregate experimental results.

## Project Structure

- `src/` — Data loading, model training, popularity definitions, evaluation, re-ranking, validation and statistical reporting.
- `app/demo.py` — Interactive Streamlit application.
- `notebooks/` — Initial dataset exploration and baseline analysis.
- `results/` — Experimental outputs, figures and application profiles.
- `paper/` — Research paper materials.
- `run_experiment.py` — Earlier recommendation comparison.
- `run_group_analysis.py` — Earlier listener-group analysis.
- `run_week10.py` — Final validation and evaluation pipeline.
- `test_cp.py` — Calibrated Popularity tests.
- `test_validation.py` — Dataset split and leakage tests.
- `requirements.txt` — General project dependencies.
- `requirements-lock.txt` — Recorded software environment.

## Setup

The final experiment was conducted using Python 3.12.9 on macOS.

Clone the repository:

    git clone https://github.com/Oluwa-remilekun/music-popularity-bias-recommender.git
    cd music-popularity-bias-recommender

Create and activate a virtual environment:

    python3.12 -m venv .venv
    source .venv/bin/activate

Install the dependencies:

    python -m pip install -r requirements.txt

For the recorded package versions, use:

    python -m pip install -r requirements-lock.txt

The recorded environment may require adjustments on other operating systems or hardware architectures.

## Reproducing the Experiment

Run the final experiment from the repository root:

    python run_week10.py

This performs dataset splitting, ALS training, validation-based lambda selection, final test evaluation, statistical analysis, listener-group analysis, robustness checks and application data export.

Results and figures are saved in the `results/` directory.

The earlier experiments can also be reproduced using:

    python run_experiment.py
    python run_group_analysis.py

These earlier experiments use a different evaluation setup and should not be directly compared with the final validation-based results.

## Running the Application

From the repository root, run:

    python -m streamlit run app/demo.py

Open the local address displayed in the terminal.

The application requires the exported listener profiles and experimental result files. Run the final experiment first if these files are unavailable.

## Testing

Run the existing tests:

    python test_cp.py
    python test_validation.py

Check Python syntax:

    python -m compileall -q src app run_week10.py

The effect-size implementation was also tested using positive, negative, mixed and zero paired differences.

Manual application testing verified lambda-zero consistency, recommendation re-ranking, listener selection, interactive lambda adjustment, popularity distribution charts and experimental result displays.

## Reproducibility Verification

The complete experiment was rerun after code reorganization and the addition of effect-size reporting and application data export.

The following five JSON result files were identical in content to the original experiment outputs:

- `week10_split.json`
- `week10_validation.json`
- `week10_final.json`
- `week10_groups.json`
- `week10_robustness.json`

The statistical results were extended with rank-biserial effect sizes and nonzero pair counts.

This confirms reproducibility within the tested software and hardware environment.

## Limitations

The experiments use historical listening data rather than feedback from real-time users.

The robustness checks use the same trained ALS model with different user samples. They do not measure variation caused by model retraining, and the samples may overlap.

The re-ranking methods are limited to the candidate artists generated by ALS.

Catalog coverage remains low and exposure concentration remains high despite improvements from the mitigation methods.

Popularity is only one aspect of recommendation fairness and does not capture every dimension of listener preference or artist exposure.

The statistical tests compare each mitigation method with ALS rather than directly comparing the mitigation methods with one another.

## Conclusion

The results demonstrate that popularity bias can be reduced while maintaining most of the baseline recommendation accuracy.

Binary xQuAD provides the largest reduction in average recommendation popularity, while Calibrated Popularity provides the strongest improvement in matching recommendations to historical listener preferences.

The choice of mitigation method therefore depends on the objective of the recommendation system.