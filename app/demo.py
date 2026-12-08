"""Interactive comparison of music recommendation methods."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import rerank

RESULTS = ROOT / 'results'
METHODS = {'baseline': 'ALS', 'penalty': 'Popularity Penalty',
           'xquad': 'Binary xQuAD', 'cp': 'Calibrated Popularity'}
TIERS = ['Head', 'Mid', 'Tail']


def load_result(name):
    path = RESULTS / name
    if path.exists():
        with path.open() as file:
            return json.load(file)
    return None


def recommend(profile, method, lam):
    scores = np.asarray(profile['scores'])
    ids = np.arange(len(scores))
    if method == 'baseline' or lam == 0:
        return np.argsort(-scores)[:10]
    if method == 'penalty':
        return rerank.rerank_popularity_penalty(ids, scores, np.asarray(profile['popularity']), lam)
    if method == 'xquad':
        return rerank.rerank_binary_xquad(ids, scores, np.asarray(profile['is_head']), profile['p_tail'], lam)
    return rerank.rerank_calibrated_popularity(ids, scores, np.asarray(profile['bins']), np.asarray(profile['target']), lam)


def distribution(profile, items):
    return np.bincount(np.asarray(profile['bins'])[items], minlength=3) / len(items)


def scores_for(profile, items):
    target = np.asarray(profile['target'])
    smooth = .99 * distribution(profile, items) + .01 * target
    mask = target > 0
    hits = set(profile['test_hits'])
    # The denominator includes held-out artists outside the candidate list.
    recall = sum(i in hits for i in items) / profile['test_size']
    dcg = sum(1 / np.log2(r + 2) for r, i in enumerate(items) if i in hits)
    ideal = sum(1 / np.log2(r + 2) for r in range(min(10, profile['test_size'])))
    return {'Recall@10': recall, 'NDCG@10': dcg / ideal,
            'ARP': float(np.mean(np.asarray(profile['popularity'])[items])),
            'Calibration KL': float(np.sum(target[mask] * np.log(target[mask] / smooth[mask])))}


def artist_table(profile, items):
    return pd.DataFrame({'Rank': range(1, len(items) + 1),
                         'Artist': [profile['artists'][i] for i in items],
                         'Listeners': [int(profile['popularity'][i]) for i in items],
                         'Tier': [TIERS[profile['bins'][i]] for i in items]})


def explorer(data):
    if not data:
        st.info('Run python run_week10.py to generate demo profiles, then refresh this page.')
        return
    group = st.selectbox('Listener group', ['Niche', 'Moderate', 'Mainstream'])
    profiles = {p['label']: p for p in data['profiles'] if p['group'] == group}
    if not profiles:
        st.warning('No profiles available for this group.')
        return
    profile = profiles[st.selectbox('Listener', list(profiles))]
    method = st.selectbox('Recommendation method', list(METHODS), format_func=METHODS.get, index=3)
    lam = st.slider('Lambda', 0.0, 1.0, float(data['selected_lambdas'][method]), .05, key=f'lambda_{method}', disabled=method == 'baseline')
    st.caption(f"Training history: {profile['history_size']} artists | Held-out test artists: {profile['test_size']}. Lambda controls the relevance–bias trade-off.")
    baseline = recommend(profile, 'baseline', 0)
    items = recommend(profile, method, lam)
    left, right = st.columns(2)
    with left:
        st.subheader('ALS baseline')
        st.dataframe(artist_table(profile, baseline), hide_index=True)
    with right:
        st.subheader(METHODS[method])
        st.dataframe(artist_table(profile, items), hide_index=True)
    st.subheader('Popularity distribution')
    chart = pd.DataFrame({'Listening history': profile['target'], 'ALS': distribution(profile, baseline), 'Selected method': distribution(profile, items)}, index=TIERS)
    st.bar_chart(chart, stack=False)
    st.subheader('Individual test metrics')
    st.dataframe(pd.DataFrame({'ALS': scores_for(profile, baseline), 'Selected method': scores_for(profile, items)}).T.style.format('{:.4f}'))
    st.caption('Individual examples illustrate behavior; aggregate results are reported separately.')


def research_results():
    final = load_result('week10_final.json')
    if final:
        st.subheader('Final test-set comparison')
        table = pd.DataFrame(final['results']).T.rename(index=METHODS)
        st.dataframe(table.style.format('{:.5f}'))
        st.caption('Coverage is a fraction of the full catalog. Lower ARP, Gini and KL indicate lower popularity, exposure concentration and calibration error, respectively.')
        st.write('Validation-selected lambda values', final['selected_lambdas'])
    significance = load_result('week10_significance.json')
    if significance:
        st.subheader('Paired statistical tests against ALS')
        stats_table = pd.DataFrame(significance)

        st.dataframe(
            stats_table.style.format({
                'statistic': '{:.1f}',
                'rank_biserial': '{:.4f}',
                'nonzero_pairs': '{:d}',
                'p_value': '{:.3e}',
                'adjusted_p_value': '{:.3e}',
                'mean_difference': '{:.6f}',
                'median_difference': '{:.6f}'
            }),
            hide_index=True
        )
        st.caption('Holm-adjusted p-values below 0.05 are significant. A displayed zero p-value may reflect numerical underflow.')
    for filename in ['fig7_validation.png', 'fig8_final_comparison.png', 'fig9_robustness.png']:
        if (RESULTS / filename).exists():
            st.image(str(RESULTS / filename))


def experimental_details():
    for title, filename in [('Dataset split', 'week10_split.json'), ('Listener groups and artist tiers', 'week10_group_boundaries.json'), ('Group results', 'week10_groups.json'), ('Robustness across user samples', 'week10_robustness.json')]:
        data = load_result(filename)
        if data is not None:
            with st.expander(title):
                st.json(data)
    st.subheader('Reproduce the experiment')
    st.code('python run_week10.py\npython -m streamlit run app/demo.py', language='bash')
    st.write('The application uses exported ALS candidates and training-history distributions. It does not retrain the model or tune parameters on test data.')


def main():
    st.set_page_config(page_title='Beyond Popularity', layout='wide')
    st.title('Beyond Popularity')
    st.write('Comparing methods to reduce popularity bias in music recommendation.')
    a, b, c = st.tabs(['Recommendation Explorer', 'Research Results', 'Experimental Details'])
    with a:
        explorer(load_result('demo_profiles.json'))
    with b:
        research_results()
    with c:
        experimental_details()


if __name__ == '__main__':
    main()
