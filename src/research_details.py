"""Additional reporting and demo exports for the final experiment."""
import numpy as np
from scipy.stats import rankdata


def paired_effect_size(differences):
    """Signed rank-biserial correlation, excluding zero differences."""
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    ranks = rankdata(np.abs(d))
    return float(np.sum(np.sign(d) * ranks) / ranks.sum())


def grouping_details(data):
    train, pop, groups = data['train'], data['pop'], data['groups']
    counts = np.diff(train.indptr)
    totals = np.asarray((train > 0) @ pop).ravel()
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    output = {'rule': 'argsort(argsort(mean_popularity)); group = rank * 3 // n_users',
              'population': int(len(groups)), 'empty_profiles': int(np.sum(counts == 0)),
              'ties': 'NumPy default argsort ordering; equal scores can span groups', 'groups': {}}
    for g, name in enumerate(['Niche', 'Moderate', 'Mainstream']):
        values = means[groups == g]
        output['groups'][name] = {'users': int(len(values)), 'minimum': float(values.min()), 'maximum': float(values.max())}
    for b, name in enumerate(['Head', 'Mid', 'Tail']):
        values = pop[data['bins'] == b]
        output[name] = {'artists': int(len(values)), 'minimum_listeners': float(values.min()), 'maximum_listeners': float(values.max()), 'interaction_share': float(values.sum()/pop.sum())}
    return output


def demo_profiles(data, selected):
    """Export candidate-local artist IDs and anonymous evaluation profiles."""
    profiles = []
    rng = np.random.default_rng(42)
    for g, name in enumerate(['Niche', 'Moderate', 'Mainstream']):
        eligible = sorted(int(u) for u in data['sample'] if data['groups'][u] == g)
        chosen = rng.choice(eligible, size=min(10, len(eligible)), replace=False)
        for number, u in enumerate(chosen, 1):
            u = int(u)
            ids, scores = data['candidates'][u]
            ids = np.asarray(ids, dtype=int)
            history = data['train'][u].indices
            heldout = set(data['test_dict'][u])
            profiles.append({'label': f'{name} {number}', 'group': name,
                'artists': [str(data['artists'][i]) for i in ids],
                'scores': np.asarray(scores, dtype=float).tolist(),
                'popularity': data['pop'][ids].tolist(), 'bins': data['bins'][ids].tolist(),
                'is_head': data['is_head'][ids].tolist(),
                'target': data['targets'][u].tolist(),
                'p_tail': float(np.mean(~data['is_head'][history])),
                'history_size': int(len(history)), 'test_size': len(heldout),
                'test_hits': [j for j, i in enumerate(ids) if i in heldout]})
    return {'selected_lambdas': selected, 'profiles': profiles, 'profile_seed': 42}
