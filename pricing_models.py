"""Policy-level pricing calculations shared by the research pages."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

MODEL_NAMES = ('GLM', 'Random Forest', 'Gradient Boosting')
UNITS = {'Years': 1, 'Months': 12, 'Days': 365.25}


@dataclass
class PolicyData:
    original: pd.DataFrame
    features: pd.DataFrame
    outcomes: pd.DataFrame
    audit: pd.DataFrame


def prepare_policies(raw, count, cost, exposure, units, predictors, premium='', group='', deduplicate=False):
    mapped = [column for column in (count, cost, exposure, premium, group) if column]
    if len(set(mapped)) != len(mapped):
        raise ValueError('Map each policy field to a different column.')
    predictors = [column for column in predictors if column not in mapped]

    frame = raw.reset_index(drop=True)

    def numeric(column):
        return pd.to_numeric(frame[column], errors='coerce').replace([np.inf, -np.inf], np.nan)

    n, loss, time = numeric(count), numeric(cost), numeric(exposure) / UNITS[units]
    bad_count = n.isna() | n.lt(0) | n.mod(1).ne(0)
    bad_cost = loss.isna() | loss.lt(0) | (n.eq(0) & loss.ne(0))
    bad_exposure = time.isna() | time.le(0)
    duplicate = frame.duplicated()
    bad_group = frame[group].isna() | frame[group].astype('string').str.strip().eq('').fillna(True) if group else pd.Series(False, index=frame.index)
    valid = ~(bad_count | bad_cost | bad_exposure | bad_group | (duplicate & deduplicate))

    outcomes = pd.DataFrame({'Claims': n, 'Claim cost': loss, 'Exposure': time})
    if premium:
        outcomes['Earned premium'] = numeric(premium).where(lambda values: values.ge(0))
    if group:
        outcomes['Group'] = frame[group].astype('string')

    audit = pd.DataFrame({
        'Check': [
            'Uploaded rows', 'Invalid claim count', 'Invalid or inconsistent claim cost',
            'Missing or non-positive exposure', 'Missing policyholder or policy ID',
            'Exact duplicate rows', 'Exact duplicates selected for exclusion',
            'Rows excluded (checks can overlap)', 'Rows retained',
        ],
        'Rows': [
            len(frame), bad_count.sum(), bad_cost.sum(), bad_exposure.sum(), bad_group.sum(),
            duplicate.sum(), (duplicate & deduplicate).sum(), (~valid).sum(), valid.sum(),
        ],
    })
    features = frame.loc[valid, predictors].copy()
    for name in features:
        if pd.api.types.is_numeric_dtype(features[name]):
            features[name] = features[name].astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            features[name] = features[name].astype('string').astype(object).where(features[name].notna(), np.nan)
    return PolicyData(frame.loc[valid].copy(), features, outcomes.loc[valid].copy(), audit)


def portfolio(outcomes):
    claims = outcomes['Claims'].sum()
    exposure = outcomes['Exposure'].sum()
    cost = outcomes['Claim cost'].sum()
    earned = outcomes['Earned premium'].sum() if 'Earned premium' in outcomes and outcomes['Earned premium'].notna().all() else 0
    return {
        'Policy records': len(outcomes), 'Claims': claims, 'Exposure years': exposure,
        'Claim cost (KES)': cost,
        'Claims per exposure year': claims / exposure if exposure else np.nan,
        'Cost per claim (KES)': cost / claims if claims else np.nan,
        'Pure premium (KES/year)': cost / exposure if exposure else np.nan,
        'Loss ratio (%)': 100 * cost / earned if earned else np.nan,
    }


def association_tests(features, outcomes, name):
    from scipy import stats

    series = features[name]
    occurrence = outcomes['Claims'].gt(0)
    paid = outcomes['Claim cost'].gt(0)
    severity = outcomes.loc[paid, 'Claim cost'] / outcomes.loc[paid, 'Claims']
    results = []

    def add(label, result, size, note=''):
        results.append({
            'Test': label, 'Statistic': result.statistic, 'p-value': result.pvalue,
            'Records': size, 'Interpretation note': note,
        })

    if pd.api.types.is_numeric_dtype(series):
        for label, target in [('Spearman · claim occurrence', occurrence.astype(int)), ('Spearman · positive severity', severity)]:
            pairs = pd.concat([series.rename('Predictor'), target.rename('Target')], axis=1, join='inner').dropna()
            if len(pairs) >= 3 and pairs.nunique().min() > 1:
                add(label, stats.spearmanr(pairs.iloc[:, 0], pairs.iloc[:, 1]), len(pairs))
    else:
        table = pd.crosstab(series, occurrence)
        if table.shape[0] >= 2 and table.shape[1] == 2:
            chi = stats.chi2_contingency(table, correction=False)
            if table.shape == (2, 2) and (chi.expected_freq < 5).any():
                add('Fisher exact · claim occurrence', stats.fisher_exact(table), int(table.to_numpy().sum()))
            elif (chi.expected_freq >= 1).all() and (chi.expected_freq < 5).mean() <= .20:
                add('Chi-square · claim occurrence', chi, int(table.to_numpy().sum()))
            else:
                results.append({'Test': 'Chi-square · claim occurrence', 'Records': int(table.to_numpy().sum()),
                                'Interpretation note': 'Sparse contingency table. Combine rare categories before testing.'})
        groups = [values.to_numpy() for _, values in severity.groupby(series) if len(values) >= 5]
        if len(groups) >= 2 and np.unique(np.concatenate(groups)).size > 1:
            add('Kruskal–Wallis · positive severity', stats.kruskal(*groups), sum(map(len, groups)),
                'Groups with at least five positive-cost records.')
    return pd.DataFrame(results)


def _pipeline(features):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = list(features.select_dtypes(include='number').columns)
    categorical = [name for name in features if name not in numeric]
    return ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()), numeric),
        ('category', make_pipeline(
            SimpleImputer(strategy='constant', fill_value='(Missing)'),
            OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=3, max_categories=40),
        ), categorical),
    ], sparse_threshold=1)


@dataclass
class FittedModel:
    rates: object
    severity: object
    transform: object
    payment: object = None

    def predict(self, features):
        x = self.transform.transform(features)
        frequency = np.maximum(self.rates.predict(x), 0)
        severity = np.maximum(self.severity.predict(x), 0)
        if self.payment is not None:
            severity *= self.payment.predict_proba(x)[:, 1]
        return frequency, severity, frequency * severity


def _fit_models(features, outcomes, trees, seed):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import GammaRegressor, LogisticRegression, PoissonRegressor

    paid = outcomes['Claim cost'].gt(0)
    if paid.sum() < 5 or outcomes['Claims'].eq(0).sum() < 5:
        raise ValueError('Each training split needs at least five positive-cost records and five zero-claim records.')
    transform = _pipeline(features)
    x = transform.fit_transform(features)
    frequency = outcomes['Claims'] / outcomes['Exposure']
    claimed = outcomes['Claims'].gt(0)
    models = {}
    for name in MODEL_NAMES:
        payment = None
        severity_rows = claimed
        if name == 'GLM':
            severity_rows = paid
            if claimed.sum() > paid.sum():
                payment = LogisticRegression(max_iter=1000).fit(
                    x[claimed.to_numpy()], paid[claimed], sample_weight=outcomes.loc[claimed, 'Claims'],
                )
            rate_model = PoissonRegressor(alpha=.01, max_iter=1000)
            cost_model = GammaRegressor(alpha=.01, max_iter=1000)
        elif name == 'Random Forest':
            options = dict(n_estimators=trees, max_depth=8, min_samples_leaf=5, max_features=.8, random_state=seed)
            rate_model, cost_model = RandomForestRegressor(**options), RandomForestRegressor(**options)
        else:
            options = dict(n_estimators=trees, max_depth=3, min_samples_leaf=5, learning_rate=.05, subsample=.8, random_state=seed)
            rate_model = GradientBoostingRegressor(loss='squared_error', **options)
            cost_model = GradientBoostingRegressor(loss='squared_error', **options)
        rate_model.fit(x, frequency, sample_weight=outcomes['Exposure'])
        counts = outcomes.loc[severity_rows, 'Claims']
        severity = outcomes.loc[severity_rows, 'Claim cost'] / counts
        cost_model.fit(x[severity_rows.to_numpy()], severity, sample_weight=counts)
        models[name] = FittedModel(rate_model, cost_model, transform, payment)
    return models


@dataclass
class Experiment:
    models: dict
    development: PolicyData
    test: PolicyData
    predictions: pd.DataFrame
    scores: pd.DataFrame
    comparisons: pd.DataFrame
    learning: dict

    @property
    def development_leader(self):
        row = self.scores.loc[self.scores['CV RMSE mean (KES)'].idxmin()]
        return row['Model']


def _slice(data, indices):
    return PolicyData(data.original.iloc[indices], data.features.iloc[indices], data.outcomes.iloc[indices], data.audit)


def _paired_intervals(predictions, actual, groups, seed):
    rng = np.random.default_rng(seed)
    baseline = (predictions['GLM'] - actual) ** 2
    rows = []
    for name in MODEL_NAMES[1:]:
        residual = (predictions[name] - actual) ** 2
        grouped = pd.DataFrame({'baseline': baseline, 'candidate': residual}).groupby(np.asarray(groups))
        sums = grouped.sum().to_numpy()
        counts = grouped.size().to_numpy()
        # Bonferroni-adjusted percentile intervals for the two planned comparisons.
        samples = []
        for _ in range(1000):
            sample = rng.integers(0, len(sums), len(sums))
            means = sums[sample].sum(axis=0) / counts[sample].sum()
            samples.append(np.sqrt(means[0]) - np.sqrt(means[1]))
        lower, upper = np.quantile(samples, [.0125, .9875])
        rows.append({
            'Model': name, 'RMSE improvement (KES)': np.sqrt(baseline.mean()) - np.sqrt(residual.mean()),
            'Lower bound': lower, 'Upper bound': upper,
            'Conclusion': 'Evidence of lower RMSE' if lower > 0 else 'Evidence of higher RMSE' if upper < 0 else 'Difference inconclusive',
        })
    return pd.DataFrame(rows)


def _learning_curves(name, model, training, validation, trees):
    """Measure ensemble size on the first development fold only."""
    stages = np.unique(np.linspace(1, trees, min(12, trees), dtype=int))

    def predictions(estimator, matrix):
        if name == 'Gradient Boosting':
            for stage, values in enumerate(estimator.staged_predict(matrix), 1):
                if stage in stages:
                    yield values
        else:
            estimate = np.zeros(matrix.shape[0])
            for stage, tree in enumerate(estimator.estimators_, 1):
                estimate += tree.predict(matrix)
                if stage in stages:
                    yield estimate / stage

    metrics = {'Ensemble size': stages}
    for label, split in [('Training RMSE', training), ('Validation RMSE', validation)]:
        x = model.transform.transform(split.features)
        exposure = split.outcomes['Exposure'].to_numpy()
        actual = split.outcomes['Claim cost'].to_numpy()
        metrics[label] = [
            np.sqrt(np.mean((np.maximum(rate, 0) * np.maximum(severity, 0) * exposure - actual) ** 2))
            for rate, severity in zip(predictions(model.rates, x), predictions(model.severity, x))
        ]
    return pd.DataFrame(metrics)


def train_experiment(data, test_fraction, folds, trees, seed):
    from sklearn.metrics import mean_absolute_error, mean_tweedie_deviance, r2_score
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split

    if len(data.outcomes) < 50 or data.features.shape[1] == 0:
        raise ValueError('Training needs at least 50 valid records and one pre-pricing predictor.')
    groups = data.outcomes.get('Group')
    indices = np.arange(len(data.outcomes))
    if groups is None:
        development, test = train_test_split(indices, test_size=test_fraction, random_state=seed)
    else:
        if groups.nunique() < 10:
            raise ValueError('A grouped split needs at least ten distinct policy or policyholder IDs.')
        development, test = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed).split(indices, groups=groups))

    dev, heldout = _slice(data, development), _slice(data, test)
    if len(heldout.outcomes) < 10:
        raise ValueError('The selected split produced fewer than ten held-out records.')
    splitter = KFold(folds, shuffle=True, random_state=seed) if groups is None else GroupKFold(folds, shuffle=True, random_state=seed)
    cv = {name: [] for name in MODEL_NAMES}
    learning = {}
    for fit, validation in splitter.split(dev.features, groups=dev.outcomes.get('Group')):
        fold = _slice(dev, fit)
        val = _slice(dev, validation)
        for name, model in _fit_models(fold.features, fold.outcomes, trees, seed).items():
            if name != 'GLM' and name not in learning:
                learning[name] = _learning_curves(name, model, fold, val, trees)
            prediction = model.predict(val.features)[2] * val.outcomes['Exposure'].to_numpy()
            cv[name].append(np.sqrt(np.mean((prediction - val.outcomes['Claim cost']) ** 2)))
    models = _fit_models(dev.features, dev.outcomes, trees, seed)
    actual = heldout.outcomes['Claim cost']
    predictions = pd.DataFrame(index=actual.index)
    rows = []
    for name, model in models.items():
        rate, severity, annual_cost = model.predict(heldout.features)
        exposure = heldout.outcomes['Exposure']
        predicted = predictions[name] = annual_cost * exposure
        paid = actual.gt(0)
        rows.append({
            'Model': name, 'Test RMSE (KES)': np.sqrt(np.mean((predicted - actual) ** 2)),
            'Test MAE (KES)': mean_absolute_error(actual, predicted), 'Test R²': r2_score(actual, predicted),
            'CV RMSE mean (KES)': np.mean(cv[name]), 'CV RMSE SD (KES)': np.std(cv[name], ddof=1),
            'Actual / expected': actual.sum() / predicted.sum() if predicted.sum() else np.nan,
            'Pure premium Tweedie deviance': mean_tweedie_deviance(
                actual / exposure, np.maximum(annual_cost, 1e-8), sample_weight=exposure, power=1.5
            ),
            'Frequency Poisson deviance': mean_tweedie_deviance(
                heldout.outcomes['Claims'] / exposure, np.maximum(rate, 1e-8), sample_weight=exposure, power=1
            ),
            'Positive-cost severity Gamma deviance': mean_tweedie_deviance(
                actual[paid] / heldout.outcomes.loc[paid, 'Claims'], np.maximum(severity[paid], 1e-8),
                sample_weight=heldout.outcomes.loc[paid, 'Claims'], power=2,
            ) if paid.any() else np.nan,
        })
    scores = pd.DataFrame(rows).sort_values('Test RMSE (KES)', kind='stable')
    comparisons = _paired_intervals(predictions, actual, heldout.outcomes.get('Group', heldout.outcomes.index), seed)
    return Experiment(models, dev, heldout, predictions, scores, comparisons, learning)


def risk_bands(experiment, name, bands):
    model = experiment.models[name]
    dev_cost = model.predict(experiment.development.features)[2]
    cost = model.predict(experiment.test.features)[2]
    cuts = np.unique(np.quantile(dev_cost, np.arange(1, bands) / bands))
    cuts = cuts[(cuts > dev_cost.min()) & (cuts < dev_cost.max())]
    outcomes = experiment.test.outcomes.assign(Band=np.searchsorted(cuts, cost, side='left') + 1, Predicted=cost)
    rows = []
    for band, group in outcomes.groupby('Band'):
        row = {
            'Risk band': int(band), 'Policy records': len(group), 'Share (%)': 100 * len(group) / len(outcomes),
            'Lower bound (KES/year)': cuts[band - 2] if band > 1 else 0,
            'Upper bound (KES/year)': cuts[band - 1] if band <= len(cuts) else np.inf,
            'Expected loss (KES/year)': np.average(group['Predicted'], weights=group['Exposure']),
            'Observed loss (KES/year)': group['Claim cost'].sum() / group['Exposure'].sum(),
        }
        if 'Earned premium' in group:
            complete = group['Earned premium'].notna().all()
            row['Earned premium (KES/year)'] = group['Earned premium'].sum() / group['Exposure'].sum() if complete else np.nan
            row['Earned premium less expected loss'] = row['Earned premium (KES/year)'] - row['Expected loss (KES/year)']
        rows.append(row)
    return pd.DataFrame(rows)


def safe_csv(data):
    data = data.copy()

    def safe(value):
        if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
            return "'" + value
        return value

    for name in data.select_dtypes(include=['object', 'string']).columns:
        data[name] = data[name].map(safe)
    data.columns = [safe(name) for name in data.columns]
    return data.to_csv(index=False)
