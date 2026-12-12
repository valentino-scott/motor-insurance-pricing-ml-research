"""Statistical views for validated policy data and held-out predictions."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statistical_charts import Chart, series_chart

COST = 'Claim severity (KES per claim)'


def positive_record_severity(data):
    rows = data.outcomes.loc[data.outcomes['Claims'].gt(0)]
    return (rows['Claim cost'] / rows['Claims']).rename(COST)


def severity_groups(data, feature):
    severity = positive_record_severity(data)
    groups = pd.Series('All claim-bearing records', index=severity.index, name='Risk factor group')
    if feature is not None:
        source = data.features.loc[severity.index, feature]
        if pd.api.types.is_numeric_dtype(source) and source.nunique() > 8:
            source = pd.qcut(source, 5, duplicates='drop')
        elif not pd.api.types.is_numeric_dtype(source):
            common = source.value_counts().head(7).index
            source = source.where(source.isin(common) | source.isna(), 'Other observed categories')
        groups = source.astype('string').fillna('(Missing)').rename('Risk factor group')
    return pd.concat([groups, severity], axis=1)


def severity_distribution(data, feature, kind):
    frame = severity_groups(data, feature)
    if kind == 'violin':
        frame = frame.groupby('Risk factor group', sort=False).filter(
            lambda rows: len(rows) >= 5 and rows[COST].nunique() >= 2
        )
    if frame.empty:
        return None
    medians = frame.groupby('Risk factor group')[COST].median()
    whole = frame[COST]
    q1, q3 = whole.quantile([.25, .75])
    outliers = (whole.lt(q1 - 1.5 * (q3 - q1)) | whole.gt(q3 + 1.5 * (q3 - q1))).sum()
    message = (f'{medians.idxmax()} has the highest displayed median (KES {medians.max():,.0f} per claim). '
               f'{outliers:,} of {len(frame):,} displayed records fall outside the pooled 1.5×IQR fences.')
    if kind == 'violin':
        message += ' Density is shown for groups with at least five records and variation.'
    return Chart('Claim severity ' + ('by risk factor' if feature else 'across the portfolio'),
                 frame, 'Risk factor group', COST, message, kind)


def severity_density(data):
    values = positive_record_severity(data).to_numpy()
    if len(values) < 5 or np.unique(values).size < 2:
        return None
    try:
        kde = stats.gaussian_kde(values)
    except (np.linalg.LinAlgError, ValueError):
        return None
    x = np.linspace(0, max(values.max(), 1), 160)
    density = kde(x) + kde(-x)
    frame = pd.DataFrame({COST: x, 'Estimated density': density})
    mode = x[density.argmax()]
    note = f'The boundary-adjusted density peaks near KES {mode:,.0f} per claim across {len(values):,} claim-bearing records. Median severity is KES {np.median(values):,.0f}.'
    return series_chart('Claim severity density', frame, COST, 'Estimated density (per KES)', note, 'area')


def correlations(data, method):
    numeric = data.features.select_dtypes(include='number').add_prefix('Factor · ')
    outcomes = data.outcomes[['Claims', 'Claim cost', 'Exposure']]
    combined = pd.concat([outcomes, numeric], axis=1)
    combined = combined.loc[:, combined.nunique().gt(1)].iloc[:, :10]
    if combined.shape[1] < 2:
        return None
    matrix = combined.corr(method=method, min_periods=5)
    pairs = matrix.where(np.tril(np.ones(matrix.shape, dtype=bool), k=-1)).stack()
    if pairs.empty:
        return None
    a, b = pairs.abs().idxmax()
    count = combined.notna().astype(int).T @ combined.notna().astype(int)
    long = matrix.rename_axis(index='Variable', columns='Compared variable').stack().rename('Correlation').reset_index()
    long['Paired records'] = [int(count.loc[left, right]) for left, right in zip(long.Variable, long['Compared variable'])]
    note = (f'The strongest displayed off-diagonal {method.title()} association is {a} with {b} '
            f'({matrix.loc[a, b]:+.3f}; {count.loc[a, b]:,} paired records). Correlation is descriptive.')
    return Chart(f'{method.title()} correlation matrix', matrix.rename_axis('Variable').reset_index(),
                 '', '', note, 'heatmap', export_data=long, options={'counts': count.to_numpy()})


def scatter_analysis(x, y, x_label, y_label, title, *, identity=False, residual=False):
    frame = pd.DataFrame({'x': np.asarray(x), 'y': np.asarray(y)}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2:
        return None
    fit = stats.linregress(frame.x, frame.y) if len(frame) >= 3 and frame.x.nunique() > 1 and frame.y.nunique() > 1 else None
    note = f'{len(frame):,} records have both values.'
    reference = 'Perfect agreement' if identity else 'Zero residual' if residual else None
    if identity:
        errors = frame.y - frame.x
        bias = errors.mean()
        note += f' Mean observed less predicted cost was {bias:+,.0f} KES. MAE was KES {errors.abs().mean():,.0f}.'
    elif residual:
        note += f' Mean residual was {frame.y.mean():+,.0f} KES and median absolute residual was KES {frame.y.abs().median():,.0f}.'
    elif fit is not None:
        note += f' The fitted slope is {fit.slope:+,.3g} outcome units per predictor unit (R² {fit.rvalue**2:.3f}).'
    frame = frame.sort_values('x', kind='stable')
    if len(frame) > 2500:
        frame = frame.iloc[np.linspace(0, len(frame) - 1, 2500, dtype=int)]
        note += ' The chart displays 2,500 evenly spaced points from the ordered observations.'
    observed = f'Observed {y_label.lower()}' if not residual and not identity else y_label
    plotted = pd.DataFrame({x_label: frame.x.to_numpy(), observed: frame.y.to_numpy()})
    series = [observed]
    if fit is not None:
        plotted['Linear fit'] = fit.intercept + fit.slope * plotted[x_label]
        series.append('Linear fit')
    if reference:
        plotted[reference] = plotted[x_label] if identity else np.zeros(len(plotted))
        series.append(reference)
    return series_chart(title, plotted, x_label, y_label, note, 'scatter', series,
                        reference=reference)


def residual_qq(values, name):
    values = np.asarray(values)
    if len(values) < 5 or np.std(values) == 0:
        return None
    (theoretical, observed), (slope, intercept, r) = stats.probplot(values, dist='norm')
    frame = pd.DataFrame({'Theoretical normal quantile': theoretical,
                          'Ordered residual (KES)': observed, 'Normal reference': intercept + slope * theoretical})
    note = (f'The normal probability-plot correlation for {name} is {r:.3f} across {len(values):,} residuals. '
            'Tail departures indicate a mismatch with a normal residual shape.')
    if len(frame) > 2500:
        frame = frame.iloc[np.linspace(0, len(frame) - 1, 2500, dtype=int)]
        note += ' The chart displays 2,500 quantiles.'
    return series_chart(f'{name} held-out residual Q-Q plot', frame, frame.columns[0], frame.columns[1],
                        note, 'scatter', reference='Normal reference')


def coefficient_intervals(experiment):
    """Separate inferential Poisson fit on development records."""
    from scipy import linalg, sparse
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

    data = experiment.development
    transform = experiment.models['GLM'].transform
    x = transform.transform(data.features)
    n, width = x.shape
    if width > 60 or width == 0 or n < 50:
        return None
    matrix = x.toarray() if sparse.issparse(x) else np.asarray(x)
    centered = matrix - matrix.mean(axis=0)
    _, r, order = linalg.qr(centered, mode='economic', pivoting=True)
    rank = np.linalg.matrix_rank(r)
    if not rank or n < max(50, 5 * (rank + 1)) or data.outcomes['Claims'].gt(0).sum() < 5 * (rank + 1):
        return None
    keep = np.sort(order[:rank])
    design = sm.add_constant(matrix[:, keep], has_constant='add')
    groups = data.outcomes.get('Group')
    if groups is not None and groups.nunique() < 10:
        return None
    settings = dict(cov_type='cluster', cov_kwds={'groups': groups.to_numpy()}) if groups is not None else dict(cov_type='HC0')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', PerfectSeparationWarning)
            fit = sm.GLM(data.outcomes['Claims'], design, family=sm.families.Poisson(),
                         offset=np.log(data.outcomes['Exposure'])).fit(**settings)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, PerfectSeparationError, PerfectSeparationWarning):
        return None
    if not fit.converged:
        return None
    bounds = np.asarray(fit.conf_int())
    estimates = pd.DataFrame({
        'Term': transform.get_feature_names_out()[keep],
        'Coefficient': np.asarray(fit.params)[1:],
        'Lower 95%': bounds[1:, 0], 'Upper 95%': bounds[1:, 1],
    })
    estimates = estimates.replace([np.inf, -np.inf], np.nan).dropna()
    return estimates.loc[estimates['Lower 95%'].le(estimates.Coefficient) & estimates['Upper 95%'].ge(estimates.Coefficient)]


def occurrence_probabilities(experiment):
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression

    base = experiment.models['GLM'].transform

    def design(data):
        x = base.transform(data.features)
        duration = np.log(data.outcomes[['Exposure']].to_numpy())
        return sparse.hstack([x, duration], format='csr') if sparse.issparse(x) else np.column_stack([x, duration])

    training, test = experiment.development, experiment.test
    actual = test.outcomes['Claims'].gt(0).astype(int)
    if actual.nunique() < 2:
        return None
    model = LogisticRegression(max_iter=1000)
    model.fit(design(training), training.outcomes['Claims'].gt(0))
    return pd.DataFrame({'Occurred': actual.to_numpy(), 'Probability': model.predict_proba(design(test))[:, 1]})


def occurrence_diagnostic(data, kind):
    from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

    actual, score = data.Occurred.to_numpy(), data.Probability.to_numpy()
    prevalence = actual.mean()
    if kind == 'roc':
        fpr, recall, threshold = roc_curve(actual, score, drop_intermediate=False)
        frame = pd.DataFrame({'False positive rate': fpr, 'True positive rate': recall, 'No discrimination': fpr,
                              'Threshold': np.where(np.isfinite(threshold), threshold, np.nan)})
        note = f'Held-out ROC AUC is {roc_auc_score(actual, score):.3f} over {len(actual):,} policy records.'
        return series_chart('Claim occurrence ROC curve', frame, 'False positive rate', 'True positive rate',
                            note, 'step', ['True positive rate', 'No discrimination'], reference='No discrimination', percentage_x=True, percentage_y=True)
    if kind == 'pr':
        precision, recall, threshold = precision_recall_curve(actual, score)
        frame = pd.DataFrame({'Recall': recall, 'Precision': precision, 'Prevalence': prevalence,
                              'Threshold': np.r_[threshold, np.nan]}).iloc[::-1]
        note = f'Average precision is {average_precision_score(actual, score):.3f}, compared with observed occurrence of {prevalence:.1%}.'
        return series_chart('Claim occurrence precision–recall', frame, 'Recall', 'Precision',
                            note, 'step', ['Precision', 'Prevalence'], reference='Prevalence', percentage_x=True, percentage_y=True)
    if kind == 'calibration':
        grouped = data.assign(Bin=np.minimum(np.floor(score * 10), 9).astype(int)).groupby('Bin')
        frame = grouped.agg(**{'Mean predicted probability': ('Probability', 'mean'),
                              'Observed occurrence rate': ('Occurred', 'mean'), 'Records': ('Occurred', 'size')}).reset_index()
        frame['Perfect calibration'] = frame['Mean predicted probability']
        note = (f'The held-out Brier score is {brier_score_loss(actual, score):.3f}; mean predicted occurrence '
                f'was {score.mean():.1%} and observed occurrence was {prevalence:.1%}.')
        return series_chart('Claim occurrence probability calibration', frame, 'Mean predicted probability',
                            'Observed occurrence rate', note, 'line', ['Observed occurrence rate', 'Perfect calibration'],
                            reference='Perfect calibration', percentage_x=True, percentage_y=True)

    ranked = data.groupby('Probability', sort=True).Occurred.agg(['sum', 'size']).iloc[::-1]
    share = ranked['size'].cumsum() / len(actual)
    gains = ranked['sum'].cumsum() / actual.sum()
    top = int(np.searchsorted(share.to_numpy(), .20))
    note = f'The highest-scoring {share.iloc[top]:.1%} of held-out records contain {gains.iloc[top]:.1%} of records with a claim.'
    if kind == 'gains':
        frame = pd.DataFrame({'Share of records reviewed': np.r_[0, share], 'Share of claim records found': np.r_[0, gains],
                              'Random ranking': np.r_[0, share]})
        return series_chart('Cumulative gains for claim occurrence', frame, 'Share of records reviewed',
                            'Share of claim records found', note, 'line', reference='Random ranking', percentage_x=True, percentage_y=True)
    frame = pd.DataFrame({'Share of records reviewed': share, 'Cumulative lift': gains / share, 'Random ranking': 1}).reset_index(drop=True)
    return series_chart('Cumulative lift for claim occurrence', frame, 'Share of records reviewed', 'Lift (×)',
                        note + f' This is {gains.iloc[top] / share.iloc[top]:.2f}× random ranking.', 'line',
                        reference='Random ranking', percentage_x=True)
