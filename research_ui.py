"""Shiny views and session state for the policy-level research workflow."""

from asyncio import to_thread

import numpy as np
import pandas as pd
from shiny import reactive, render, ui

from data_cleaning import cleaning_page
from pricing_models import (
    MODEL_NAMES, UNITS, association_tests, portfolio, prepare_policies, risk_bands,
    train_experiment, safe_csv,
)

from research_charts import (
    coefficient_intervals, correlations, occurrence_diagnostic, occurrence_probabilities,
    positive_record_severity, residual_qq, scatter_analysis, severity_density, severity_distribution,
)
from statistical_charts import Chart, donut, histogram, horizontal_chart, panel, series_chart

POLICY_PAGES = (
    'Data management', 'Exploratory data analysis', 'Statistical tests', 'Frequency and severity',
    'GLM analysis', 'Random Forest', 'Gradient Boosting', 'Model comparison', 'Risk classification',
    'Premium simulator', 'Sensitivity analysis', 'Research findings', 'Data cleaning',
)
MODEL_PAGES = dict(zip(POLICY_PAGES[4:7], MODEL_NAMES))
MODEL_OUTPUTS = {'GLM': 'glm', 'Random Forest': 'forest', 'Gradient Boosting': 'boost'}

KNOWN_POLICY_FIELDS = {
    'policy_count': 'Claims_Frequency', 'policy_cost': 'Total_Claim_Amount_KES',
    'policy_exposure': 'Policy_Term_Months', 'policy_units': 'Months', 'policy_group': 'Policy_ID',
}
KNOWN_PREDICTORS = (
    'Customer_Age', 'Region', 'Vehicle_Type', 'Vehicle_Age', 'Vehicle_Value_KES',
    'Vehicle_Engine_Capacity', 'Use_Purpose', 'Previous_Claims_Count', 'Driver_Experience_Years',
    'Third_Party_Only',
)
MODEL_WORKFLOW_PAGES = frozenset((*MODEL_PAGES, 'Model comparison', 'Risk classification',
                                  'Premium simulator', 'Sensitivity analysis', 'Research findings'))



def table(title, name):
    return ui.card(
        ui.card_header(title),
        ui.div(ui.output_data_frame(name), class_='table-scroll'),
    )


def notice(name):
    return ui.output_text(name)


def research_navigation():
    return (
        ui.nav_menu(
            'Policy data',
            ui.nav_panel(
                'Data management',
                ui.h2('Data management'),
                ui.p('Upload an anonymized tabular file in the sidebar. For policy analysis, map the claim count, total claim cost and policy exposure before analysing or training.', class_='note'),
                ui.output_ui('mapping'),
                notice('policy_status'),
                ui.output_ui('data_audit'),
                ui.output_ui('upload_details'),
            ),
            cleaning_page(),
            ui.nav_panel(
                'Exploratory data analysis',
                ui.h2('Exploratory data analysis'),
                notice('policy_status_eda'),
                ui.output_ui('eda_sections'),
            ),
            ui.nav_panel(
                'Statistical tests',
                ui.h2('Statistical tests'),
                notice('policy_status_tests'),
                ui.output_ui('test_sections'),
            ),
            ui.nav_panel(
                'Frequency and severity',
                ui.h2('Frequency and severity'),
                notice('policy_status_frequency'),
                ui.output_ui('frequency_sections'),
            ),
        ),
        ui.nav_menu(
            'Model development',
            *(
                ui.nav_panel(
                    page, ui.h2(page), notice(f'{MODEL_OUTPUTS[name]}_status'),
                    ui.output_ui(f'{MODEL_OUTPUTS[name]}_sections'),
                )
                for page, name in MODEL_PAGES.items()
            ),
            ui.nav_panel('Model comparison', ui.h2('Model comparison'), ui.output_ui('fit_controls'), notice('comparison_status'), ui.output_ui('comparison_sections')),
        ),
        ui.nav_menu(
            'Pricing and risk',
            ui.nav_panel('Risk classification', ui.h2('Risk classification'), notice('risk_status'), ui.output_ui('risk_sections')),
            ui.nav_panel('Premium simulator', ui.h2('Premium simulator'), notice('premium_status'), ui.output_ui('profile_controls'), ui.output_ui('premium_sections')),
            ui.nav_panel('Sensitivity analysis', ui.h2('Sensitivity analysis'), notice('sensitivity_status'), ui.output_ui('sensitivity_sections')),
        ),
        ui.nav_panel('Research findings', ui.h2('Research findings'), notice('findings_status'), ui.output_ui('findings_sections')),
    )


def policy_sidebar():
    return ui.TagList(
        ui.output_ui('policy_context'),
        ui.div(ui.output_ui('policy_controls'), id='risk-factor-filter'),
        ui.div(
            ui.input_select('research_model', 'Model', {
                'best': 'Lowest development CV RMSE', **{name: name for name in MODEL_NAMES},
            }),
            id='pricing-model-filter',
        ),
    )


def register_research(input, output, uploaded, chart_output):
    def bind_output(name, renderer, function):
        function.__name__ = name
        output(id=name)(renderer(function))

    def value(name, default=None):
        return input[name]() if name in input else default

    @reactive.calc
    def raw():
        return uploaded()[0]

    @reactive.calc
    def defaults():
        data = raw()
        required = ('policy_count', 'policy_cost', 'policy_exposure')
        if data is None or any(KNOWN_POLICY_FIELDS[field] not in data for field in required):
            return {}
        options = {key: column for key, column in KNOWN_POLICY_FIELDS.items()
                   if key == 'policy_units' or column in data}
        options['policy_predictors'] = [name for name in KNOWN_PREDICTORS if name in data]
        return options

    def mapped_value(name, fallback=None):
        return value(name, defaults().get(name, fallback))

    @render.ui
    def mapping():
        data = raw()
        if data is None:
            return
        columns = {'': 'Select a column', **{name: name for name in data}}
        optional = {**columns, '': 'None'}
        return ui.card(
            ui.card_header('Policy data mapping'),
            ui.div(
                ui.input_select('policy_count', 'Claim count', columns, selected=defaults().get('policy_count')),
                ui.input_select('policy_cost', 'Total claim cost (KES)', columns, selected=defaults().get('policy_cost')),
                ui.input_select('policy_exposure', 'Policy exposure', columns, selected=defaults().get('policy_exposure')),
                ui.input_select('policy_units', 'Exposure units', list(UNITS), selected=defaults().get('policy_units')),
                ui.input_select('policy_earned', 'Earned premium (KES)', optional),
                ui.input_select('policy_group', 'Policyholder or policy ID', optional, selected=defaults().get('policy_group')),
                class_='research-form',
            ),
            ui.input_selectize('policy_predictors', 'Pre-pricing predictors', list(data), multiple=True, selected=defaults().get('policy_predictors')),
            ui.input_text('policy_source', 'Dataset provenance', placeholder='Source, market and observation period'),
            ui.input_checkbox('policy_duplicates', 'Exclude exact duplicate records', False),
            ui.p(
                'Use one record per policy exposure period. Select variables available before pricing. '
                'Exclude identifiers, current premiums, current claims and post-claim information from predictors.',
                class_='note mb-0',
            ),
        )

    cached_mapping = None

    @reactive.calc
    def preparation():
        nonlocal cached_mapping
        data = raw()
        if data is None:
            return None, 'Upload an anonymized policy-level dataset to begin.'
        targets = [mapped_value(name) for name in ('policy_count', 'policy_cost', 'policy_exposure')]
        if any(not name or name not in data for name in targets):
            return None, 'Map claim count, total claim cost and exposure on Data management.'
        predictors = [name for name in mapped_value('policy_predictors', ()) or () if name in data]
        cost, group = (mapped_value(name) or '' for name in ('policy_earned', 'policy_group'))
        units = mapped_value('policy_units', 'Years')
        earned = cost if cost in data else ''
        identifier = group if group in data else ''
        deduplicate = bool(value('policy_duplicates'))
        config = (*targets, units, tuple(predictors), earned, identifier, deduplicate)
        if cached_mapping is not None and cached_mapping[0] is data and cached_mapping[1] == config:
            return cached_mapping[2]
        try:
            mapped = prepare_policies(data, *targets, units, predictors, earned, identifier, deduplicate)
        except ValueError as error:
            return None, str(error)
        result = mapped, f'{len(mapped.outcomes):,} of {len(data):,} records meet the policy checks.'
        cached_mapping = data, config, result
        return result

    def policy():
        data, _ = preparation()
        return data if data is not None and not data.outcomes.empty else None

    def source_label():
        entered = (value('policy_source') or '').strip()
        if uploaded()[1].startswith('Bundled policy dataset'):
            return entered or 'Synthetic policy example · francismbolu / Kaggle'
        return entered or 'Source and market unverified'

    for name in ('policy_status', 'policy_status_eda', 'policy_status_frequency', 'policy_status_tests'):
        bind_output(name, render.text, lambda: preparation()[1])

    @render.ui
    def policy_context():
        page = input.pages()
        if page not in POLICY_PAGES[1:] or page == 'Data cleaning':
            return
        data, message = preparation()
        if data is None or data.outcomes.empty:
            return ui.TagList(
                ui.p(message, class_='note'),
                ui.input_action_link('open_policy_mapping', 'Open Data management'),
            )
        return ui.TagList(
            ui.p(f'{len(data.outcomes):,} validated policy records', class_='note mb-1'),
            ui.p(source_label(), class_='note'),
            ui.input_action_button('fit_from_sidebar', 'Train pricing models') if page in MODEL_WORKFLOW_PAGES else None,
        )

    @reactive.effect
    @reactive.event(input.open_policy_mapping)
    def open_policy_mapping():
        ui.update_navs('pages', selected='Data management')

    @render.ui
    def policy_controls():
        data = policy()
        if data is not None:
            return ui.input_select(
                'analysis_feature', 'Risk factor',
                list(data.features) or {'': 'Select predictors in Data management'},
            )

    @render.ui
    def data_audit():
        if raw() is None:
            return
        elements = [table('Uploaded column profile', 'column_audit')]
        if preparation()[0] is not None:
            elements += [
                table('Policy validation', 'policy_audit'),
                ui.download_button('cleaned_policies', 'Download validated records'),
                ui.download_button('policy_audit_csv', 'Download validation audit'),
            ]
        return ui.TagList(*elements)

    @render.data_frame
    def column_audit():
        data = raw()
        numeric = data.select_dtypes(include='number').replace([np.inf, -np.inf], np.nan)
        q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
        spread = q3 - q1
        outside = (numeric.lt(q1 - 1.5 * spread) | numeric.gt(q3 + 1.5 * spread)).sum()
        return render.DataGrid(pd.DataFrame({
            'Column': data.columns, 'Type': data.dtypes.astype(str).to_numpy(),
            'Missing': data.isna().sum().to_numpy(), 'Unique values': data.nunique().to_numpy(),
            'IQR flags': outside.reindex(data.columns).to_numpy(),
        }), filters=True, height='310px')

    @render.data_frame
    def policy_audit():
        return render.DataGrid(preparation()[0].audit)

    @render.download(filename='validated_motor_policies.csv')
    def cleaned_policies():
        data, _ = preparation()
        if data is not None:
            yield safe_csv(data.original)

    @render.download(filename='motor_policy_audit.csv')
    def policy_audit_csv():
        data, _ = preparation()
        if data is not None:
            yield safe_csv(data.audit)

    def feature(data):
        current = value('analysis_feature')
        return current if current in data.features else next(iter(data.features), None)

    def chart_panel(producer, title, height='340px'):
        return panel(title, producer.__name__, height=height) if producer() is not None else None

    @render.ui
    def eda_sections():
        data = policy()
        if data is None:
            return
        return ui.TagList(
            table('Portfolio measures', 'eda_portfolio'),
            ui.div(
                chart_panel(eda_occurrence, 'Claim occurrence'),
                chart_panel(eda_cost, 'Policy-level claim cost distribution'),
                class_='chart-grid',
            ),
            table('Descriptive statistics', 'eda_descriptive'),
            chart_panel(eda_factor, 'Annual claim frequency by risk factor'),
            chart_panel(eda_scatter, 'Risk factor and observed claim severity'),
            ui.div(
                chart_panel(eda_pearson, 'Pearson correlation heatmap', '395px'),
                chart_panel(eda_spearman, 'Spearman correlation heatmap', '395px'),
                class_='chart-grid',
            ),
        )

    def portfolio_grid():
        measures = pd.Series(portfolio(policy().outcomes), name='Value')
        return render.DataGrid(measures.round(4).rename_axis('Measure').reset_index())

    @render.data_frame
    def eda_portfolio():
        return portfolio_grid()

    @render.data_frame
    def eda_descriptive():
        data = policy()
        numeric = pd.concat([data.outcomes.drop(columns='Group', errors='ignore'), data.features.select_dtypes(include='number')], axis=1)
        summary = numeric.describe().T.assign(
            Variance=numeric.var().to_numpy(), Skewness=numeric.skew().to_numpy(), Kurtosis=numeric.kurt().to_numpy(),
        )
        return render.DataGrid(summary.round(4).rename_axis('Measure').reset_index(), height='340px')

    @chart_output
    def eda_cost():
        return histogram(policy().outcomes['Claim cost'], 'Policy-level claim cost distribution', 'Total claim cost (KES)', 'Policy records')

    @chart_output
    def eda_occurrence():
        occurred = policy().outcomes['Claims'].gt(0)
        data = pd.DataFrame({'Claim outcome': ['At least one claim', 'No claim'],
                             'Policy records': [int(occurred.sum()), int((~occurred).sum())]})
        chart = donut('Claim occurrence by policy record', data, 'Claim outcome', 'Policy records')
        chart.interpretation = f'{occurred.sum():,} of {len(occurred):,} policy records ({occurred.mean():.1%}) had at least one claim.'
        chart.export_data = data.assign(**{'Share (%)': 100 * data['Policy records'] / len(occurred)})
        return chart

    @chart_output
    def eda_scatter():
        data = policy()
        column = feature(data)
        if column is None or not pd.api.types.is_numeric_dtype(data.features[column]) or data.features[column].nunique() < 2:
            return
        severity = positive_record_severity(data)
        return scatter_analysis(data.features.loc[severity.index, column], severity, column, 'Severity (KES per claim)',
                                f'{column} and observed claim severity')

    @chart_output
    def eda_pearson():
        return correlations(policy(), 'pearson')

    @chart_output
    def eda_spearman():
        return correlations(policy(), 'spearman')

    def observed_groups(data, name):
        outcomes = data.outcomes
        series = data.features[name]
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 8:
            series = pd.qcut(series, 5, duplicates='drop')
        labels = series.astype('string').fillna('(Missing)')
        groups = outcomes.groupby(labels)
        return pd.DataFrame([
            {'Risk factor group': group, **portfolio(rows)} for group, rows in groups
        ]).sort_values('Policy records', ascending=False)

    @chart_output
    def eda_factor():
        data = policy()
        name = feature(data)
        if name is None:
            return
        frame = observed_groups(data, name).head(12).sort_values('Claims per exposure year', ascending=False)
        lead = frame.iloc[0]
        note = (f'{lead["Risk factor group"]} had the highest displayed frequency at '
                f'{lead["Claims per exposure year"]:.3f} claims per exposure year from {lead["Exposure years"]:,.2f} exposure years. '
                'Shows up to 12 groups with the most records.')
        return horizontal_chart(f'Annual claim frequency by {name}', frame, 'Risk factor group', 'Claims per exposure year', note)

    @render.ui
    def test_sections():
        data = policy()
        if data is None:
            return
        if feature(data) is None:
            return ui.p('Select a pre-pricing predictor on Data management.')
        return ui.TagList(
            ui.p(f'Risk factor in scope is {feature(data)}. Exploratory tests use a nominal 5% significance level. Inference assumes independent records.', class_='note'),
            ui.p('If records repeat within a policy or policyholder, interpret these tests descriptively.', class_='note')
            if 'Group' in data.outcomes else None,
            table('Association with claim occurrence and positive-cost severity', 'test_results'),
        )

    @render.data_frame
    def test_results():
        data = policy()
        summary = association_tests(data.features, data.outcomes, feature(data))
        if summary.empty:
            summary = pd.DataFrame({'Result': ['Insufficient non-missing variation or group sizes to run a test.']})
        elif 'p-value' in summary:
            summary['Decision at 5%'] = summary['p-value'].map(
                lambda p: 'Reject H₀' if p < .05 else 'Fail to reject H₀' if pd.notna(p) else 'Test unavailable'
            )
            summary['p-value'] = summary['p-value'].map(lambda p: f'{p:.4g}' if pd.notna(p) else '')
        return render.DataGrid(summary)

    @render.ui
    def frequency_sections():
        data = policy()
        if data is None:
            return
        return ui.TagList(
            ui.p('Frequency is claim count divided by exposure years. Severity is total claim cost divided by claim count. Their product gives observed pure premium per exposure year.', class_='note'),
            table('Exposure-adjusted portfolio measures', 'freq_portfolio'),
            ui.div(
                panel('Distribution of claim counts', 'frequency_plot'),
                chart_panel(severity_kde, 'Claim severity density'),
                class_='chart-grid',
            ),
            chart_panel(severity_box, 'Claim severity box plot'),
            chart_panel(severity_violin, 'Claim severity violin plot'),
            table(f'Exposure-adjusted measures by {feature(data)}', 'freq_groups') if feature(data) else None,
        )

    @render.data_frame
    def freq_portfolio():
        return portfolio_grid()

    @render.data_frame
    def freq_groups():
        data = policy()
        return render.DataGrid(observed_groups(data, feature(data)).round(4), filters=True, height='330px')

    @chart_output
    def frequency_plot():
        counts = policy().outcomes['Claims'].value_counts().sort_index()
        labels = [str(int(count)) for count in counts.loc[:9].index]
        values = counts.loc[:9].to_list()
        if (counts.index > 9).any():
            labels.append('10+')
            values.append(counts.loc[counts.index > 9].sum())
        frame = pd.DataFrame({'Claims per policy record': labels, 'Policy records': values})
        zero = counts.get(0, 0)
        note = f'{zero:,} of {counts.sum():,} records ({zero / counts.sum():.1%}) had zero claims. Counts of ten or more are pooled.'
        return series_chart('Distribution of claim counts', frame, frame.columns[0], frame.columns[1], note, 'bar')

    @chart_output
    def severity_kde():
        return severity_density(policy())

    @chart_output
    def severity_box():
        data = policy()
        return severity_distribution(data, feature(data), 'box')

    @chart_output
    def severity_violin():
        data = policy()
        return severity_distribution(data, feature(data), 'violin')

    @render.ui
    def fit_controls():
        return ui.card(
            ui.card_header('Train and validate models'),
            ui.div(
                ui.input_numeric('test_percent', 'Held-out test share (%)', 20, min=15, max=40, step=5),
                ui.input_numeric('cv_folds', 'Development CV folds', 3, min=2, max=5, step=1),
                ui.input_numeric('tree_count', 'Trees or boosting stages', 80, min=20, max=300, step=10),
                ui.input_numeric('model_seed', 'Random seed', 42, min=0, max=999999, step=1),
                class_='research-form',
            ),
            ui.input_action_button('fit_models', 'Train GLM, Random Forest and Gradient Boosting'),
            ui.p('All models use the same held-out policies and development folds. Group splits are used when an ID is mapped.', class_='note mb-0'),
        )

    training_error = reactive.Value('')

    @reactive.extended_task
    async def train_in_background(data, share, folds, trees, seed):
        try:
            experiment = await to_thread(train_experiment, data, share / 100, folds, trees, seed)
        except (ValueError, FloatingPointError) as error:
            return data, None, str(error)
        return data, experiment, (
            f'{len(experiment.development.outcomes):,} development records · '
            f'{len(experiment.test.outcomes):,} held-out records · {folds} development folds'
        )

    def start_training():
        if train_in_background.status() == 'running':
            return
        data = policy()
        try:
            if data is None:
                raise ValueError('Map and validate a policy-level dataset before training.')
            settings = {'test_percent': 20, 'cv_folds': 3, 'tree_count': 80, 'model_seed': 42}
            share, folds, trees, seed = (float(value(name, default) or 0) for name, default in settings.items())
            if not (15 <= share <= 40 and folds in range(2, 6) and trees in range(20, 301) and seed in range(1000000)):
                raise ValueError('Enter a test share of 15–40%, 2–5 folds, 20–300 trees and a valid integer seed.')
        except ValueError as error:
            training_error.set(str(error))
            return
        training_error.set('')
        train_in_background(data, share, int(folds), int(trees), int(seed))

    @reactive.effect
    @reactive.event(lambda: value('fit_models'), lambda: value('fit_from_sidebar'))
    def train_on_request():
        start_training()

    auto_trained_file = reactive.Value(None)

    @reactive.effect
    def train_recognized_file():
        if input.pages() not in MODEL_WORKFLOW_PAGES or not defaults().get('policy_predictors') or policy() is None:
            return
        data = raw()
        if auto_trained_file() is data or train_in_background.status() == 'running':
            return
        if train_in_background.status() == 'success' and train_in_background.result()[0] is policy():
            return
        auto_trained_file.set(data)
        with reactive.isolate():
            start_training()

    @reactive.calc
    def fitted():
        error = training_error()
        if error:
            return None, error
        status = train_in_background.status()
        if status == 'running':
            return None, 'Training models and evaluating the held-out policies…'
        if status != 'success':
            if policy() is None:
                return None, preparation()[1]
            return None, 'Select Train pricing models in the sidebar to see results.'
        original, experiment, message = train_in_background.result()
        if original is not policy():
            return None, 'The dataset or mapping changed. Select Train pricing models to refresh the results.'
        return experiment, message

    for name in (
        'glm_status', 'forest_status', 'boost_status', 'comparison_status',
        'risk_status', 'premium_status', 'sensitivity_status', 'findings_status',
    ):
        bind_output(name, render.text, lambda: fitted()[1])

    def chosen(experiment):
        model = value('research_model')
        return model if model in experiment.models else experiment.development_leader

    @reactive.calc
    def forest_data():
        experiment, _ = fitted()
        return coefficient_intervals(experiment) if experiment is not None else None

    @reactive.calc
    def occurrence_data():
        experiment, _ = fitted()
        return occurrence_probabilities(experiment) if experiment is not None else None

    def model_summary(name):
        experiment, _ = fitted()
        if experiment is None:
            return
        key = MODEL_OUTPUTS[name]
        description = {
            'GLM': 'Exposure-weighted Poisson frequency and claim-weighted Gamma severity with log links. A payment probability component adjusts expected severity when zero-cost claims are present.',
            'Random Forest': 'Separate tree ensembles estimate annual claim frequency and conditional severity.',
            'Gradient Boosting': 'Separate sequences of boosted trees estimate annual claim frequency and conditional severity.',
        }[name]
        extra = []
        if name == 'GLM':
            extra.append(table('Regularized pricing coefficients', 'glm_coefficients'))
            forest = forest_data()
            if forest is not None and not forest.empty:
                extra.append(panel('Explanatory Poisson GLM coefficients and 95% confidence intervals', 'glm_forest', '435px'))
            if occurrence_data() is not None:
                extra.extend([
                    ui.p('Claim occurrence diagnostics use a separate logistic GLM fitted on development records with log exposure and the selected predictors.', class_='note'),
                    ui.div(
                        panel('Claim occurrence ROC curve', 'occurrence_roc'),
                        panel('Claim occurrence precision–recall', 'occurrence_pr'),
                        panel('Claim occurrence probability calibration', 'occurrence_calibration'),
                        panel('Cumulative lift for claim occurrence', 'occurrence_lift'),
                        panel('Cumulative gains for claim occurrence', 'occurrence_gains'),
                        class_='chart-grid',
                    ),
                ])
        else:
            extra.extend([
                panel('Held-out permutation importance', f'{key}_lollipop', '400px'),
                table('Held-out permutation importance', f'{key}_importance'),
                panel('Development learning curve by ensemble size', f'{key}_learning'),
            ])
        residual = (experiment.test.outcomes['Claim cost'] - experiment.predictions[name]).to_numpy()
        return ui.TagList(
            ui.p(description, class_='note'),
            table('Development and held-out performance', f'{key}_metrics'),
            panel('Observed versus expected held-out claim costs', f'{key}_fit'),
            ui.div(
                panel('Residuals versus expected held-out claim cost', f'{key}_residual'),
                panel('Normal Q-Q plot of held-out residuals', f'{key}_qq') if len(residual) >= 5 and np.std(residual) > 0 else None,
                class_='chart-grid',
            ),
            *extra,
        )

    def model_metrics(name):
        experiment, _ = fitted()
        return render.DataGrid(experiment.scores.loc[lambda data: data.Model.eq(name)].round(4))

    def model_diagnostic(name, kind):
        experiment, _ = fitted()
        actual = experiment.test.outcomes['Claim cost']
        prediction = experiment.predictions[name]
        if kind == 'fit':
            return scatter_analysis(prediction, actual, 'Expected cost (KES)', 'Observed cost (KES)',
                                    f'{name} observed versus expected cost', identity=True)
        if kind == 'residual':
            return scatter_analysis(prediction, actual - prediction, 'Expected cost (KES)', 'Residual (KES)',
                                    f'{name} residuals versus expected cost', residual=True)
        return residual_qq(actual - prediction, name)

    def learning_curve(name):
        experiment, _ = fitted()
        data = experiment.learning[name]
        best = data.loc[data['Validation RMSE'].idxmin()]
        note = (f'On the first development fold, the lowest displayed validation RMSE was '
                f'KES {best["Validation RMSE"]:,.0f} at {int(best["Ensemble size"])} stages or trees. '
                'Both curves use policy-period claim costs.')
        return series_chart(f'{name} development learning curve', data, 'Ensemble size', 'RMSE (KES)', note)

    def bind_chart(output_id, builder):
        builder.__name__ = output_id
        chart_output(builder)

    def bind_diagnostic(name, key, kind):
        bind_chart(f'{key}_{kind}', lambda: model_diagnostic(name, kind))

    def bind_model(name, key):
        bind_output(f'{key}_sections', render.ui, lambda: model_summary(name))
        bind_output(f'{key}_metrics', render.data_frame, lambda: model_metrics(name))
        for kind in ('fit', 'residual', 'qq'):
            bind_diagnostic(name, key, kind)
        if name != 'GLM':
            bind_output(f'{key}_importance', render.data_frame, lambda: render.DataGrid(importance(name).round(3)))
            bind_chart(f'{key}_learning', lambda: learning_curve(name))

            def lollipop():
                values = importance(name)
                selected = values.head(12)
                best = selected.iloc[0]
                note = (f'Shuffling {best.Predictor} gave the highest measured change in RMSE '
                        f'({best.iloc[1]:+,.0f} KES). Showing up to 12 predictors using three shuffles '
                        'on up to 1,500 sampled held-out records.')
                chart = horizontal_chart(f'{name} held-out permutation importance', selected, 'Predictor',
                                         'Mean increase in test RMSE (KES)', note, 'lollipop')
                chart.export_data = values
                return chart

            bind_chart(f'{key}_lollipop', lollipop)

    for name, key in MODEL_OUTPUTS.items():
        bind_model(name, key)

    def bind_occurrence(kind):
        bind_chart(f'occurrence_{kind}', lambda: occurrence_diagnostic(occurrence_data(), kind))

    for kind in ('roc', 'pr', 'calibration', 'lift', 'gains'):
        bind_occurrence(kind)

    @chart_output
    def glm_forest():
        coefficients = forest_data()
        if coefficients is None or coefficients.empty:
            return
        ranked = coefficients.iloc[coefficients.Coefficient.abs().to_numpy().argsort()[::-1]].head(12)
        outside = (coefficients['Lower 95%'].gt(0) | coefficients['Upper 95%'].lt(0)).sum()
        note = (f'{outside} of {len(coefficients)} estimable terms have pointwise 95% intervals excluding zero. '
                'Intervals come from a separate unpenalized development Poisson fit with a log-exposure offset '
                'and robust covariance. Showing up to 12 terms by absolute estimate.')
        return Chart('Explanatory Poisson GLM coefficients', ranked, 'Log rate coefficient', 'Term', note,
                     'forest', export_data=coefficients)

    def importance(name):
        experiment, _ = fitted()
        model = experiment.models[name]
        data = experiment.test
        rng = np.random.default_rng(42)
        selected = rng.choice(len(data.features), min(1500, len(data.features)), replace=False)
        features = data.features.iloc[selected]
        exposure = data.outcomes['Exposure'].iloc[selected].to_numpy()
        actual = data.outcomes['Claim cost'].iloc[selected].to_numpy()
        baseline = np.sqrt(np.mean((experiment.predictions[name].iloc[selected].to_numpy() - actual) ** 2))
        rows = []
        for column in features:
            shuffled = features.copy()
            increases = []
            for _ in range(3):
                shuffled[column] = rng.permutation(features[column].to_numpy())
                prediction = model.predict(shuffled)[2] * exposure
                increases.append(np.sqrt(np.mean((prediction - actual) ** 2)) - baseline)
            rows.append({'Predictor': column, 'Mean increase in test RMSE (KES)': np.mean(increases)})
        return pd.DataFrame(rows).sort_values('Mean increase in test RMSE (KES)', ascending=False)

    @render.data_frame
    def glm_coefficients():
        experiment, _ = fitted()
        model = experiment.models['GLM']
        names = ['Intercept', *model.transform.get_feature_names_out()]
        return render.DataGrid(pd.DataFrame({
            'Term': names,
            'Log frequency coefficient': np.r_[model.rates.intercept_, model.rates.coef_],
            'Log positive severity coefficient': np.r_[model.severity.intercept_, model.severity.coef_],
        }).round(5), filters=True, height='340px')

    @render.ui
    def comparison_sections():
        experiment, _ = fitted()
        if experiment is None:
            return
        return ui.TagList(
            ui.p(
                f'{experiment.development_leader} had the lowest mean development CV RMSE and is the default for risk classification.',
                class_='note',
            ),
            table('Model leaderboard', 'model_scores'),
            panel('Held-out prediction error', 'model_errors'),
            panel('Calibration by development-based risk group', 'model_calibration'),
            table('Paired bootstrap comparison with GLM', 'model_bootstrap'),
            ui.p(
                'Positive improvement is GLM RMSE less candidate RMSE. Each percentile interval is 97.5% to account for the two planned comparisons. '
                'Resampling uses the policyholder or policy ID when mapped and individual records otherwise.',
                class_='note',
            ),
        )

    @render.data_frame
    def model_scores():
        return render.DataGrid(fitted()[0].scores.round(4))

    @render.data_frame
    def model_bootstrap():
        return render.DataGrid(fitted()[0].comparisons.round(3))

    @chart_output
    def model_errors():
        scores = fitted()[0].scores[['Model', 'Test RMSE (KES)', 'Test MAE (KES)']]
        best = scores.iloc[0]
        note = f'{best.Model} had the lowest held-out RMSE (KES {best.iloc[1]:,.0f}); its MAE was KES {best.iloc[2]:,.0f}.'
        return series_chart('Held-out prediction error by model', scores, 'Model', 'KES per policy record', note, 'bar')

    @chart_output
    def model_calibration():
        experiment, _ = fitted()
        parts = []
        for name in MODEL_NAMES:
            groups = risk_bands(experiment, name, 10)
            groups['Model'] = name
            parts.append(groups)
        values = pd.concat(parts, ignore_index=True)
        # Use a shared expected-loss axis with missing values for other models.
        expected = 'Expected loss (KES/year)'
        observed = 'Observed loss (KES/year)'
        data = values.pivot_table(index=expected, columns='Model', values=observed, aggfunc='mean').reset_index()
        data.columns.name = None
        data['Perfect calibration'] = data[expected]
        winner = experiment.development_leader
        ratio = experiment.scores.set_index('Model').at[winner, 'Actual / expected']
        note = (f'{winner}, the development leader, has a total held-out actual-to-expected cost ratio of {ratio:.2f}. '
                'Each point compares exposure-weighted losses within a development-based prediction group.')
        chart = series_chart('Calibration by development-based risk group', data, expected, observed,
                            note, 'line', reference='Perfect calibration', connectgaps=True)
        chart.export_data = values
        return chart

    @render.ui
    def risk_sections():
        experiment, _ = fitted()
        if experiment is None:
            return
        return ui.TagList(
            ui.input_select('risk_band_count', 'Target number of risk bands', ['3', '4', '5', '10'], selected='4'),
            ui.p(
                f'{chosen(experiment)} assigns held-out records using quantiles from the development sample. '
                'Tied cut points can reduce the number of bands. Earned premium comparisons require a mapped earned premium field.',
                class_='note',
            ),
            table('Held-out risk bands', 'risk_table'),
            panel('Observed and expected annual loss by risk band', 'risk_plot'),
            panel('Risk decile profile', 'risk_deciles'),
        )

    def bands():
        experiment, _ = fitted()
        return risk_bands(experiment, chosen(experiment), int(value('risk_band_count', 4)))

    @render.data_frame
    def risk_table():
        data = bands().round(3)
        column = 'Upper bound (KES/year)'
        data[column] = data[column].map(lambda value: 'Open-ended' if np.isinf(value) else f'{value:,.2f}')
        return render.DataGrid(data)

    def risk_chart(data, title, axis, kind):
        frame = data.rename(columns={'Risk band': axis}).copy()
        frame[axis] = frame[axis].astype(str)
        first, last = frame.iloc[0], frame.iloc[-1]
        note = (f'Expected annual loss ranges from KES {first["Expected loss (KES/year)"]:,.0f} in the lowest populated group '
                f'to KES {last["Expected loss (KES/year)"]:,.0f} in the highest. The chart shows {len(frame)} populated groups.')
        return series_chart(title, frame, axis, 'KES per exposure year', note, kind,
                            ['Expected loss (KES/year)', 'Observed loss (KES/year)'])

    @chart_output
    def risk_plot():
        return risk_chart(bands(), 'Observed and expected annual loss by risk band', 'Risk band', 'bar')

    @chart_output
    def risk_deciles():
        experiment, _ = fitted()
        return risk_chart(risk_bands(experiment, chosen(experiment), 10),
                          'Development-based risk decile profile', 'Decile', 'line')

    @render.ui
    def profile_controls():
        experiment, _ = fitted()
        if experiment is None:
            return
        data = experiment.development.features
        controls = []
        for index, column in enumerate(data):
            series = data[column].dropna()
            if pd.api.types.is_numeric_dtype(series) and not series.empty:
                controls.append(ui.input_numeric(f'profile_{index}', column, float(series.median()),
                                                 min=float(series.min()), max=float(series.max())))
            elif not series.empty:
                choices = {str(i): str(item) for i, item in enumerate(series.value_counts().head(40).index)}
                controls.append(ui.input_select(f'profile_{index}', column, choices))
        return ui.card(
            ui.card_header('Policy profile and premium assumptions'),
            ui.div(
                *controls,
                ui.input_numeric('premium_expense', 'Expense loading (% of gross)', 20, min=0, max=95),
                ui.input_numeric('premium_profit', 'Profit margin (% of gross)', 10, min=0, max=95),
                ui.input_numeric('premium_inflation', 'Claim inflation (%)', 0, min=-95, max=500),
                class_='research-form',
            ),
            ui.p('Numeric inputs are limited to the development sample range. Use the selected profile as the baseline for sensitivity analysis.', class_='note mb-0'),
        )

    def profile(experiment):
        features = experiment.development.features
        row = {}
        for index, column in enumerate(features):
            series = features[column].dropna()
            current = value(f'profile_{index}')
            if series.empty:
                row[column] = np.nan
            elif pd.api.types.is_numeric_dtype(series):
                row[column] = np.clip(float(current if current is not None else series.median()), series.min(), series.max())
            else:
                choices = series.value_counts().head(40).index
                index_value = int(current) if current is not None and str(current).isdigit() else 0
                row[column] = choices[index_value] if index_value < len(choices) else choices[0]
        return pd.DataFrame([row], columns=features.columns).astype(features.dtypes.to_dict())

    def assumptions():
        expense, profit, inflation = (value(name, default) for name, default in (
            ('premium_expense', 20), ('premium_profit', 10), ('premium_inflation', 0),
        ))
        if any(number is None for number in (expense, profit, inflation)):
            return None
        if not (0 <= expense <= 95 and 0 <= profit <= 95 and expense + profit < 100 and -95 <= inflation <= 500):
            return None
        return expense / 100, profit / 100, inflation / 100

    @render.ui
    def premium_sections():
        if fitted()[0] is None:
            return
        return ui.TagList(
            ui.output_text('premium_message'),
            table('Indicative annual premiums by model', 'premium_table'),
            ui.input_select('waterfall_model', 'Premium component chart', {
                'best': 'Lowest development CV RMSE', **{name: name for name in MODEL_NAMES},
            }),
            ui.output_ui('waterfall_panel'),
            ui.p(
                'Gross premium equals inflation-adjusted expected annual loss divided by one minus the expense and profit proportions. '
                'Amounts are for academic analysis. Taxes, levies and fixed expenses are excluded.',
                class_='note',
            ),
        )

    @render.text
    def premium_message():
        return '' if assumptions() is not None else 'Enter valid assumptions with expenses and profit adding to less than 100%.'

    @reactive.calc
    def premium_values():
        experiment, _ = fitted()
        limits = assumptions()
        if limits is None:
            return None
        expense, profit, inflation = limits
        rows = []
        for name, model in experiment.models.items():
            rate, severity, cost = (value[0] for value in model.predict(profile(experiment)))
            pure = cost * (1 + inflation)
            gross = pure / (1 - expense - profit)
            rows.append({
                'Model': name, 'Annual claim frequency': rate, 'Expected claim severity (KES)': severity,
                'Pure premium (KES)': pure, 'Expense provision (KES)': expense * gross,
                'Profit provision (KES)': profit * gross, 'Gross premium (KES)': gross,
            })
        return pd.DataFrame(rows)

    @render.data_frame
    def premium_table():
        data = premium_values()
        return render.DataGrid(data.round(3) if data is not None else pd.DataFrame({'Result': ['Check the premium assumptions.']}))

    @render.ui
    def waterfall_panel():
        data = premium_values()
        if data is not None:
            return panel('Annual premium components', 'premium_waterfall')

    @chart_output
    def premium_waterfall():
        experiment, _ = fitted()
        selected = value('waterfall_model')
        name = selected if selected in MODEL_NAMES else experiment.development_leader
        data = premium_values()
        if data is None:
            return
        row = data.set_index('Model').loc[name]
        values = [row[key] for key in ('Pure premium (KES)', 'Expense provision (KES)', 'Profit provision (KES)', 'Gross premium (KES)')]
        frame = pd.DataFrame({'Premium component': ['Pure premium', 'Expenses', 'Profit', 'Gross premium'],
                              'Amount (KES/year)': values})
        note = (f'{name} estimates KES {values[3]:,.0f} gross per year. The pure premium is KES {values[0]:,.0f}, '
                f'with KES {values[1]:,.0f} for expenses and KES {values[2]:,.0f} for profit.')
        return Chart(f'{name} annual premium components', frame, 'Premium component', 'KES per year', note, 'waterfall')

    @render.ui
    def sensitivity_sections():
        experiment, _ = fitted()
        if experiment is None:
            return
        predictors = experiment.development.features
        choices = {'expense': 'Expense loading', 'inflation': 'Claim inflation'}
        choices.update({f'feature_{index}': name for index, name in enumerate(predictors) if predictors[name].nunique() > 1})
        return ui.TagList(
            ui.input_select('sensitivity_factor', 'Vary one assumption or risk factor', choices),
            ui.p('All other inputs use the current profile and assumptions from Premium simulator, or their defaults.', class_='note'),
            ui.output_ui('sensitivity_chart_panel'),
            table('Sensitivity scenarios', 'sensitivity_table'),
        )

    @reactive.calc
    def scenarios():
        experiment, _ = fitted()
        inputs = assumptions()
        if inputs is None:
            return pd.DataFrame()
        expense, profit, inflation = inputs
        factor = value('sensitivity_factor', 'expense') or 'expense'
        baseline = profile(experiment)
        if factor == 'expense':
            upper = min(.95, .99 - profit)
            values = np.unique(np.r_[np.linspace(0, upper, 7), expense])
        elif factor == 'inflation':
            low, high = max(-.95, inflation - .20), min(5, inflation + .20)
            values = np.linspace(low, high, 9)
        else:
            column = baseline.columns[int(factor.split('_')[1])]
            series = experiment.development.features[column].dropna()
            values = np.unique(series.quantile(np.linspace(.05, .95, 9))) if pd.api.types.is_numeric_dtype(series) else series.value_counts().head(8).index
        if factor in ('expense', 'inflation'):
            profile_rows = pd.concat([baseline] * len(values), ignore_index=True)
            labels = [f'{100 * item:.1f}%' for item in values]
        else:
            profile_rows = pd.concat([baseline] * len(values), ignore_index=True).assign(**{column: values})
            labels = [f'{item:.4g}' if isinstance(item, (float, np.floating)) else str(item) for item in values]
        denominator = 1 - profit - (values if factor == 'expense' else expense)
        multiplier = 1 + (values if factor == 'inflation' else inflation)
        results = {'Scenario': labels}
        for name, model in experiment.models.items():
            results[name] = model.predict(profile_rows)[2] * multiplier / denominator
        return pd.DataFrame(results)

    @render.data_frame
    def sensitivity_table():
        return render.DataGrid(scenarios().round(2))

    @render.ui
    def sensitivity_chart_panel():
        if not scenarios().empty:
            return panel('Indicative annual gross premium sensitivity', 'sensitivity_plot')

    @chart_output
    def sensitivity_plot():
        data = scenarios()
        if data.empty:
            return
        experiment, _ = fitted()
        name = chosen(experiment)
        low, high = data[name].min(), data[name].max()
        note = (f'For {name}, gross premium ranges from KES {low:,.0f} to KES {high:,.0f} '
                f'across the {len(data)} displayed scenarios. Other inputs are held constant.')
        factor = value('sensitivity_factor', 'expense') or 'expense'
        kind = 'line'
        axis = {'expense': 'Expense loading (%)', 'inflation': 'Claim inflation (%)'}.get(factor)
        if axis is None:
            position = int(factor.split('_')[1])
            column = experiment.development.features.iloc[:, position]
            axis = str(column.name)
            if not pd.api.types.is_numeric_dtype(column):
                kind = 'bar'
        if axis in MODEL_NAMES:
            axis = f'Scenario · {axis}'
        first = [name, *[model for model in MODEL_NAMES if model != name]]
        return series_chart('Indicative annual gross premium sensitivity', data.rename(columns={'Scenario': axis}),
                            axis, 'Gross premium (KES per year)', note, kind, first)

    @render.ui
    def findings_sections():
        data = policy()
        experiment, _ = fitted()
        if data is None:
            return
        measures = portfolio(data.outcomes)
        cards = [
            ui.card(
                ui.card_header('1. Claim risk and portfolio experience'),
                ui.p(f'{measures["Policy records"]:,.0f} valid records contribute {measures["Exposure years"]:,.2f} exposure years, '
                     f'with {measures["Claims"]:,.0f} claims and observed pure premium of KES {measures["Pure premium (KES/year)"]:,.2f}.'),
            ),
        ]
        if experiment is not None:
            winner = experiment.scores.iloc[0]
            glm = experiment.scores.set_index('Model').loc['GLM', 'Test RMSE (KES)']
            improvement = 100 * (glm - winner['Test RMSE (KES)']) / glm if glm else np.nan
            details = experiment.comparisons.set_index('Model')
            evidence = details.loc[winner.Model, 'Conclusion'] if winner.Model in details.index else 'GLM led on held-out RMSE'
            leader = experiment.development_leader
            risk = risk_bands(experiment, leader, 4)
            first, last = risk.iloc[0], risk.iloc[-1]
            strongest = importance(leader).iloc[0]
            if strongest['Mean increase in test RMSE (KES)'] > 0:
                risk_factor = (
                    f'For {leader}, shuffling {strongest.Predictor} increased held-out RMSE by '
                    f'KES {strongest["Mean increase in test RMSE (KES)"]:,.2f} on average, '
                    'the largest observed increase among the selected predictors.'
                )
            else:
                risk_factor = f'No selected predictor increased held-out RMSE when shuffled for {leader}.'
            cards[0].append(ui.p(risk_factor, class_='note'))
            cards.extend([
                ui.card(ui.card_header('2. Models fitted'), ui.p(
                    f'GLM, Random Forest and Gradient Boosting were fitted to {len(experiment.development.outcomes):,} development records '
                    f'with {data.features.shape[1]} selected predictors.'
                )),
                ui.card(ui.card_header('3. Predictive performance'), ui.p(
                    f'{winner.Model} had the lowest held-out RMSE at KES {winner["Test RMSE (KES)"]:,.2f}. '
                    f'RMSE improvement relative to GLM was {improvement:.2f}%. {evidence}.'
                )),
                ui.card(ui.card_header('4. Risk classification and pricing'), ui.p(
                    f'{leader}, selected on development cross-validation, produced {len(risk)} populated held-out risk bands. Expected annual loss was '
                    f'KES {first["Expected loss (KES/year)"]:,.2f} in the lowest populated band and '
                    f'KES {last["Expected loss (KES/year)"]:,.2f} in the highest populated band.'
                )),
            ])
        return ui.TagList(
            ui.p(f'Dataset provenance · {source_label()}', class_='note'),
            *cards,
            ui.p(
                'Conclusions apply to the loaded records and evaluation split. The uploaded dataset must be independently verified '
                'as representative of Kenyan motor insurance before results can support claims about the Kenyan market.',
                class_='note',
            ),
        )
