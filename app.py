from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from shiny import App, reactive, render, req, ui

BASE = Path(__file__).resolve().parent
report = pd.read_csv(BASE / 'ira_general_classes.csv')
totals = pd.read_csv(BASE / 'ira_industry_totals.csv')
G = 'gross_direct_premium_kes_000'
N = 'net_earned_premium_kes_000'
C = 'incurred_claims_kes_000'
METRICS = {G:'Gross direct premiums', N:'Net earned premiums', C:'Incurred claims', 'loss_ratio':'Loss ratio'}
report['loss_ratio'] = 100 * report[C] / report[N]
source = 'https://www.ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf'
colors = ['#2164b5', '#213e63']
report['market_share'] = 100 * report[G] / report['year'].map(
    totals.set_index('year')['general_direct_premium_kes_000']
)
METRICS['market_share'] = 'Share of general direct premiums'

def fmt(x): return f'KES {x/1_000_000:,.2f} billion'
def tile(label, output_id):
    return ui.div(ui.div(label, class_='kpi-label'), ui.output_text(output_id), class_='kpi')
def panel(title, output_id, height='320px'):
    return ui.card(ui.card_header(title), ui.output_plot(output_id, height=height))

def axes():
    fig, ax = plt.subplots(figsize=(8,4), layout='constrained')
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    ax.tick_params(colors='#334e68', length=0)
    return fig, ax

CSS = """
body { background: #f1f4f8; color: #172d49; }
body > .container-fluid { padding: 0; }
.topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px 24px; padding: 12px clamp(16px, 3vw, 32px);
    background: #195aaa; color: white;
}
.brand { color: white; font-size: 1.1rem; font-weight: 700; text-decoration: none; }
.topbar a:hover { color: #fff; text-decoration: underline; }
.topbar nav { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
.topbar nav a { color: white; font-size: .88rem; }
.topbar .github-link { display: inline-flex; align-items: center; gap: 6px; }
.topbar .form-group { margin: 0; display: flex; align-items: center; gap: 8px; }
.topbar label { margin: 0; font-size: .85rem; white-space: nowrap; }
.dashboard > .row {
    --bs-gutter-x: 0; display: grid; grid-template-columns: 236px minmax(0, 1fr);
    min-height: calc(100vh - 62px);
}
.dashboard > .row > * { width: 100%; min-width: 0; }
.dashboard > .row > :first-child { background: #122c4d; padding: 24px 14px; }
.dashboard > .row > :last-child { padding: clamp(18px, 3vw, 36px); }
#pages { display: grid; gap: 5px; }
#pages .nav-link {
    display: block; padding: 10px 12px 10px 15px;
    color: #e2edf9; font-size: .94rem;
}
#pages .nav-link:hover { background: #1d416d; }
#pages .nav-link.active { background: #25528a; color: white; }
.dashboard .tab-content, .project-header { max-width: 1380px; margin-inline: auto; }
.project-header { border-bottom: 1px solid #d4dfec; margin-bottom: 22px; padding-bottom: 14px; }
.project-header h1 { font-size: clamp(1.35rem, 2.4vw, 2rem); max-width: 32ch; font-weight: 700; }
.project-header p { margin-bottom: 0; }
.selected-period { font-size: .86rem; color: #435670; margin: 0 0 18px; }
.tab-content h2 { font-size: 1.4rem; font-weight: 650; }
.kpi-grid, .chart-grid { display: grid; gap: 16px; margin: 16px 0; }
.kpi-grid { grid-template-columns: repeat(auto-fit, minmax(min(100%, 180px), 1fr)); }
.chart-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.kpi, .card {
    background: white; border: 1px solid #d4dfec; border-radius: 8px;
    box-shadow: 0 2px 5px #132f5010;
}
.kpi { padding: 14px 16px; }
.kpi-label { font-size: .9rem; color: #435670; }
.kpi .shiny-text-output, .kpi strong { font-size: 1.3rem; font-weight: 700; margin-top: 4px; }
.card { min-width: 0; margin-bottom: 16px; }
.chart-grid .card { margin-bottom: 0; }
.card-header { background: white; border-color: #e4eaf2; font-weight: 650; }
.note { color: #435670; font-size: .92rem; }
.table-scroll { min-width: 0; overflow-x: auto; }
@media (max-width: 1000px) { .chart-grid { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 680px) {
    .dashboard > .row { grid-template-columns: minmax(0, 1fr); }
    .dashboard > .row > :first-child { padding: 10px 12px; }
    #pages { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    #pages .nav-link { padding: 7px 8px 7px 11px; }
}
.dashboard:has(.tab-pane.active #research-brief) :is(.project-header, .selected-period) {
    display: none;
}
#research-brief {
    max-width: 920px; margin-inline: auto;
    padding: clamp(24px, 4vw, 60px);
    background: #fff; color: #252526; border: 1px solid #deddd9;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.05rem; line-height: 1.64;
}
.brief-header { padding-bottom: 23px; border-bottom: 1px solid #28282a; }
.brief-label {
    margin: 0 0 14px; color: #55565a; font: 650 .74rem/1.4 system-ui, sans-serif;
    letter-spacing: .09em; text-transform: uppercase;
}
.brief-header h1 {
    max-width: 34ch; margin: 0 0 18px;
    font: 600 clamp(1.8rem, 3.1vw, 2.65rem)/1.15 Georgia, "Times New Roman", serif;
    text-wrap: balance;
}
.brief-byline { font: .9rem/1.55 system-ui, sans-serif; color: #55565a; }
.brief-byline p { margin: 0; }
.brief-byline .brief-author { color: #252526; font-weight: 650; }
.brief-body section { margin-top: 30px; }
.brief-body h2 {
    margin: 0 0 10px; color: #252526;
    font: 600 1.5rem/1.25 Georgia, "Times New Roman", serif;
}
.brief-body p { margin: 0 0 12px; }
.brief-body :is(p, dl, dd):last-child { margin-bottom: 0; }
.brief-body .brief-abstract {
    background: #f5f4f1; padding: clamp(16px, 3vw, 24px); margin-top: 22px;
}
.brief-tables {
    width: 100%; margin: 14px 0 0; border-collapse: collapse;
    font: .89rem/1.45 system-ui, sans-serif;
}
.brief-tables caption { caption-side: top; padding: 0 0 8px; color: #404043; }
.brief-tables :is(th, td) { border-bottom: 1px solid #deddd9; padding: 7px 8px; }
.brief-tables thead { border-block: 1px solid #68686b; }
.brief-tables tbody th { font-weight: 400; }
.brief-tables tr > :not(:first-child) { text-align: center; width: 14%; }
.brief-definitions { margin: 0 0 12px; }
.brief-definitions dt { font-weight: 700; }
.brief-definitions dd { margin-bottom: 11px; }
.brief-formula { display: block; font-style: italic; margin: 2px 0; }
.brief-note { color: #55565a; font-size: .95rem; }
.brief-files dt { overflow-wrap: anywhere; }
.brief-references { padding-top: 18px; border-top: 1px solid #deddd9; }
.brief-references ol { margin: 0; padding-left: 1.35em; }
#research-brief a { color: #234973; text-underline-offset: 2px; }
@media (max-width: 480px) {
    #research-brief { padding: 18px; }
    .brief-tables :is(th, td) { padding-inline: 4px; }
}
@media print {
    body:has(.tab-pane.active #research-brief) { background: white; }
    body:has(.tab-pane.active #research-brief) .topbar,
    .dashboard:has(.tab-pane.active #research-brief) > .row > :first-child { display: none; }
    .dashboard:has(.tab-pane.active #research-brief) > .row { display: block; }
    .dashboard:has(.tab-pane.active #research-brief) > .row > :last-child { padding: 0; }
    #research-brief { border: 0; max-width: none; padding: 0; font-size: 11pt; }
    #research-brief .brief-abstract { background: white; padding: 0; }
    .brief-body h2, .brief-definitions dt { break-after: avoid; }
    .brief-header, .brief-abstract, .brief-tables tr { break-inside: avoid; }
}

"""

years = {
    str(year): f'{year} (provisional)' if year == 2023 else str(year)
    for year in totals['year']
}

project_title = 'Enhancing Motor Insurance Pricing Using Machine Learning Techniques in Kenya'

research_brief = ui.tags.article(
    ui.tags.header(
        ui.p('Actuarial science research', class_='brief-label'),
        ui.h1(project_title, id='research-title'),
        ui.div(
            ui.p('Valentino N. Achira', class_='brief-author'),
            ui.p('Jaramogi Oginga Odinga University of Science and Technology (JOOUST)'),
            ui.p('Registration number W132/G/9014/23'),
            class_='brief-byline',
        ),
        class_='brief-header',
    ),
    ui.div(
        ui.tags.section(
            ui.h2('Abstract'),
            ui.p(
                'This study examines motor insurance premiums and incurred claims in Kenya using '
                'published Insurance Regulatory Authority (IRA) figures for 2019–2023. The dashboard '
                'compares private and commercial motor business using gross direct premiums and '
                'loss ratios. The proposed policy-level study will compare a Generalized Linear Model, '
                'Random Forest, and Gradient Boosting for predicting claim counts. Model evaluation '
                'requires verified policy-level data.'
            ),
            class_='brief-abstract',
        ),
        ui.tags.section(
            ui.h2('Data sources'),
            ui.p(
                'The analysis uses annual industry totals and insurance class figures from the '
                'Insurance Industry Annual Report 2023. The IRA marks 2023 figures as provisional. ',
                ui.a('[1]', href='#ira-reference', **{'aria-label': 'Go to IRA report reference'}),
            ),
            ui.tags.table(
                ui.tags.caption('IRA report tables used in the dashboard'),
                ui.tags.thead(ui.tags.tr(
                    ui.tags.th('Measure', scope='col'),
                    ui.tags.th('Table', scope='col'),
                    ui.tags.th('Page', scope='col'),
                )),
                ui.tags.tbody(*(
                    ui.tags.tr(ui.tags.th(measure, scope='row'), ui.tags.td(table), ui.tags.td(page))
                    for measure, table, page in [
                        ('Industry gross premiums', 6, 8),
                        ('Gross direct premiums by class', 22, 33),
                        ('Net earned premiums', 26, 36),
                        ('Incurred claims', 27, 37),
                        ('Published loss ratios for comparison', 28, 38),
                    ]
                )),
                class_='brief-tables',
            ),
        ),
        ui.tags.section(
            ui.h2('Descriptive methods'),
            ui.tags.dl(
                ui.tags.dt('Loss ratio (%)'),
                ui.tags.dd(
                    ui.span('100 × incurred claims ÷ net earned premiums', class_='brief-formula'),
                    'A loss ratio of 60% means KES 60 in incurred claims for every KES 100 of net earned premiums.',
                ),
                ui.tags.dt('Share of general direct premiums (%)'),
                ui.tags.dd(
                    ui.span(
                        '100 × class gross direct premiums ÷ published general insurance direct premiums',
                        class_='brief-formula',
                    ),
                    'The combined motor figure adds gross direct premiums from both motor classes.',
                ),
                class_='brief-definitions',
            ),
            ui.p(
                ui.strong('Units and rounding. '),
                'Source amounts are in KES thousands. Divide by 1,000,000 to show KES billions. '
                'Ratios use source amounts before display rounding. The published 2023 general '
                'direct premium total exceeds the sum of the class figures by KES 1,000.',
                class_='brief-note',
            ),
        ),
        ui.tags.section(
            ui.h2('Proposed policy-level modelling'),
            ui.p(
                ui.strong('First prediction target. '),
                'Expected claim count over each policy’s observed time on cover. Measure exposure '
                'in policy-years, so six months of cover contributes approximately 0.5 policy-years.'
            ),
            ui.p(
                'Verified policy-level records are needed to study driver age, vehicle age and '
                'characteristics, location, exposure, claim frequency, claim severity and premiums.'
            ),
            ui.tags.dl(
                ui.tags.dt('Generalized Linear Model (GLM)'),
                ui.tags.dd(
                    'Fit a Poisson GLM to claim counts with log exposure as an offset. '
                    'The GLM serves as the actuarial baseline.'
                ),
                ui.tags.dt('Random Forest'),
                ui.tags.dd(
                    'Average predictions from many trees fitted to claim rates (claim count ÷ exposure). '
                    'Weight observations by policy exposure.'
                ),
                ui.tags.dt('Gradient Boosting'),
                ui.tags.dd(
                    'Fit trees sequentially using Poisson loss on claim rates. '
                    'Weight observations by policy exposure and tune complexity on the training data.'
                ),
                class_='brief-definitions',
            ),
            ui.p(
                ui.strong('Evaluation. '),
                'Multiply each tree model’s predicted annual claim rate by policy exposure to obtain an expected '
                'count. Compare Poisson deviance on the same held-out policies and check whether predicted '
                'and observed claim totals agree across risk groups. A later claim-amount model can use MAE '
                'or RMSE. Results require verified policy-level data. The IRA annual report supports the '
                'descriptive analysis.',
            ),
        ),
        ui.tags.section(
            ui.h2('Other available files'),
            ui.tags.dl(
                ui.tags.dt('Kenyan_Motor_Insurance_2023_2024.csv'),
                ui.tags.dd('Requires verification of its origin and authenticity.'),
                ui.tags.dt('freMTPL2freq.csv'),
                ui.tags.dd('French motor policies for actuarial modelling demonstrations.'),
                class_='brief-definitions brief-files',
            ),
        ),
        ui.tags.section(
            ui.h2('References'),
            ui.tags.ol(
                ui.tags.li(
                    'Insurance Regulatory Authority of Kenya. ',
                    ui.tags.em('Insurance Industry Annual Report 2023. '),
                    'Tables 6, 22, and 26–28. ',
                    ui.a('Official report (PDF)', href=source),
                    id='ira-reference',
                ),
            ),
            class_='brief-references',
        ),
        class_='brief-body',
    ),
    id='research-brief',
    **{'aria-labelledby': 'research-title'},
)


app_ui = ui.page_fluid(
    ui.tags.style(CSS),
    ui.tags.header(
        ui.span('Motor Insurance Pricing Research', class_='brand'),
        ui.tags.nav(
            ui.a('IRA annual report', href=source),
            ui.a(
                ui.HTML(
                    '<svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" '
                    'aria-hidden="true" focusable="false">'
                    '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59'
                    '.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94'
                    '-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82'
                    '.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95'
                    ' 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82'
                    '.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82'
                    '.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95'
                    '.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38'
                    'A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg>'
                ),
                'valentino-scott',
                href='https://github.com/valentino-scott',
                class_='github-link',
                target='_blank',
                rel='noopener noreferrer',
                **{'aria-label': 'valentino-scott on GitHub (opens in a new tab)'},
            ),
            ui.a(
                ui.HTML(
                    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
                    'stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" '
                    'aria-hidden="true" focusable="false">'
                    '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/>'
                    '</svg>'
                ),
                'GitHub repository',
                href='https://github.com/valentino-scott/motor-insurance-pricing-ml-research',
                class_='github-link',
                target='_blank',
                rel='noopener noreferrer',
            ),
            ui.input_select('year', 'Reporting year', years, selected='2023', width='auto'),
            **{'aria-label': 'Dashboard controls'},
        ),
        class_='topbar',
    ),
    ui.tags.main(
        ui.navset_pill_list(
            ui.nav_panel(
                'Industry overview',
                ui.h2('Industry overview'),
                ui.div(
                    tile('Industry gross premiums', 'gross'),
                    tile('General insurance direct premiums', 'general'),
                    tile('General insurance loss ratio', 'loss'),
                    class_='kpi-grid',
                ),
                panel('Industry gross premiums by year', 'industry_trend'),
                ui.p(
                    'Industry gross premiums include inward reinsurance. The general insurance '
                    'figure covers direct premiums for general insurance classes.',
                    class_='note',
                ),
            ),
            ui.nav_panel(
                'Motor insurance analysis',
                ui.h2('Private and commercial motor insurance'),
                ui.div(
                    tile('Motor direct premiums', 'motor_premium'),
                    tile('Motor incurred claims', 'motor_claims'),
                    tile('Combined motor loss ratio', 'motor_loss'),
                    tile('Motor share of general direct premiums', 'motor_share'),
                    class_='kpi-grid',
                ),
                ui.div(
                    panel('Motor direct premiums by year', 'motor_trend'),
                    panel('Motor loss ratios by year', 'motor_ratio'),
                    class_='chart-grid',
                ),
                ui.output_ui('motor_interpretation'),
                ui.card(ui.card_header('Motor figures for the selected year'), ui.output_data_frame('motor_table')),
            ),
            ui.nav_panel(
                'Premium trends',
                ui.h2('Premium trends'),
                panel('General insurance premiums by year', 'premium_trends'),
                panel('Gross direct premiums by class', 'premium_classes', height='380px'),
                ui.p('The bars show the selected year. The dotted line marks that year on the trend chart.', class_='note'),
            ),
            ui.nav_panel(
                'Claims analysis',
                ui.h2('Claims analysis'),
                panel('General insurance incurred claims by year', 'claims_trend'),
                panel('Incurred claims by class', 'claims_classes', height='380px'),
                ui.p('The class chart retains negative incurred claims where reported by the IRA.', class_='note'),
            ),
            ui.nav_panel(
                'Loss ratio analysis',
                ui.h2('Loss ratio analysis'),
                panel('General insurance loss ratio by year', 'loss_trend'),
                panel('Loss ratio by class', 'loss_classes', height='380px'),
                ui.p(
                    'Loss ratio is incurred claims divided by net earned premiums, expressed as a percentage. '
                    'The industry ratio uses published general insurance totals.',
                    class_='note',
                ),
            ),
            ui.nav_panel(
                'Data explorer',
                ui.h2('General insurance classes'),
                ui.input_select('metric', 'Measure to compare', METRICS),
                panel('Classes in the selected year', 'class_chart', height='390px'),
                ui.card(ui.card_header('Figures for the selected year'), ui.output_data_frame('class_table')),
                ui.p('The table retains the negative incurred claims reported for some class-year combinations.', class_='note'),
                ui.download_button('download', 'Download selected year as CSV'),
            ),
            ui.nav_panel(
                'Uploaded data analysis',
                ui.h2('Uploaded data analysis'),
                ui.p('Use an anonymized CSV or Excel (.xlsx) file up to 10 MB. This page summarizes user-provided files. Only the published IRA tables feed the official analysis pages.'),
                ui.input_file('user_file', 'Choose a file', accept=['.csv', '.xlsx'], multiple=False),
                ui.output_text('upload_status'),
                ui.output_ui('upload_details'),
            ),
            ui.nav_panel(
                'Data sources and methodology',
                research_brief,
            ),
            id='pages',
            well=False,
            widths=(2, 10),
            header=ui.TagList(
                ui.div(
                    ui.h1(project_title),
                    ui.p('Valentino N. Achira · Actuarial Science · JOOUST', class_='note'),
                    class_='project-header',
                ),
                ui.div(ui.output_text('selected_period'), class_='selected-period'),
            ),
        ),
        class_='dashboard',
    ),
    title='Kenya Insurance Industry Research Dashboard',
)


def server(input, output, session):
    @reactive.calc
    def selected(): return report[report.year==int(input.year())].copy()
    @reactive.calc
    def total(): return totals.loc[totals.year==int(input.year())].iloc[0]
    @reactive.calc
    def motors(): return selected()[selected()['class'].str.startswith('Motor')].copy()
    @render.text
    def selected_period():
        return f"Official IRA data · 2019–2023 · Selected year {years[input.year()]}"

    @render.text
    def gross(): return fmt(total()['industry_gross_premium_kes_000'])
    @render.text
    def general(): return fmt(total()['general_direct_premium_kes_000'])
    @render.text
    def loss(): return f"{100*total()['general_incurred_claims_kes_000']/total()['general_net_earned_kes_000']:.1f}%"
    @render.text
    def motor_premium(): return fmt(motors()[G].sum())
    @render.text
    def motor_claims(): return fmt(motors()[C].sum())
    @render.text
    def motor_loss(): return f'{100*motors()[C].sum()/motors()[N].sum():.1f}%'
    @render.text
    def motor_share(): return f"{100*motors()[G].sum()/total()['general_direct_premium_kes_000']:.1f}%"
    @render.ui
    def motor_interpretation():
        data = motors().set_index('class')
        private = data.loc['Motor Private']
        commercial = data.loc['Motor Commercial']
        period = years[input.year()]
        return ui.card(
            ui.card_header(f'Interpreting the motor figures for {period}'),
            ui.p(
                f'Private motor recorded {fmt(private[G])} in direct premiums and a '
                f'{private["loss_ratio"]:.1f}% loss ratio. Commercial motor recorded '
                f'{fmt(commercial[G])} in direct premiums and a {commercial["loss_ratio"]:.1f}% loss ratio.'
            ),
            ui.h3('Commercial motor loss ratio calculation', class_='h6'),
            ui.p(
                ui.strong(
                    f'100 × ({commercial[C]:,} ÷ {commercial[N]:,}) = '
                    f'{commercial["loss_ratio"]:.1f}%'
                ),
                ' (amounts in KES thousands). Divide incurred claims by net earned premiums. '
                'For the combined motor ratio, add both classes’ incurred claims and both classes’ '
                'net earned premiums before dividing.',
            ),
            ui.p(
                'IRA Annual Report 2023, Tables 22 and 26–28. '
                'These class-level figures describe reported experience. '
                'Explaining differences by vehicle or driver characteristics requires policy-level records.',
                class_='note mb-0',
            ),
        )

    def mark_reporting_year(ax):
        ax.set_xticks(totals['year'])
        ax.axvline(int(input.year()), color='#777', linestyle=':', alpha=.6)

    @render.plot
    def industry_trend():
        fig, ax = axes()
        ax.plot(
            totals.year, totals.industry_gross_premium_kes_000 / 1e6,
            color=colors[0], marker='o', linewidth=2,
        )
        ax.set_ylabel('KES billions')
        mark_reporting_year(ax)
        return fig

    def class_bars(metric):
        data = selected().sort_values(metric)
        labels = {'loss_ratio': 'Loss ratio (%)', 'market_share': 'Share of general direct premiums (%)'}
        fig, ax = axes()
        ax.grid(False)
        ax.barh(data['class'], data[metric] / (1 if metric in labels else 1e6), color=colors[0])
        ax.axvline(0, color='#aab9c4', linewidth=.8)
        ax.set_xlabel(labels.get(metric, 'KES billions'))
        ax.tick_params(axis='y', labelsize=9)
        return fig

    def general_trend(series, ylabel):
        fig, ax = axes()
        for label, values in series.items():
            ax.plot(totals.year, values, marker='o', linewidth=2, label=label)
        if len(series) > 1:
            ax.legend(frameon=False)
        ax.set_ylabel(ylabel)
        mark_reporting_year(ax)
        return fig

    @render.plot
    def premium_trends():
        return general_trend({
            'Gross direct premiums': totals.general_direct_premium_kes_000 / 1e6,
            'Net earned premiums': totals.general_net_earned_kes_000 / 1e6,
        }, 'KES billions')

    @render.plot
    def claims_trend():
        return general_trend({'Incurred claims': totals.general_incurred_claims_kes_000 / 1e6}, 'KES billions')

    @render.plot
    def loss_trend():
        ratio = 100 * totals.general_incurred_claims_kes_000 / totals.general_net_earned_kes_000
        return general_trend({'Loss ratio': ratio}, 'Loss ratio (%)')

    @render.plot
    def premium_classes():
        return class_bars(G)

    @render.plot
    def claims_classes():
        return class_bars(C)

    @render.plot
    def loss_classes():
        return class_bars('loss_ratio')

    @render.plot
    def class_chart():
        return class_bars(input.metric())

    def motor_plot(metric, ylabel):
        fig, ax = axes()
        data = report[report['class'].str.startswith('Motor')]
        scale = 1 if metric == 'loss_ratio' else 1e6
        for (name, group), color, marker in zip(data.groupby('class'), colors, ['o', 's']):
            ax.plot(group.year, group[metric] / scale, marker=marker, color=color, label=name)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        mark_reporting_year(ax)
        return fig

    @render.plot
    def motor_trend(): return motor_plot(G,'KES billions')
    @render.plot
    def motor_ratio(): return motor_plot('loss_ratio','Loss ratio (%)')
    def table(data):
        data = data[['class', G, N, C, 'loss_ratio', 'market_share']].copy()
        data[[G, N, C]] /= 1e6
        return data.round(3).rename(columns={
            'class': 'Insurance class',
            G: 'Direct premiums (KES B)',
            N: 'Net earned premiums (KES B)',
            C: 'Incurred claims (KES B)',
            'loss_ratio': 'Loss ratio (%)',
            'market_share': 'Market share (%)',
        })

    @render.data_frame
    def class_table(): return render.DataGrid(table(selected()),filters=True)
    @render.data_frame
    def motor_table(): return render.DataGrid(table(motors()))
    @render.download(filename=lambda:f'ira_general_insurance_{input.year()}.csv')
    def download(): yield selected().to_csv(index=False)


    @reactive.calc
    def upload_result():
        files = input.user_file()
        if not files:
            return None, 'Choose a CSV or Excel file to begin.'
        f = files[0]
        if f['size'] > 10 * 1024 * 1024:
            return None, 'File is too large. Maximum size is 10 MB.'
        ext = Path(f['name']).suffix.lower()
        try:
            if ext == '.csv':
                try:
                    d = pd.read_csv(f['datapath'], nrows=100001)
                except UnicodeDecodeError:
                    d = pd.read_csv(f['datapath'], encoding='cp1252', nrows=100001)
            elif ext == '.xlsx':
                d = pd.read_excel(f['datapath'], engine='openpyxl', nrows=100001)
            else:
                return None, 'Please upload CSV or XLSX only.'
            if d.empty or d.shape[1] == 0:
                return None, 'The file has no data rows.'
            if len(d) > 100000 or d.shape[1] > 200:
                return None, 'Maximum: 100,000 rows and 200 columns.'
            d.columns = d.columns.map(str)
            return d, f"Loaded {f['name']} — {len(d):,} rows × {len(d.columns):,} columns."
        except Exception:
            return None, 'Unable to read this file. Check its format and contents.'

    @reactive.calc
    def uploaded():
        d, _ = upload_result()
        req(d is not None)
        return d

    @render.text
    def upload_status(): return upload_result()[1]
    @render.ui
    def upload_details():
        d, _ = upload_result()
        if d is None:
            return None
        return ui.TagList(
            ui.p(
                f'{len(d):,} rows, {d.shape[1]:,} columns, '
                f'{d.isna().sum().sum():,} missing cells and {d.duplicated().sum():,} duplicate rows.'
            ),
            ui.output_ui('upload_controls'),
            ui.output_plot('upload_plot', height='320px'),
            ui.output_ui('upload_insurance'),
            ui.card(
                ui.card_header('First 1,000 rows'),
                ui.div(ui.output_data_frame('upload_table'), class_='table-scroll'),
            ),
            ui.card(
                ui.card_header('Numeric summary'),
                ui.div(ui.output_data_frame('upload_summary'), class_='table-scroll'),
            ),
            ui.download_button('upload_download', 'Download uploaded data as CSV'),
        )

    @render.ui
    def upload_controls():
        d = uploaded()
        choices = list(d.columns)
        preferred = next((c for c in ['Annual_Premium_KES','Total_Claim_Amount_KES','Claims_Frequency'] if c in choices), choices[0])
        return ui.input_select('upload_column','Choose a column to visualize', choices, selected=preferred)

    @render.plot
    def upload_plot():
        d = uploaded()
        c = input.upload_column()
        req(c in d.columns)
        x = d[c].dropna()
        fig, ax = axes()
        if pd.api.types.is_numeric_dtype(x):
            x = x[np.isfinite(x)]
            if not x.empty:
                ax.hist(x,bins=25,color=colors[0],edgecolor='white')
                ax.set_xlabel(c); ax.set_ylabel('Count')
            else:
                ax.text(.5,.5,'No finite numeric values',ha='center',transform=ax.transAxes)
        else:
            counts = x.astype(str).value_counts().head(12).sort_values()
            if not counts.empty:
                ax.barh([v[:40] for v in counts.index],counts.values,color=colors[0])
                ax.set_xlabel('Count'); ax.set_title('Top 12 categories',loc='left')
            else:
                ax.text(.5,.5,'No non-missing values',ha='center',transform=ax.transAxes)
        return fig

    @render.ui
    def upload_insurance():
        d = uploaded()
        def sum_column(name):
            if name not in d: return None
            x = pd.to_numeric(d[name],errors='coerce').replace([np.inf,-np.inf],np.nan)
            return x.sum(min_count=1)
        premium = sum_column('Annual_Premium_KES')
        claims = sum_column('Total_Claim_Amount_KES')
        count = sum_column('Claims_Frequency')
        values = []
        for name,v,prefix in [('Recorded annual premiums',premium,'KES '),('Recorded claim amounts',claims,'KES '),('Recorded claim count',count,'')]:
            if v is not None and pd.notna(v):
                values.append(ui.div(ui.div(name,class_='kpi-label'),ui.strong(f'{prefix}{v:,.2f}' if prefix else f'{v:,.0f}'),class_='kpi'))
        if not values:
            return ui.p('No recognized motor insurance fields. Generic charts and summaries remain available.')
        return ui.TagList(ui.div(*values,class_='kpi-grid'),ui.p('These are descriptive totals, not exposure-adjusted frequencies or official loss ratios. Missing/non-numeric values are excluded.',class_='note'))

    @render.data_frame
    def upload_table():
        return render.DataGrid(uploaded().head(1000),filters=True,height='360px')

    @render.data_frame
    def upload_summary():
        d = uploaded().select_dtypes(include='number').replace([np.inf,-np.inf],np.nan)
        if d.shape[1] == 0:
            return render.DataGrid(pd.DataFrame({'Message':['No numeric columns found.']}))
        return render.DataGrid(d.describe().T.round(3).reset_index().rename(columns={'index':'Column'}),height='300px')

    @render.download(filename='uploaded_dataset.csv')
    def upload_download():
        # Prevent spreadsheet formula execution when exported text is opened in Excel.
        d = uploaded().copy()
        def safe(v):
            return "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v
        for c in d.select_dtypes(include=['object','string']).columns:
            d[c] = d[c].map(safe)
        d.columns = [safe(c) for c in d.columns]
        yield d.to_csv(index=False)

app=App(app_ui, server)
