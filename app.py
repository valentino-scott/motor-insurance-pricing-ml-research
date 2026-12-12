from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
from shiny import App, reactive, render, req, ui

from data_cleaning import UPLOAD_TYPES, read_upload, register_cleaning
from pricing_models import safe_csv
from research_ui import policy_sidebar, register_research, research_navigation
from statistical_charts import (
    Chart, PLOTLY_ASSET, PLOTLY_ROUTE, chart_scripts, donut, histogram, horizontal_chart, panel, register_chart, series_chart,
)

BASE = Path(__file__).resolve().parent
POLICY_FILENAME = 'Kenyan_Motor_Insurance_2023_2024.csv'
POLICY_FALLBACKS = (BASE.parent / POLICY_FILENAME, BASE / POLICY_FILENAME)
report = pd.read_csv(BASE / 'ira_general_classes.csv')
totals = pd.read_csv(BASE / 'ira_industry_totals.csv')
G = 'gross_direct_premium_kes_000'
N = 'net_earned_premium_kes_000'
C = 'incurred_claims_kes_000'
METRICS = {G:'Gross direct premiums', N:'Net earned premiums', C:'Incurred claims', 'loss_ratio':'Loss ratio'}
report['loss_ratio'] = 100 * report[C] / report[N]
source = 'https://www.ira.go.ke/assets/file/Insurance_Industry_Annual_Report_2023.pdf'
report['market_share'] = 100 * report[G] / report['year'].map(
    totals.set_index('year')['general_direct_premium_kes_000']
)
METRICS['market_share'] = 'Share of general direct premiums'

def fmt(x): return f'KES {x/1_000_000:,.2f}B'
def tile(label, output_id):
    return ui.div(ui.div(label, class_='kpi-label'), ui.output_text(output_id), class_='kpi')


CSS = """
body {
    --ink: #152a31;
    --muted: #4c636b;
    --line: #dbe4e2;
    --accent: #116d60;
    background: #f3f6f5;
    color: var(--ink);
    font-family: "Inter", system-ui, sans-serif;
}
body > .container-fluid { padding: 0; }
.topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 6px 20px; padding: 6px clamp(14px, 2.5vw, 32px);
    background: #fff; border-bottom: 1px solid var(--line);
}
.brand { font-size: 1rem; font-weight: 750; }
#dashboard-tools, .topbar nav { display: flex; align-items: center; gap: 8px 17px; flex-wrap: wrap; }
.mobile-toggle, .mobile-toolbar, .mobile-drawer { display: none; }
.default-data-download {
    padding: 4px 10px; font-size: .84rem; color: #155b4f; background: #edf4f1;
    border: 1px solid #8fab9f;
}
.default-data-download:hover { background: #d5ebe2; color: #133c34; }
.topbar nav a { color: var(--muted); font-size: .84rem; text-decoration: none; }
.topbar a:hover { color: var(--accent); text-decoration: underline; }
.topbar .github-link { display: inline-flex; align-items: center; gap: 6px; }
/* Shiny renders the tab links and tab content as sibling elements. */
.dashboard {
    display: grid;
    grid-template-columns: 250px minmax(0, 1fr);
    grid-template-rows: auto 1fr;
    min-height: calc(100vh - 45px);
}
#pages {
    grid-area: 1 / 1 / 2 / -1;
    gap: 4px 6px; padding: 5px clamp(12px, 2vw, 28px);
    background: #102e2c; border: 0;
}
#pages .nav-link {
    margin: 0; padding: 7px 10px; border: 1px solid transparent;
    border-radius: 5px; background: transparent; color: #e0eeea;
    font-size: .85rem; font-weight: 550; line-height: 1.35;
}
#pages .nav-link:hover { color: white; background: #244741; }
#pages .nav-link.active { color: #133c34; background: #d5ebe2; border-color: #a9d3c8; }
#pages .nav-item:has(.dropdown-item.active) > .nav-link {
    color: #133c34; background: #d5ebe2; border-color: #a9d3c8;
}
#pages .dropdown-menu {
    border-color: var(--line); border-radius: 5px; padding: 4px; font-size: .86rem;
    max-width: calc(100vw - 20px);
}
#pages .dropdown-item { padding: 7px 10px; border-radius: 3px; color: var(--ink); white-space: normal; }
#pages .dropdown-item:hover, #pages .dropdown-item:focus, #pages .dropdown-item.active {
    background: #d5ebe2; color: #133c34;
}
#pages .nav-link:focus-visible { outline: 2px solid #a9d3c8; outline-offset: 2px; }
.analysis-sidebar {
    grid-area: 2 / 1;
    padding: 25px 20px; background: #e7efeb; border-right: 1px solid var(--line);
}
.analysis-sidebar h2 { font-size: 1.1rem; font-weight: 650; margin: 0 0 16px; }
.analysis-sidebar h3 { font-size: .96rem; font-weight: 650; margin: 0 0 12px; }
.analysis-sidebar label, .analysis-sidebar .form-control, .analysis-sidebar .form-select {
    font-size: .87rem;
}
.analysis-sidebar .form-select { border-color: #899e98; }
.analysis-sidebar hr { color: #839b93; margin-block: 20px; }
.analysis-sidebar .form-group { width: 100%; max-width: 100%; }
.analysis-sidebar .input-group { flex-wrap: nowrap; }
.analysis-sidebar .input-group .form-control { min-width: 0; }
.analysis-sidebar .btn-file { font-size: .85rem; }
.research-form {
    display: grid; gap: 0 14px;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 195px), 1fr));
}
.research-form > * { min-width: 0; }
.cleaning-form { gap: 12px; margin-bottom: 16px; }
.cleaning-form fieldset { border: 1px solid var(--line); padding: 0 12px 10px; }
.cleaning-form legend { float: none; width: auto; padding-inline: 5px; font-size: 1rem; font-weight: 650; }
.cleaning-form fieldset > :last-child { margin-bottom: 0; }
:where(a, button, input, select):focus-visible { outline: 2px solid #278d79; outline-offset: 3px; }
.project-header {
    margin-bottom: 16px;
    padding: 6px 0 18px;
    border-bottom: 1px solid var(--line);
}
.project-header h1 {
    margin: 0 0 8px; max-width: 47ch;
    font: 600 clamp(1.7rem, 3vw, 2.75rem)/1.12 Georgia, serif;
    letter-spacing: -.025em;
}
.project-header p { margin: 0; color: var(--muted); font-size: .88rem; }
.selected-period { margin-top: 4px; font-size: .81rem; color: var(--accent); }
.dashboard > .tab-content {
    grid-area: 2 / 2; min-width: 0;
    padding: 16px clamp(16px, 2vw, 32px) 32px;
}
.tab-content h2 { margin-bottom: 10px; font: 600 clamp(1.3rem, 2vw, 1.65rem)/1.2 Georgia, serif; }
.kpi-grid, .chart-grid { display: grid; gap: 14px; margin: 0 0 18px; }
.kpi-grid { grid-template-columns: repeat(auto-fit, minmax(min(100%, 175px), 1fr)); }
.chart-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.kpi {
    padding: 14px 16px; display: grid; align-content: space-between; gap: 5px;
    background: #e5efea; border-bottom: 2px solid #8db7aa;
}
.kpi-label { font-size: .84rem; color: var(--muted); }
.kpi .shiny-text-output, .kpi strong {
    font: 600 clamp(1.35rem, 2.3vw, 2rem)/1.16 Georgia, serif;
    font-variant-numeric: tabular-nums;
}
.card {
    min-width: 0; margin-bottom: 18px; background: white; border: 1px solid var(--line);
    border-top: 2px solid #83a99e; border-radius: 0; box-shadow: none;
}
.chart-grid .card { margin-bottom: 0; }
.chart-grid:has(> .chart-card:only-child) { grid-template-columns: minmax(0, 1fr); }
.chart-grid:empty { display: none; }
.card-header {
    padding: 14px 16px 0; background: white; border: 0;
    font: 600 1.18rem/1.3 Georgia, serif;
}
.chart-card > .card-header {
    padding: 9px 14px; border-bottom: 1px solid var(--line);
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 7px 12px;
    font-size: 1.05rem;
}
.chart-type .form-group { display: flex; align-items: center; gap: 6px; margin: 0; width: auto; }
.chart-type label { font: .76rem system-ui, sans-serif; white-space: nowrap; color: var(--muted); }
.chart-type .form-select { width: auto; max-width: 100%; padding-block: 4px; font: .78rem system-ui, sans-serif; }
.chart-card .card-body { padding: 6px clamp(4px, 1vw, 12px) 0; min-width: 0; }
.chart-card .plotly-output, .chart-card .plotly-figure { min-width: 0; width: 100%; max-width: 100%; }
.chart-card .plotly-output { height: var(--chart-height); }
.chart-card .plotly-figure { height: 100%; }
.chart-footer {
    display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 16px;
    padding: 8px 14px; border-top: 1px solid var(--line);
}
.chart-actions { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-left: auto; }
.chart-footer .chart-interpretation { flex: 1 1 240px; font-size: .82rem; margin: 0; }
.chart-download {
    padding: 4px 0; border: 0; color: #155b4f; background: transparent;
    font: 600 .78rem/1.35 system-ui, sans-serif; text-decoration: underline;
    text-underline-offset: 3px;
}
.chart-download:hover, .chart-download:focus-visible { color: #104b40; background: #edf4f1; }
.note { color: var(--muted); font-size: .89rem; }
.table-scroll { min-width: 0; overflow-x: auto; }
.objectives ol { margin-bottom: 0; padding-left: 1.35rem; }
.objectives li { margin-bottom: 4px; }
#market-filters, #class-filter, #motor-filter, #trend-filter, #explorer-filters,
#upload-filters, #risk-factor-filter, #pricing-model-filter { display: none; }
@media (max-width: 1050px) { .chart-grid { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 920px) {
    .topbar {
        flex-wrap: nowrap; min-height: 50px; gap: 10px;
        position: sticky; top: 0; z-index: 1030;
    }
    .brand { font-size: .94rem; }
    .topbar > #dashboard-tools, .dashboard > #pages { display: none; }
    .mobile-toggle, .mobile-control, .drawer-close {
        display: inline-flex; align-items: center; gap: 8px;
        min-height: 40px; padding: 4px 9px; border: 0;
        color: inherit; background: transparent; font-size: .86rem;
    }
    .mobile-toggle, .drawer-close { min-width: 42px; justify-content: center; }
    .menu-icon {
        display: inline-block; width: 17px; height: 12px;
        border-block: 1.5px solid currentColor; position: relative;
    }
    .menu-icon::after {
        content: ''; position: absolute; inset: 50% 0 auto;
        border-top: 1.5px solid currentColor;
    }
    .mobile-toolbar {
        display: flex; justify-content: space-between;
        position: sticky; top: 50px; z-index: 1020;
        min-height: 41px; padding-inline: 8px;
        color: #e0eeea; background: #102e2c; border-bottom: 1px solid #31514b;
    }
    .mobile-control[aria-expanded="true"] { background: #244741; }
    .mobile-page-name {
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        align-self: center; font-size: .8rem; color: #d0e2de;
        margin-inline: 4px;
    }
    .mobile-chevron { width: 6px; height: 6px; border-right: 1px solid; border-bottom: 1px solid; transform: rotate(45deg); }
    .mobile-control[aria-expanded="true"] .mobile-chevron { transform: rotate(225deg); }
    .mobile-drawer[open] {
        display: block; position: fixed; inset: 0 auto 0 0; margin: 0;
        width: min(340px, calc(100vw - 38px)); height: 100dvh; max-height: none;
        padding: 0 16px 16px; border: 0; border-right: 1px solid #385953;
        color: #e0eeea; background: #102e2c; overflow-y: auto;
        overscroll-behavior: contain;
    }
    .mobile-drawer::backdrop { background: #10221ecc; }
    body:has(.mobile-drawer[open]) { overflow: hidden; }
    #mobile-tools[open] {
        inset: 0 0 0 auto; border-right: 0; border-left: 1px solid #385953;
    }
    .drawer-heading {
        display: flex; align-items: center; justify-content: space-between; gap: 8px;
        padding-block: 7px; border-bottom: 1px solid #385953;
        font-weight: 650;
    }
    .drawer-close { font-size: 1.5rem; font-weight: 400; }
    #mobile-navigation #pages {
        display: flex; flex-direction: column; gap: 0;
        padding: 8px 0; border-bottom: 1px solid #385953;
    }
    #mobile-navigation #pages > .nav-item { border-bottom: 1px solid #31514b; }
    #mobile-navigation #pages > .nav-item:last-child { border-bottom: 0; }
    #mobile-navigation #pages .nav-link { padding: 10px 8px; }
    #mobile-navigation #pages .dropdown-toggle { display: flex; align-items: center; justify-content: space-between; }
    #mobile-navigation #pages .dropdown-menu {
        position: static !important; transform: none !important; inset: auto !important;
        padding: 0 0 7px 8px; border: 0; background: transparent;
    }
    #mobile-navigation #pages .dropdown-menu .dropdown-item { color: #e0eeea; padding: 9px 10px; }
    #mobile-navigation #pages .dropdown-menu .dropdown-item:is(:hover, :focus, .active) { color: #133c34; }
    #mobile-tools #dashboard-tools, #mobile-tools nav {
        display: flex; align-items: flex-start; flex-direction: column; gap: 4px;
    }
    #mobile-tools #dashboard-tools a {
        min-height: 40px; display: inline-flex; align-items: center;
        padding-inline: 8px; font-size: .83rem; color: #d5e7e1;
    }
    #mobile-tools #dashboard-tools .default-data-download {
        margin-top: 6px; color: #155b4f;
    }
    .dashboard { grid-template-columns: minmax(0, 1fr); grid-template-rows: auto 1fr; }
    .analysis-sidebar {
        grid-area: 1 / 1; border-right: 0; border-bottom: 1px solid var(--line);
        padding: 13px 16px; display: none;
    }
    .dashboard.filters-open .analysis-sidebar { display: block; }
    .dashboard > .tab-content { grid-area: 2 / 1; }
    .chart-card .plotly-output { height: max(300px, calc(var(--chart-height) - 25px)); }
}
@media (max-width: 560px) {
    .dashboard > .tab-content { padding-inline: 12px; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .kpi { padding: 10px; }
    .kpi-label { font-size: .76rem; }
    .kpi .shiny-text-output, .kpi strong { overflow-wrap: anywhere; }
    .project-header h1 { font-size: clamp(1.4rem, 6vw, 1.85rem); }
    .chart-card .card-body { padding-inline: 3px; }
    .chart-footer { padding-inline: 10px; }
    .chart-download { min-height: 32px; }
}
/* Layout for the methodology reference. */
.dashboard:has(.tab-pane.active #research-brief) {
    --docs-bg: #152321; --docs-rail: #11201e; --docs-ink: #e6eee9;
    --docs-muted: #b3c5be; --docs-rule: #344945; --docs-link: #9ad5bf;
    background: var(--docs-bg); color: var(--docs-ink);
}
.dashboard:has(.tab-pane.active #research-brief) > .analysis-sidebar { display: none; }
.dashboard:has(.tab-pane.active #research-brief) > .tab-content { grid-column: 1 / -1; padding: 0; }
body:has(.tab-pane.active #research-brief) #mobile-filters { display: none; }
.docs-layout {
    display: grid;
    grid-template-columns: minmax(165px, 205px) minmax(0, 740px) minmax(135px, 190px);
    justify-content: center; align-items: start;
    gap: clamp(20px, 3vw, 46px); max-width: 1380px; margin-inline: auto;
    padding-inline: clamp(16px, 3vw, 38px);
}
.docs-side, .docs-toc { position: sticky; top: 20px; font-size: .86rem; }
.docs-side { padding: 28px 14px 22px 0; border-right: 1px solid var(--docs-rule); }
.docs-toc { margin-top: 36px; padding-left: 16px; border-left: 1px solid var(--docs-rule); }
.docs-side h2, .docs-toc h2 { margin: 0 0 12px; font: 650 .85rem/1.4 system-ui, sans-serif; }
.docs-side ul, .docs-toc ul, .docs-toc-mobile ul { list-style: none; margin: 0; padding: 0; }
.docs-side button, .docs-side a, .docs-toc a, .docs-toc-mobile a {
    display: block; padding: 5px 0; text-align: left; text-decoration: none;
    color: var(--docs-muted); background: none; border: 0; font: inherit;
}
.docs-side button:hover, .docs-side a:hover, .docs-toc a:hover, .docs-toc-mobile a:hover,
.docs-layout [aria-current] { color: var(--docs-link); }
.docs-side li + li { margin-top: 4px; }
.docs-side li:last-child { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--docs-rule); }
.docs-toc-mobile { display: none; }
#research-brief {
    min-width: 0; padding-block: clamp(24px, 4vw, 48px) 55px;
    font: .97rem/1.68 system-ui, sans-serif;
}
.brief-header { padding-bottom: 22px; border-bottom: 1px solid var(--docs-rule); }
.brief-header h1 {
    margin: 0 0 15px; font: 680 clamp(1.8rem, 3.4vw, 2.65rem)/1.15 system-ui, sans-serif;
    letter-spacing: -.025em;
}
.brief-byline { font-size: .84rem; color: var(--docs-muted); }
.brief-byline p { margin: 0; }
.brief-byline .brief-author { color: var(--docs-ink); font-weight: 650; }
.brief-body section { margin-top: 28px; }
.brief-body h2 { scroll-margin-top: 22px; }
.brief-body h2 { margin: 0 0 10px; font: 650 1.3rem/1.3 system-ui, sans-serif; }
.brief-body p { margin: 0 0 12px; }
.brief-body :is(p, dl, dd):last-child { margin-bottom: 0; }
.brief-tables { width: 100%; margin: 14px 0 0; border-collapse: collapse; font-size: .85rem; }
.brief-tables caption { caption-side: top; padding: 0 0 8px; color: var(--docs-muted); }
.brief-tables :is(th, td) { border: 1px solid var(--docs-rule); padding: 7px 9px; }
.brief-tables thead, .brief-tables tbody tr:nth-child(even) { background: #1c302b; }
.brief-tables tbody th { font-weight: 400; }
.brief-tables tr > :not(:first-child) { text-align: center; width: 14%; }
.brief-definitions { margin: 0 0 12px; }
.brief-definitions dt { font-weight: 650; }
.brief-definitions dd { margin-bottom: 11px; }
.brief-formula { display: block; color: var(--docs-link); margin: 2px 0; }
.brief-note { color: var(--docs-muted); font-size: .88rem; }
.brief-files dt { overflow-wrap: anywhere; }
.brief-references { padding-top: 18px; border-top: 1px solid var(--docs-rule); }
.brief-references ol { margin: 0; padding-left: 1.35em; }
#research-brief a { color: var(--docs-link); text-underline-offset: 2px; }
#ira-reference { scroll-margin-top: 110px; }
@media (max-width: 1100px) {
    .docs-layout { grid-template-columns: minmax(0, 740px) minmax(138px, 175px); }
    .docs-side { display: none; }
}
@media (max-width: 920px) {
    .docs-layout { grid-template-columns: minmax(0, 740px); }
    .docs-toc { display: none; }
    .docs-toc-mobile { display: block; margin-top: 16px; border-block: 1px solid var(--docs-rule); font-size: .85rem; }
    .docs-toc-mobile summary { padding-block: 9px; cursor: pointer; color: var(--docs-link); }
    .docs-toc-mobile ul { padding: 0 0 8px 13px; }
    .brief-body h2 { scroll-margin-top: 108px; }
}
@media print {
    body:has(.tab-pane.active #research-brief) { background: white; }
    body:has(.tab-pane.active #research-brief) :is(.topbar, .mobile-toolbar, .mobile-drawer),
    .dashboard:has(.tab-pane.active #research-brief) :is(#pages, .analysis-sidebar, .docs-side, .docs-toc, .docs-toc-mobile) {
        display: none;
    }
    .dashboard:has(.tab-pane.active #research-brief), .docs-layout {
        display: block; padding: 0; background: white; color: black;
        --docs-ink: black; --docs-muted: #333; --docs-rule: #aaa; --docs-link: #174a3c;
    }
    #research-brief { padding: 0; font-size: 11pt; }
    .brief-tables thead, .brief-tables tbody tr:nth-child(even) { background: white; }
    .brief-body h2, .brief-definitions dt { break-after: avoid; }
    .brief-header, .brief-tables tr { break-inside: avoid; }
}

"""

years = {
    str(year): f'{year} (provisional)' if year == 2023 else str(year)
    for year in totals['year']
}

project_title = 'Enhancing Motor Insurance Pricing Using Machine Learning Techniques in Kenya'

DOC_SECTIONS = (
    ('study-summary', 'Abstract'),
    ('market-data-sources', 'Data sources'),
    ('descriptive-methods', 'Descriptive methods'),
    ('policy-modelling', 'Policy-level modelling'),
    ('policy-datasets', 'Candidate policy datasets'),
    ('research-references', 'References'),
)


def docs_contents():
    return ui.tags.ul(*(ui.tags.li(ui.a(title, href=f'#{key}')) for key, title in DOC_SECTIONS))


research_brief = ui.tags.article(
    ui.tags.header(
        ui.h1('Data sources and methodology', id='research-title'),
        ui.div(
            ui.p('Valentino N. Achira', class_='brief-author'),
            ui.p('Jaramogi Oginga Odinga University of Science and Technology (JOOUST)'),
            ui.p('Registration number W132/G/9014/23'),
            class_='brief-byline',
        ),
        class_='brief-header',
    ),
    ui.tags.details(ui.tags.summary('On this page'), docs_contents(), class_='docs-toc-mobile'),
    ui.div(
        ui.tags.section(
            ui.h2('Abstract', id='study-summary'),
            ui.p(
                'This study examines motor insurance premiums and incurred claims in Kenya using '
                'published Insurance Regulatory Authority (IRA) figures for 2019–2023. The dashboard '
                'compares private and commercial motor business using gross direct premiums and '
                'loss ratios. A separate policy-level workflow fits a Generalized Linear Model, '
                'Random Forest and Gradient Boosting to estimate frequency, severity and pure premiums. '
                'Model evaluation requires a user-supplied policy-level dataset.'
            ),
            class_='brief-abstract',
        ),
        ui.tags.section(
            ui.h2('Data sources', id='market-data-sources'),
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
            ui.h2('Descriptive methods', id='descriptive-methods'),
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
            ui.h2('Policy-level modelling', id='policy-modelling'),
            ui.p(
                'The unit of analysis is a policy exposure period. Exposure is converted to years. '
                'Each model estimates annual claim frequency and expected claim severity. '
                'Their product gives expected loss per exposure year.'
            ),
            ui.tags.dl(
                ui.tags.dt('Generalized Linear Model (GLM)'),
                ui.tags.dd(
                    'Fit a regularized Poisson GLM to claim rates using exposure weights and a '
                    'regularized Gamma GLM to positive severity using claim-count weights. A '
                    'payment probability model adjusts expected severity when zero-cost claims occur.'
                ),
                ui.tags.dt('Random Forest and Gradient Boosting'),
                ui.tags.dd(
                    'Fit separate tree ensembles to exposure-weighted annual frequency and '
                    'claim-weighted severity. Use the same predictors and splits as the GLM.'
                ),
                class_='brief-definitions',
            ),
            ui.p(
                'Fit imputation, scaling and categorical encoding within each development fold. '
                'Use the lowest mean development CV RMSE to choose the default pricing model. '
                'Compare held-out RMSE for total claim cost during the exposure period alongside MAE, '
                'deviance, actual-to-expected ratios and paired bootstrap intervals. '
                'The supplied policy or policyholder identifier controls group splitting and resampling when available.'
            ),
        ),
        ui.tags.section(
            ui.h2('Candidate policy datasets', id='policy-datasets'),
            ui.tags.dl(
                ui.tags.dt('Kenyan_Motor_Insurance_2023_2024.csv'),
                ui.tags.dd('Requires verification of its origin and authenticity.'),
                ui.tags.dt('freMTPL2freq.csv'),
                ui.tags.dd('French motor policies for actuarial modelling demonstrations.'),
                class_='brief-definitions brief-files',
            ),
        ),
        ui.tags.section(
            ui.h2('References', id='research-references'),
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


documentation = ui.div(
    ui.tags.nav(
        ui.h2('Dashboard'),
        ui.tags.ul(*(
            ui.tags.li(ui.tags.button(title, type='button', data_docs_page=title))
            for title in ('Industry overview', 'Data management', 'Model comparison', 'Research findings')
        ), ui.tags.li(ui.span('Data sources and methodology', aria_current='page'))),
        class_='docs-side', aria_label='Dashboard pages',
    ),
    research_brief,
    ui.tags.nav(ui.h2('On this page'), docs_contents(), class_='docs-toc', aria_label='On this page'),
    class_='docs-layout',
)


def documentation_script():
    return ui.tags.script("""
        document.addEventListener("click", event => {
            const shortcut = event.target.closest("[data-docs-page]");
            if (shortcut) {
                const tab = [...document.querySelectorAll("#pages [data-value]")].find(
                    link => link.dataset.value === shortcut.dataset.docsPage
                );
                tab?.click();
                document.querySelector(".tab-pane.active")?.scrollIntoView({block: "start"});
            }
            const link = event.target.closest(".docs-toc a, .docs-toc-mobile a");
            if (link) {
                const details = link.closest("details");
                if (details) details.open = false;
                for (const item of document.querySelectorAll(".docs-toc a, .docs-toc-mobile a")) {
                    if (item.hash === link.hash) item.setAttribute("aria-current", "location");
                    else item.removeAttribute("aria-current");
                }
            }
        });
    """)


def mobile_navigation_script():
    return ui.tags.script("""
        document.addEventListener("DOMContentLoaded", () => {
            const compact = matchMedia("(max-width: 920px)");
            const drawer = document.getElementById("mobile-navigation");
            const toolsDrawer = document.getElementById("mobile-tools");
            const pages = document.getElementById("pages");
            const tools = document.getElementById("dashboard-tools");
            const dashboard = document.querySelector(".dashboard");
            const sidebar = document.getElementById("analysis-sidebar");
            const filterButton = document.getElementById("mobile-filters");
            const currentPage = document.querySelector(".mobile-page-name");

            function setFilters(open) {
                dashboard.classList.toggle("filters-open", open);
                filterButton.setAttribute("aria-expanded", String(open));
            }

            function adapt() {
                if (compact.matches) {
                    drawer.append(pages);
                    toolsDrawer.append(tools);
                } else {
                    if (drawer.open) drawer.close();
                    if (toolsDrawer.open) toolsDrawer.close();
                    dashboard.prepend(pages);
                    document.querySelector(".topbar .mobile-toggle").before(tools);
                    setFilters(false);
                }
            }

            function updatePage() {
                const active = pages.querySelector(".dropdown-item.active, .nav-link.active:not(.dropdown-toggle)");
                if (active) currentPage.textContent = active.textContent.trim();
            }

            function bindDrawer(dialog, afterOpen) {
                const button = document.querySelector(`[aria-controls="${dialog.id}"]`);
                const close = dialog.querySelector(".drawer-close");
                button.addEventListener("click", () => {
                    if (!compact.matches || dialog.open) return;
                    dialog.showModal();
                    button.setAttribute("aria-expanded", "true");
                    afterOpen?.();
                    close.focus();
                });
                close.addEventListener("click", () => dialog.close());
                dialog.addEventListener("click", event => {
                    if (event.target === dialog || event.target.closest('[data-bs-toggle="tab"]')) dialog.close();
                });
                dialog.addEventListener("close", () => button.setAttribute("aria-expanded", "false"));
            }

            bindDrawer(toolsDrawer);
            bindDrawer(drawer, () => {
                const active = pages.querySelector(".dropdown-item.active");
                const group = active?.closest(".dropdown")?.querySelector(".dropdown-toggle");
                if (group && !group.classList.contains("show")) bootstrap.Dropdown.getOrCreateInstance(group).show();
            });
            pages.addEventListener("shown.bs.tab", () => {
                updatePage();
                setFilters(false);
            });
            filterButton.addEventListener("click", () => setFilters(filterButton.getAttribute("aria-expanded") !== "true"));
            compact.addEventListener("change", adapt);
            adapt();
            updatePage();
        });
    """)


market_trend_pages = (
    'Industry overview', 'Motor insurance analysis', 'Premium trends', 'Claims analysis', 'Loss ratio analysis',
)
filter_pages = {
    'market-filters': (*market_trend_pages, 'Data explorer'),
    'class-filter': tuple(page for page in market_trend_pages if page != 'Motor insurance analysis') + ('Data explorer',),
    'motor-filter': ('Motor insurance analysis',),
    'trend-filter': market_trend_pages,
    'explorer-filters': ('Data explorer',),
    'upload-filters': ('Data management', 'Data cleaning'),
    'risk-factor-filter': ('Exploratory data analysis', 'Statistical tests', 'Frequency and severity'),
    'pricing-model-filter': ('Risk classification', 'Sensitivity analysis'),
}


def filter_visibility_css():
    rules = []
    for section, pages in filter_pages.items():
        tabs = ', '.join(f'[data-value="{page}"]' for page in pages)
        rules.append(f'.dashboard:has(.tab-pane.active:is({tabs})) #{section} {{ display: block; }}')
    return '\n'.join(rules)


app_ui = ui.page_fluid(
    chart_scripts(),
    mobile_navigation_script(),
    documentation_script(),
    ui.tags.style(CSS + filter_visibility_css()),
    ui.tags.header(
        ui.span('Motor Insurance Pricing Lab', class_='brand'),
        ui.div(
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
                aria_label='Project links',
            ),
            ui.download_button('default_data', 'Download data', class_='default-data-download'),
            id='dashboard-tools',
        ),
        ui.tags.button(ui.span(class_='menu-icon', aria_hidden='true'),
                       type='button', class_='mobile-toggle', aria_label='Open project links',
                       aria_controls='mobile-tools', aria_expanded='false'),
        class_='topbar',
    ),
    ui.div(
        ui.tags.button(ui.span(class_='menu-icon', aria_hidden='true'), 'Menu',
                       type='button', class_='mobile-control', aria_controls='mobile-navigation', aria_expanded='false'),
        ui.span('Industry overview', class_='mobile-page-name', aria_live='polite'),
        ui.tags.button('Filters', ui.span(class_='mobile-chevron', aria_hidden='true'),
                       id='mobile-filters', type='button', class_='mobile-control',
                       aria_controls='analysis-sidebar', aria_expanded='false'),
        class_='mobile-toolbar',
    ),
    ui.tags.dialog(
        ui.div(
            ui.span('Dashboard pages', id='drawer-title'),
            ui.tags.button('×', type='button', class_='drawer-close', aria_label='Close page menu'),
            class_='drawer-heading',
        ),
        id='mobile-navigation', class_='mobile-drawer', aria_labelledby='drawer-title',
    ),
    ui.tags.dialog(
        ui.div(
            ui.span('Project links', id='tools-title'),
            ui.tags.button('×', type='button', class_='drawer-close', aria_label='Close project links'),
            class_='drawer-heading',
        ),
        id='mobile-tools', class_='mobile-drawer', aria_labelledby='tools-title',
    ),
    ui.tags.main(
        ui.navset_tab(
            ui.nav_panel(
                'Industry overview',
                ui.tags.header(
                    ui.h1(project_title),
                    ui.p('Valentino N. Achira · W132/G/9014/23 · Actuarial Science · JOOUST'),
                    ui.div(ui.output_text('selected_period', inline=True), class_='selected-period'),
                    class_='project-header',
                ),
                ui.div(
                    tile('Industry gross premiums', 'gross'),
                    tile('Direct premiums', 'general'),
                    tile('Loss ratio', 'loss'),
                    tile('Share of general direct premiums', 'scope_share'),
                    class_='kpi-grid',
                ),
                ui.card(
                    ui.card_header('Research questions'),
                    ui.tags.ol(
                        ui.tags.li('Which factors are associated with motor claim frequency and severity?'),
                        ui.tags.li('How can GLM, Random Forest and Gradient Boosting estimate expected claims?'),
                        ui.tags.li('Which model performs best on held-out policies?'),
                        ui.tags.li('How can expected losses inform risk classification and premiums?'),
                    ),
                    class_='objectives',
                ),
                panel('Premiums by reporting year', 'industry_trend'),
                ui.div(
                    panel('Share of general direct premiums', 'motor_mix'),
                    panel('General insurance portfolio composition', 'market_treemap'),
                    class_='chart-grid',
                ),
                panel('Motor and other general direct premiums by year', 'portfolio_stack'),
            ),
            ui.nav_panel(
                'Motor insurance analysis',
                ui.h2('Private and commercial motor insurance'),
                ui.div(
                    tile('Motor direct premiums', 'motor_premium'),
                    tile('Motor incurred claims', 'motor_claims'),
                    tile('Motor loss ratio', 'motor_loss'),
                    tile('Motor share of general direct premiums', 'motor_share'),
                    class_='kpi-grid',
                ),
                ui.output_ui('motor_charts'),
                ui.output_ui('motor_interpretation'),
                ui.card(ui.card_header('Motor figures for the selected year'), ui.output_data_frame('motor_table')),
            ),
            ui.nav_menu(
                'IRA market data',
                ui.nav_panel(
                    'Premium trends',
                    ui.h2('Premium trends'),
                    panel('General insurance direct premium growth', 'premium_growth'),
                    panel('General insurance premiums by year', 'premium_trends'),
                    panel('Gross direct premiums by class', 'premium_classes', height='380px'),
                    ui.p('The dotted line marks the snapshot year when it falls within the trend period.', class_='note'),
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
                    panel('Classes in the selected year', 'class_chart', height='390px'),
                    ui.card(ui.card_header('Figures for the selected year'), ui.output_data_frame('class_table')),
                    ui.p('The table retains the negative incurred claims reported for some class-year combinations.', class_='note'),
                    ui.download_button('download', 'Download selected year as CSV'),
                ),
            ),
            *research_navigation(),
            ui.nav_panel(
                'Data sources and methodology',
                documentation,
            ),
            id='pages',
        ),
        ui.tags.aside(
            ui.h2('Analysis filters'),
            ui.tags.section(
                ui.input_select('year', 'Snapshot year', years, selected='2023'),
                ui.div(
                    ui.input_select(
                        'insurance_class', 'Insurance class',
                        {'': 'All insurance classes', **{name: name for name in sorted(report['class'].unique())}},
                    ),
                    id='class-filter',
                ),
                ui.div(
                    ui.input_select('motor_class', 'Motor class', {
                        '': 'Both motor classes', 'Motor Private': 'Motor private', 'Motor Commercial': 'Motor commercial',
                    }),
                    id='motor-filter',
                ),
                ui.div(
                    ui.input_select('trend_start', 'Trend start year', {year: year for year in years}),
                    ui.p(f'Trend charts extend through {max(years)}.', class_='note'),
                    id='trend-filter',
                ),
                ui.div(ui.input_select('metric', 'Measure to compare', METRICS), id='explorer-filters'),
                id='market-filters',
            ),
            ui.tags.section(
                ui.input_file('user_file', 'Upload tabular data', accept=list(UPLOAD_TYPES), multiple=False),
                ui.p('CSV, TSV, XLSX, JSON or JSON Lines · up to 10 MB.', class_='note mb-2'),
                ui.output_text('upload_status'),
                ui.output_ui('upload_controls'),
                id='upload-filters',
            ),
            policy_sidebar(),
            class_='analysis-sidebar',
            id='analysis-sidebar',
            aria_label='Analysis filters',
        ),
        class_='dashboard',
    ),
    title='Kenya Insurance Industry Research Dashboard',
)


def server(input, output, session):
    @render.download(filename='kenya_insurance_default_data.zip')
    def default_data():
        archive = BytesIO()
        with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as bundle:
            for name in ('ira_general_classes.csv', 'ira_industry_totals.csv'):
                bundle.write(BASE / name, arcname=name)
        yield archive.getvalue()

    def chart_output(producer):
        return register_chart(input, output, producer)

    @reactive.calc
    def scoped_report():
        name = input.insurance_class()
        return report.loc[report['class'].eq(name)] if name else report

    @reactive.calc
    def selected():
        data = scoped_report()
        return data.loc[data.year.eq(int(input.year()))].copy()

    @reactive.calc
    def total():
        return totals.loc[totals.year.eq(int(input.year()))].iloc[0]

    @reactive.calc
    def motor_report():
        data = report.loc[report['class'].str.startswith('Motor')]
        name = input.motor_class()
        return data.loc[data['class'].eq(name)] if name else data

    @reactive.calc
    def motors():
        data = motor_report()
        return data.loc[data.year.eq(int(input.year()))]

    @reactive.calc
    def general_series():
        if input.insurance_class():
            return scoped_report().set_index('year')[[G, N, C]]
        return totals.set_index('year')[
            ['general_direct_premium_kes_000', 'general_net_earned_kes_000', 'general_incurred_claims_kes_000']
        ].set_axis([G, N, C], axis='columns')

    @render.text
    def selected_period():
        scope = input.insurance_class() or 'All insurance classes'
        return f"Official IRA data · {years[input.year()]} · {scope}"

    @render.text
    def gross():
        return fmt(total()['industry_gross_premium_kes_000'])

    @render.text
    def general():
        return fmt(general_series().loc[int(input.year()), G])

    @render.text
    def loss():
        row = general_series().loc[int(input.year())]
        return f'{100 * row[C] / row[N]:.1f}%'

    @render.text
    def scope_share():
        return f"{100 * general_series().loc[int(input.year()), G] / total()['general_direct_premium_kes_000']:.1f}%"

    @render.text
    def motor_premium():
        return fmt(motors()[G].sum()) if not motors().empty else '—'

    @render.text
    def motor_claims():
        return fmt(motors()[C].sum()) if not motors().empty else '—'

    @render.text
    def motor_loss():
        data = motors()
        return f'{100 * data[C].sum() / data[N].sum():.1f}%' if not data.empty else '—'

    @render.text
    def motor_share():
        return f"{100 * motors()[G].sum() / total()['general_direct_premium_kes_000']:.1f}%" if not motors().empty else '—'

    @render.ui
    def motor_interpretation():
        data = motors().set_index('class')
        if data.empty:
            return ui.p('No motor figures are available for the selected year and class.', class_='note')
        if len(data) == 1:
            name = data.index[0]
            row = data.iloc[0]
            return ui.p(
                f'{name} recorded {fmt(row[G])} in direct premiums and a {row["loss_ratio"]:.1f}% loss ratio.',
                class_='note',
            )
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

    def annual(title, columns, unit, kind='line'):
        data = pd.DataFrame(columns).sort_index().loc[int(input.trend_start()):]
        name = data.columns[0]
        first, last = data[name].iloc[[0, -1]]
        start, end = data.index[[0, -1]]
        note = (
            f'{name} was {last:,.2f} {unit} in {end}.'
            if start == end else
            f'{name} changed by {last - first:+,.2f} {unit} from {start} to {end}, ending at {last:,.2f} {unit}.'
        )
        return series_chart(title, data.rename_axis('Reporting year').reset_index(), 'Reporting year', unit,
                            note, kind, **({'year': int(input.year())} if int(input.year()) >= start else {}))

    @chart_output
    def industry_trend():
        published = totals.set_index('year')
        return annual('Premiums by reporting year', {
            'Industry gross premiums': published['industry_gross_premium_kes_000'] / 1e6,
            'Direct premiums in scope': general_series()[G] / 1e6,
        }, 'KES billion')

    @chart_output
    def motor_mix():
        data = selected()
        if not input.insurance_class():
            data = data.loc[data['class'].str.startswith('Motor')]
        total_premium = total()['general_direct_premium_kes_000']
        display = pd.DataFrame({'Insurance class': [*data['class'], 'Remaining general insurance'],
                                'Direct premiums (KES billion)': [*data[G] / 1e6, (total_premium - data[G].sum()) / 1e6]})
        chart = donut('Share of general direct premiums', display, 'Insurance class', 'Direct premiums (KES billion)')
        if chart is not None:
            chart.interpretation = f'{", ".join(data["class"])} account for {data[G].sum() / total_premium:.1%} of published general direct premiums in {input.year()}.'
            chart.export_data = display.assign(**{'Share (%)': 100 * display.iloc[:, 1] / (total_premium / 1e6)})
        return chart

    @chart_output
    def market_treemap():
        frame = selected()
        listed = frame.loc[frame[G].gt(0), ['class', G]].sort_values(G, ascending=False)
        displayed = listed.rename(
            columns={'class': 'Insurance class', G: 'Direct premiums (KES billion)'}
        ).reset_index(drop=True)
        displayed['Direct premiums (KES billion)'] /= 1e6
        remainder = (total()['general_direct_premium_kes_000'] - listed[G].sum()) / 1e6
        if remainder > 0:
            displayed.loc[len(displayed)] = ['Remaining general insurance', remainder]
        leading = displayed.iloc[0]
        note = (f'{leading.iloc[0]} represents {leading.iloc[1] / displayed.iloc[:, 1].sum():.1%} of the displayed market '
                f'in {input.year()}. Each tile is sized by direct premiums.')
        return Chart('General insurance portfolio composition', displayed, '', '', note, 'treemap')

    @chart_output
    def portfolio_stack():
        market = totals.set_index('year')['general_direct_premium_kes_000']
        data = scoped_report()
        names = list(data['class'].unique()) if input.insurance_class() else ['Motor Private', 'Motor Commercial']
        major = data[data['class'].isin(names)].pivot(index='year', columns='class', values=G).reindex(market.index).fillna(0)
        columns = {name: major[name] / 1e6 for name in names}
        columns['Remaining general insurance'] = (market - major.sum(axis=1)).clip(lower=0) / 1e6
        chart = annual('Direct premium composition by reporting year', columns, 'KES billion', 'stack')
        year = int(chart.data.iloc[-1, 0])
        share = major.loc[year].sum() / market.loc[year]
        chart.interpretation = f'The highlighted classes account for {share:.1%} of published general direct premiums in {year}.'
        return chart

    def class_bars(metric):
        units = {'loss_ratio': 'Loss ratio (%)', 'market_share': 'Market share (%)'}
        label = units.get(metric, f'{METRICS[metric]} (KES billion)')
        data = selected().sort_values(metric, ascending=False)
        frame = pd.DataFrame({'Insurance class': data['class'], label: data[metric] / (1 if metric in units else 1e6)})
        best = frame.iloc[0]
        note = f'{best.iloc[0]} has the highest displayed {METRICS[metric].lower()} in {input.year()} at {best.iloc[1]:,.2f}'
        note += '%' if metric in units else ' KES billion'
        return horizontal_chart(f'{METRICS[metric]} by insurance class', frame, 'Insurance class', label, note + '.')

    @chart_output
    def premium_growth():
        return annual('General insurance direct premium growth', {
            'Direct premiums': general_series()[G] / 1e6,
        }, 'KES billion', 'area')

    @chart_output
    def premium_trends():
        series = general_series()
        return annual('Direct and earned premiums by reporting year', {
            'Gross direct premiums': series[G] / 1e6, 'Net earned premiums': series[N] / 1e6,
        }, 'KES billion')

    @chart_output
    def claims_trend():
        return annual('Incurred claims by reporting year', {'Incurred claims': general_series()[C] / 1e6}, 'KES billion')

    @chart_output
    def loss_trend():
        data = general_series()
        return annual('Loss ratio by reporting year', {'Loss ratio': 100 * data[C] / data[N]}, '%')

    @chart_output
    def premium_classes():
        return class_bars(G)

    @chart_output
    def claims_classes():
        return class_bars(C)

    @chart_output
    def loss_classes():
        return class_bars('loss_ratio')

    @chart_output
    def class_chart():
        return class_bars(input.metric())

    def motor_plot(metric, title, unit):
        data = motor_report()
        if data.empty:
            return
        groups = data.pivot(index='year', columns='class', values=metric)
        return annual(title, {name: groups[name] / (1e6 if metric == G else 1) for name in groups}, unit)

    @render.ui
    def motor_charts():
        if motors().empty:
            return
        return ui.TagList(
            ui.div(
                panel('Motor direct premiums by year', 'motor_trend'),
                panel('Motor loss ratios by year', 'motor_ratio'),
                class_='chart-grid',
            ),
            panel('Motor premiums and incurred claims', 'motor_premiums_claims'),
        )

    @chart_output
    def motor_trend():
        return motor_plot(G, 'Motor direct premiums by year', 'KES billion')

    @chart_output
    def motor_ratio():
        return motor_plot('loss_ratio', 'Motor loss ratios by year', '%')

    @chart_output
    def motor_premiums_claims():
        data = motors()
        if data.empty:
            return
        ratio = data[C].sum() / data[G].sum()
        frame = pd.DataFrame({'Motor class': data['class'], 'Direct premiums': data[G] / 1e6, 'Incurred claims': data[C] / 1e6})
        note = f'Incurred claims were {ratio:.1%} of direct premiums for the displayed motor classes in {input.year()}.'
        return series_chart('Motor premiums and incurred claims', frame, 'Motor class', 'KES billion', note, 'bar')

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
    def local_policy():
        path = next((candidate for candidate in POLICY_FALLBACKS if candidate.is_file()), None)
        if path is None:
            return None, 'Choose a tabular file to begin.'
        try:
            if path.stat().st_size > 10 * 1024 * 1024:
                return None, 'The local policy file exceeds the 10 MB limit.'
            data = pd.read_csv(path, nrows=100001)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            return None, 'Unable to read the local policy file. Upload a policy file to continue.'
        if data.empty or len(data) > 100000 or data.shape[1] > 200:
            return None, 'The local file must have 1–100,000 rows and at most 200 columns.'
        label = 'Bundled policy dataset' if path.parent == BASE else 'Local policy file'
        return data, f'{label} · {len(data):,} records.'

    @reactive.calc
    def upload_result():
        files = input.user_file()
        if not files:
            return local_policy()
        f = files[0]
        if f['size'] > 10 * 1024 * 1024:
            return None, 'File is too large. Maximum size is 10 MB.'
        try:
            data = read_upload(f['datapath'], Path(f['name']).suffix.lower())
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError):
            return None, 'Unable to parse this table. Check the file encoding, delimiter and contents.'
        except ValueError as error:
            return None, str(error)
        except Exception:
            return None, 'Unable to read this file. Check its format and contents.'
        return data, f"Loaded {f['name']} · {len(data):,} rows × {len(data.columns):,} columns."

    analysis_data = register_cleaning(input, upload_result)

    @reactive.calc
    def uploaded():
        d, _ = analysis_data()
        req(d is not None)
        return d

    @reactive.calc
    def filtered_upload():
        data = uploaded()
        column = input['upload_column']() if 'upload_column' in input else None
        term = (input['upload_match']() or '').strip() if 'upload_match' in input else ''
        if term and column in data:
            return data.loc[data[column].astype('string').str.contains(term, case=False, regex=False, na=False)]
        return data

    @render.text
    def upload_status(): return analysis_data()[1]
    @render.ui
    def upload_details():
        if analysis_data()[0] is None:
            return None
        return ui.TagList(
            ui.output_text('upload_scope'),

            ui.output_ui('upload_chart_panel'),
            ui.output_ui('upload_insurance'),
            ui.card(
                ui.card_header('First 1,000 rows'),
                ui.div(ui.output_data_frame('upload_table'), class_='table-scroll'),
            ),
            ui.card(
                ui.card_header('Numeric summary'),
                ui.div(ui.output_data_frame('upload_summary'), class_='table-scroll'),
            ),
            ui.download_button('upload_download', 'Download filtered rows as CSV'),
        )

    @render.text
    def upload_scope():
        data = filtered_upload()
        return (
            f'{len(data):,} of {len(uploaded()):,} rows · {data.shape[1]:,} columns · '
            f'{data.isna().sum().sum():,} missing cells · {data.duplicated().sum():,} duplicate rows'
        )

    @render.ui
    def upload_controls():
        if input.pages() != 'Data management':
            return
        d = uploaded()
        choices = list(d.columns)
        preferred = next((c for c in ['Annual_Premium_KES','Total_Claim_Amount_KES','Claims_Frequency'] if c in choices), choices[0])
        return ui.TagList(
            ui.input_select('upload_column', 'Column to chart and filter', choices, selected=preferred),
            ui.input_text('upload_match', 'Keep rows containing', placeholder='All values'),
        )

    @reactive.calc
    def upload_chart_data():
        data = filtered_upload()
        column = input['upload_column']() if 'upload_column' in input else None
        if column not in data:
            return None, None
        values = data[column].dropna()
        if pd.api.types.is_numeric_dtype(values):
            values = values[np.isfinite(values)]
        return column, values

    @render.ui
    def upload_chart_panel():
        name, values = upload_chart_data()
        if values is not None and not values.empty:
            return panel(f'Distribution of {name}', 'upload_plot')

    @chart_output
    def upload_plot():
        name, values = upload_chart_data()
        if values is None or values.empty:
            return
        if pd.api.types.is_numeric_dtype(values):
            return histogram(values, f'Distribution of {name}', name)
        counts = values.astype(str).value_counts().head(12).rename('Records').rename_axis(name).reset_index()
        note = f'{counts.iloc[0, 0]} occurs most often ({counts.iloc[0, 1]:,} of {len(values):,} nonmissing records). Showing up to 12 categories.'
        return horizontal_chart(f'Most frequent values of {name}', counts, name, 'Records', note)

    @render.ui
    def upload_insurance():
        d = filtered_upload()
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
        return render.DataGrid(filtered_upload().head(1000),filters=True,height='360px')

    @render.data_frame
    def upload_summary():
        d = filtered_upload().select_dtypes(include='number').replace([np.inf,-np.inf],np.nan)
        if d.shape[1] == 0:
            return render.DataGrid(pd.DataFrame({'Message':['No numeric columns found.']}))
        return render.DataGrid(d.describe().T.round(3).reset_index().rename(columns={'index':'Column'}),height='300px')

    @render.download(filename='uploaded_dataset.csv')
    def upload_download():
        yield safe_csv(filtered_upload())

    register_research(input, output, analysis_data, chart_output)

app = App(app_ui, server, static_assets={f'/{PLOTLY_ROUTE}': PLOTLY_ASSET})
