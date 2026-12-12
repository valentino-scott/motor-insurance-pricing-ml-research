"""Interactive and publication renderers fed by the same statistical data."""

from dataclasses import dataclass, field, replace
from functools import wraps
from io import BytesIO
from pathlib import Path
from textwrap import shorten, wrap

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import squarify
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from shiny import reactive, render, req, ui

from pricing_models import safe_csv

PALETTE = ('#127568', '#4b6289', '#9a632e', '#6e8680', '#795b77', '#a4504e', '#a1aaa9')
INK, GRID = '#203b3b', '#dce8e4'
SERIES_COLORS = {
    'GLM': PALETTE[0], 'Random Forest': PALETTE[1], 'Gradient Boosting': PALETTE[2],
    'Motor Commercial': PALETTE[0], 'Motor Private': PALETTE[1],
    'Remaining general insurance': PALETTE[3],
}
DIVERGING = ['#a4504e', '#ffffff', '#127568']


PLOTLY_ASSET = Path(plotly.__file__).resolve().parent / 'package_data' / 'plotly.min.js'
PLOTLY_ROUTE = 'pricing-assets/plotly.min.js'


def chart_scripts():
    return ui.TagList(
        ui.tags.script(src=PLOTLY_ROUTE, defer=True),
        ui.tags.script("""
            document.addEventListener("DOMContentLoaded", () => {
                const selector = "[data-plotly-figure]";
                const charts = new WeakMap();
                function visit(node, update) {
                    if (!(node instanceof Element)) return;
                    if (node.matches(selector)) update(node);
                    node.querySelectorAll(selector).forEach(update);
                }
                function mount(node) {
                    if (charts.has(node)) return;
                    const figure = JSON.parse(node.dataset.plotlyFigure);
                    const resize = new ResizeObserver(() => {
                        if (node._fullLayout && node.clientWidth > 0) Plotly.Plots.resize(node);
                    });
                    charts.set(node, resize);
                    Plotly.newPlot(node, figure.data, figure.layout, {
                        displaylogo: false,
                        scrollZoom: false,
                        modeBarButtonsToRemove: ["toImage"],
                    }).then(() => {
                        if (node.isConnected) resize.observe(node);
                        else Plotly.purge(node);
                    });
                }
                function unmount(node) {
                    charts.get(node)?.disconnect();
                    charts.delete(node);
                    if (node._fullLayout) Plotly.purge(node);
                }
                const observer = new MutationObserver(records => {
                    for (const record of records) {
                        record.removedNodes.forEach(node => visit(node, unmount));
                        record.addedNodes.forEach(node => visit(node, mount));
                    }
                });
                observer.observe(document.body, {childList: true, subtree: true});
                visit(document.body, mount);
            });
        """),
    )


@dataclass
class Chart:
    title: str
    data: pd.DataFrame
    x: str
    y: str
    interpretation: str
    kind: str = 'line'
    series: tuple = ()
    export_data: pd.DataFrame | None = None
    options: dict = field(default_factory=dict)

    def interactive(self):
        figure = go.Figure()
        draw(self, PlotlySurface(figure))
        figure.update_layout(
            template='plotly_white', autosize=True, margin=dict(l=14, r=14, t=12, b=14),
            font=dict(family='system-ui, sans-serif', size=12, color=INK),
            paper_bgcolor='white', plot_bgcolor='white',
            showlegend=len(self.series) > 1 or self.kind in ('donut', 'waterfall'),
            legend=dict(orientation='h', yanchor='top', y=-.26, x=0, font=dict(size=11), entrywidthmode='fraction'),
        )
        horizontal = self.kind in ('horizontal', 'lollipop')
        figure.update_xaxes(title=self.y if horizontal else self.x, automargin=True, gridcolor=GRID, zerolinecolor='#9caca9')
        figure.update_yaxes(title=self.x if horizontal else self.y, automargin=True, gridcolor=GRID, zerolinecolor='#9caca9')
        if self.options.get('percentage_x'):
            figure.update_xaxes(tickformat='.0%')
        if self.options.get('percentage_y'):
            figure.update_yaxes(tickformat='.0%')
        if self.x == 'Reporting year':
            figure.update_xaxes(dtick=1, tickformat='d')
        return figure

    def png(self):
        figure = Figure(figsize=(9, 5.5 if self.kind in ('horizontal', 'forest', 'lollipop', 'heatmap', 'violin', 'box') else 4.6), layout='constrained')
        ax = figure.add_subplot()
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#aabdb6')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, linewidth=.7)
        ax.tick_params(labelsize=9, colors=INK)
        ax.set(xlabel=self.x, ylabel=self.y)
        ax.set_title('\n'.join(wrap(self.title, 80)), loc='left', color=INK, fontsize=14, pad=14)
        draw(self, MatplotlibSurface(ax))
        if self.options.get('percentage_x') or self.options.get('percentage_y'):
            from matplotlib.ticker import PercentFormatter
            if self.options.get('percentage_x'):
                ax.xaxis.set_major_formatter(PercentFormatter(1))
            if self.options.get('percentage_y'):
                ax.yaxis.set_major_formatter(PercentFormatter(1))
        if self.x == 'Reporting year':
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(self.series) > 1 and self.kind not in ('forest', 'heatmap'):
            ax.legend(frameon=False, fontsize=9, loc='best')
        with BytesIO() as stream:
            figure.savefig(stream, format='png', dpi=220, facecolor='white')
            return stream.getvalue()


CHART_LABELS = {
    'line': 'Line', 'area': 'Area', 'bar': 'Columns', 'stack': 'Stacked columns',
    'horizontal': 'Horizontal bars', 'lollipop': 'Lollipop', 'donut': 'Donut',
    'treemap': 'Treemap', 'histogram': 'Histogram', 'frequency_polygon': 'Frequency line',
    'scatter': 'Scatter with reference lines', 'points': 'Scatter points',
    'step': 'Step curve', 'forest': 'Horizontal forest plot', 'forest_vertical': 'Vertical forest plot',
    'waterfall': 'Waterfall', 'heatmap': 'Heatmap', 'annotated': 'Annotated heatmap',
    'box': 'Box plot', 'violin': 'Violin plot', 'strip': 'Individual observations',
}


def chart_choices(chart):
    kind = chart.kind
    variants = {
        'line': ('area',) if len(chart.series) == 1 and chart.x == 'Reporting year' else ('step',),
        'area': ('line',), 'step': ('line',), 'bar': ('horizontal',), 'stack': ('bar',),
        'horizontal': ('bar', 'lollipop') if len(chart.series) == 1 else ('bar',),
        'lollipop': ('horizontal',), 'donut': ('horizontal',), 'treemap': ('horizontal',),
        'histogram': ('frequency_polygon',), 'scatter': ('points',), 'forest': ('forest_vertical',),
        'waterfall': ('bar',), 'heatmap': ('annotated',), 'violin': ('box',),
    }
    if kind == 'box':
        enough_variation = all(
            len(values) >= 5 and values.iloc[:, 1].nunique() > 1
            for _, values in chart.data.groupby(chart.data.columns[0])
        )
        variants['box'] = ('violin', 'strip') if enough_variation else ('strip',)
    return {name: CHART_LABELS[name] for name in (kind, *variants.get(kind, ()))}


def chart_variant(chart, selected):
    if selected == chart.kind or selected not in chart_choices(chart):
        return chart
    source = chart.export_data if chart.export_data is not None else chart.data
    if chart.kind in ('treemap', 'donut', 'waterfall'):
        x, y = chart.data.columns[:2]
        return replace(chart, x=x, y=y, kind=selected, series=(y,), export_data=source)
    if selected == 'points':
        return replace(chart, kind='scatter', series=chart.series[:1], export_data=source)
    if selected == 'strip':
        return replace(chart, kind='scatter', series=(chart.y,), export_data=source)
    if selected == 'frequency_polygon':
        selected = 'line'
    if selected == 'annotated':
        return replace(chart, options={**chart.options, 'annotated': True})
    if selected == 'forest_vertical':
        return replace(chart, x=chart.y, y=chart.x, kind=selected)
    return replace(chart, kind=selected, export_data=source)


def panel(title, output_id, height='340px'):
    return ui.card(
        ui.card_header(ui.span(title), ui.output_ui(f'{output_id}_types', class_='chart-type')),

        ui.output_ui(output_id, class_='plotly-output', style=f'--chart-height: {height};'),
        ui.div(
            ui.div(ui.output_text(f'{output_id}_interpretation'), class_='chart-interpretation note'),
            ui.div(
                ui.download_button(f'{output_id}_png', 'Download PNG', class_='chart-download', aria_label=f'Download {title} as PNG'),
                ui.download_button(f'{output_id}_csv', 'CSV data', class_='chart-download', aria_label=f'Download data for {title} as CSV'),
                class_='chart-actions',
            ),
            class_='chart-footer',
        ),
        class_='chart-card',
    )


def register_chart(input, output, producer):
    name = producer.__name__
    current = reactive.calc(producer)

    selector = f'{name}_type'

    def chart_types():
        chart = current()
        if chart is not None:
            choices = chart_choices(chart)
            with reactive.isolate():
                selected = input[selector]() if selector in input else chart.kind
            return ui.input_select(selector, 'Chart type', choices, selected=selected if selected in choices else chart.kind)

    def displayed():
        chart = current()
        req(chart is not None)
        selected = input[selector]() if selector in input else chart.kind
        return chart_variant(chart, selected)

    def widget():
        chart = displayed()
        return ui.div(
            data_plotly_figure=chart.interactive().to_json(),
            class_='plotly-figure', role='region', aria_label=chart.title,
        )

    def interpretation():
        chart = current()
        return chart.interpretation if chart is not None else ''

    def png():
        chart = displayed()
        yield chart.png()

    def csv():
        chart = current()
        req(chart is not None)
        yield safe_csv(chart.data if chart.export_data is None else chart.export_data)

    for suffix, function, decorator in (
        ('', widget, render.ui),
        ('_types', chart_types, render.ui),
        ('_interpretation', interpretation, render.text),
        ('_png', png, render.download(filename=f'{name.replace("_", "-")}.png', media_type='image/png')),
        ('_csv', csv, render.download(filename=f'{name.replace("_", "-")}.csv', media_type='text/csv')),
    ):
        function.__name__ = f'{name}{suffix}'
        output(id=function.__name__)(decorator(function))
    @wraps(producer)
    def chart():
        return current()
    return chart


def draw(chart, surface):
    kinds = {
        'donut': surface.donut, 'treemap': surface.treemap, 'heatmap': surface.heatmap,
        'box': surface.distribution, 'violin': surface.distribution, 'forest': surface.forest,
        'forest_vertical': surface.forest,
        'waterfall': surface.waterfall,
    }
    if chart.kind in kinds:
        kinds[chart.kind](chart)
    else:
        surface.series(chart)


def plotly_values(values):
    """Encode gaps as JSON null for the Shiny widget transport."""
    return values.astype(object).where(pd.notna(values), None).to_numpy().tolist()


def series_color(chart, name, index):
    if name == chart.options.get('reference'):
        return '#758884'
    return SERIES_COLORS.get(name, PALETTE[index % len(PALETTE)])


class PlotlySurface:
    def __init__(self, figure):
        self.figure = figure

    def series(self, chart):
        fig, kind, data = self.figure, chart.kind, chart.data
        x = data[chart.x].to_list()
        for i, name in enumerate(chart.series):
            color = series_color(chart, name, i)
            values = plotly_values(data[name])
            fmt = '%{y:.1%}' if chart.options.get('percentage_y') else '%{y:,.3~f}'
            if kind in ('bar', 'stack', 'histogram'):
                width = data['Bin width'].to_list() if kind == 'histogram' else None
                fig.add_bar(x=x, y=values, name=name, marker_color=color, width=width,
                            hovertemplate=f'{chart.x}: %{{x}}<br>{name}: {fmt}<extra>{chart.y}</extra>')
            elif kind in ('horizontal', 'lollipop'):
                if kind == 'lollipop':
                    segments_x, segments_y = [], []
                    for label, value in zip(x, values):
                        segments_x.extend([0, value, None])
                        segments_y.extend([label, label, None])
                    fig.add_scatter(x=segments_x, y=segments_y, mode='lines', line=dict(color=color, width=2),
                                    hoverinfo='skip', showlegend=False)
                    fig.add_scatter(x=values, y=x, mode='markers', name=name, marker=dict(color=color, size=9),
                                    hovertemplate=f'{chart.x}: %{{y}}<br>{name}: %{{x:,.3~f}}<extra></extra>')
                else:
                    fig.add_bar(x=values, y=x, orientation='h', name=name, marker_color=color,
                                hovertemplate=f'{chart.x}: %{{y}}<br>{name}: %{{x:,.3~f}}<extra></extra>')
                fig.update_yaxes(
                    autorange='reversed', tickmode='array',
                    tickvals=x, ticktext=[shorten(str(label), 26) for label in x],
                )
            else:
                dots = kind == 'scatter' and i == 0
                fig.add_scatter(
                    x=x, y=values, name=name, mode='markers' if dots else 'lines' if kind == 'step' or (kind == 'area' and len(x) > 1) else 'lines+markers',
                    line=dict(color=color, dash='dash' if name == chart.options.get('reference') else 'solid',
                              shape='hv' if kind == 'step' and name != chart.options.get('reference') else 'linear'),
                    connectgaps=chart.options.get('connectgaps', False),
                    marker=dict(color=color, size=6 if dots else 5, opacity=.46 if dots else 1),
                    fill='tozeroy' if kind == 'area' else None, fillcolor='rgba(18,117,104,0.20)' if kind == 'area' else None,
                    hovertemplate=f'{chart.x}: %{{x}}<br>{name}: {fmt}<extra>{chart.y}</extra>',
                )
        if kind in ('bar', 'stack', 'histogram', 'horizontal'):
            fig.update_layout(barmode='stack' if kind == 'stack' else 'group', bargap=.02 if kind == 'histogram' else .22)
        if 'year' in chart.options:
            fig.add_vline(x=chart.options['year'], line_color='#789088', line_dash='dot')

    def donut(self, chart):
        keys, values = chart.data.iloc[:, 0], chart.data.iloc[:, 1]
        self.figure.add_pie(labels=keys.to_list(), values=values.to_list(), hole=.57, sort=False,
                            marker=dict(colors=[SERIES_COLORS.get(label, PALETTE[i % len(PALETTE)]) for i, label in enumerate(keys)], line=dict(color='white', width=2)),
                            textinfo='percent', hovertemplate=f'%{{label}}<br>{chart.data.columns[1]} %{{value:,.2f}}<br>Share %{{percent}}<extra></extra>')

    def treemap(self, chart):
        labels, values = chart.data.iloc[:, 0], chart.data.iloc[:, 1]
        self.figure.add_treemap(labels=labels.to_list(), parents=[''] * len(labels), values=values.to_list(),
                                marker=dict(colors=[SERIES_COLORS.get(label, PALETTE[i % len(PALETTE)]) for i, label in enumerate(labels)]),
                                hovertemplate='%{label}<br>%{value:,.3f} KES billion<br>%{percentRoot}<extra></extra>')

    def heatmap(self, chart):
        matrix = chart.data.set_index('Variable')
        counts = chart.options['counts']
        self.figure.add_heatmap(x=matrix.columns.to_list(), y=matrix.index.to_list(), z=plotly_values(matrix),
                                customdata=counts, zmin=-1, zmax=1, colorscale=DIVERGING,
                                colorbar=dict(title='Correlation'), hoverongaps=False,
                                texttemplate='%{z:.2f}' if chart.options.get('annotated') else None,
                                hovertemplate='%{x} × %{y}<br>r = %{z:.3f}<br>Paired records %{customdata}<extra></extra>')
        self.figure.update_xaxes(tickmode='array', tickvals=matrix.columns.to_list(),
                                 ticktext=[shorten(str(label), 18) for label in matrix.columns], tickangle=-35)
        self.figure.update_yaxes(autorange='reversed', tickmode='array', tickvals=matrix.index.to_list(),
                                 ticktext=[shorten(str(label), 18) for label in matrix.index])

    def distribution(self, chart):
        group, values = chart.data.columns
        for i, (label, rows) in enumerate(chart.data.groupby(group, sort=False)):
            trace = go.Box if chart.kind == 'box' else go.Violin
            options = dict(boxpoints='outliers') if chart.kind == 'box' else dict(box_visible=True, meanline_visible=True, points=False)
            self.figure.add_trace(trace(
                y=rows[values].to_list(), name=str(label), marker_color=PALETTE[i % len(PALETTE)],
                hovertemplate=f'{label}<br>{values} %{{y:,.2f}}<extra></extra>', **options,
            ))

    def forest(self, chart):
        data = chart.data
        terms = data['Term'].to_list()
        errors = dict(type='data', symmetric=False, array=(data['Upper 95%'] - data['Coefficient']).to_list(),
                      arrayminus=(data['Coefficient'] - data['Lower 95%']).to_list(), color=PALETTE[1])
        vertical = chart.kind == 'forest_vertical'
        coefficients = data['Coefficient'].to_list()
        self.figure.add_scatter(
            x=terms if vertical else coefficients, y=coefficients if vertical else terms, mode='markers',
            marker=dict(color=PALETTE[0], size=8), **({'error_y': errors} if vertical else {'error_x': errors}),
            customdata=data[['Lower 95%', 'Upper 95%']].to_numpy(),
            hovertemplate=('%{x}<br>Estimate %{y:.4f}' if vertical else '%{y}<br>Estimate %{x:.4f}')
                          + '<br>95% CI [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<extra></extra>',
        )
        ticks = dict(tickmode='array', tickvals=terms, ticktext=[shorten(str(label), 26) for label in terms])
        if vertical:
            self.figure.add_hline(y=0, line_color='#789088', line_dash='dot')
            self.figure.update_xaxes(tickangle=-30, **ticks)
        else:
            self.figure.add_vline(x=0, line_color='#789088', line_dash='dot')
            self.figure.update_yaxes(autorange='reversed', **ticks)

    def waterfall(self, chart):
        labels, values = chart.data.iloc[:, 0], chart.data.iloc[:, 1]
        self.figure.add_waterfall(x=labels.to_list(), y=[*values.iloc[:-1], 0],
                                  measure=['relative'] * (len(values) - 1) + ['total'],
                                  increasing=dict(marker=dict(color=PALETTE[0])), totals=dict(marker=dict(color=PALETTE[1])),
                                  connector=dict(line=dict(color='#789088')), customdata=values.to_list(),
                                  hovertemplate='%{x}<br>KES %{customdata:,.2f} per year<extra></extra>')


class MatplotlibSurface:
    def __init__(self, ax):
        self.ax = ax

    def series(self, chart):
        ax, kind, data = self.ax, chart.kind, chart.data
        x = data[chart.x]
        numeric = pd.api.types.is_numeric_dtype(x)
        categories = list(dict.fromkeys(x)) if not numeric else []
        p = x.to_numpy() if numeric else pd.Categorical(x, categories=categories).codes
        width = .76 / max(1, len(chart.series))
        base = np.zeros(len(x))
        for i, name in enumerate(chart.series):
            values, color = data[name].to_numpy(), series_color(chart, name, i)
            if kind == 'stack':
                ax.bar(p, values, bottom=base, color=color, label=name, width=.72)
                base += values
            elif kind == 'bar':
                ax.bar(p + (i - (len(chart.series) - 1) / 2) * width, values, width=width, color=color, label=name)
            elif kind == 'histogram':
                ax.bar(p, values, width=data['Bin width'].to_numpy() * .98, color=color, label=name)
            elif kind == 'horizontal':
                ax.barh(p + (i - (len(chart.series) - 1) / 2) * width, values, color=color, label=name, height=width)
            elif kind == 'lollipop':
                ax.hlines(p, 0, values, color=color, linewidth=1.4)
                ax.scatter(values, p, color=color, s=25)
            elif kind == 'scatter' and i == 0:
                ax.scatter(p, values, color=color, s=14, alpha=.38, edgecolors='none', label=name)
            else:
                style = '--' if name == chart.options.get('reference') else '-'
                present = np.isfinite(values) if chart.options.get('connectgaps') else np.ones(len(p), dtype=bool)
                marker = 'o' if (kind == 'line' and len(p) <= 20) or len(p) == 1 else None
                ax.plot(p[present], values[present], color=color, linestyle=style, label=name,
                        marker=marker, markersize=3, linewidth=1.6,
                        drawstyle='steps-post' if kind == 'step' and style != '--' else 'default')
                if kind == 'area':
                    ax.fill_between(p, values, color=color, alpha=.20)
        if kind in ('horizontal', 'lollipop'):
            ax.set(xlabel=chart.y, ylabel=chart.x)
            ax.set_yticks(p, [shorten(str(label), 42) for label in x])
            ax.invert_yaxis()
            ax.grid(axis='y', visible=False)
            ax.grid(axis='x', color=GRID, linewidth=.7)
        elif not numeric:
            labels = [shorten(str(label), 32) for label in categories]
            angle = 24 if len(labels) > 4 or max(map(len, labels), default=0) > 13 else 0
            ax.set_xticks(np.arange(len(categories)), labels, rotation=angle, ha='right' if angle else 'center')
        if 'year' in chart.options:
            ax.axvline(chart.options['year'], color='#789088', linestyle=':', linewidth=1)

    def donut(self, chart):
        ax = self.ax
        data = chart.data
        wedges, _, _ = ax.pie(data.iloc[:, 1], startangle=90, counterclock=False, colors=[SERIES_COLORS.get(label, PALETTE[i % len(PALETTE)]) for i, label in enumerate(data.iloc[:, 0])],
                              autopct=lambda p: f'{p:.1f}%' if p >= 4 else '', pctdistance=.79,
                              textprops=dict(color=INK, fontsize=9),
                              wedgeprops=dict(width=.42, edgecolor='white'))
        ax.legend(wedges, data.iloc[:, 0], frameon=False, loc='center left', bbox_to_anchor=(1, .5), fontsize=9)

    def treemap(self, chart):
        ax, data = self.ax, chart.data
        colors = {label: SERIES_COLORS.get(label, PALETTE[i % len(PALETTE)]) for i, label in enumerate(data.iloc[:, 0])}
        ordered = data.sort_values(data.columns[1], ascending=False)
        rectangles = squarify.squarify(squarify.normalize_sizes(ordered.iloc[:, 1], 100, 64), 0, 0, 100, 64)
        for row, rect in zip(ordered.itertuples(index=False, name=None), rectangles):
            x, y, w, h = (rect[key] for key in ('x', 'y', 'dx', 'dy'))
            ax.add_patch(Rectangle((x, y), w, h, facecolor=colors[row[0]], edgecolor='white', linewidth=1.5))
            if w > 11 and h > 7:
                text = shorten(str(row[0]), max(6, int(w * .9)))
                ax.text(x + w / 2, y + h / 2, f'{text}\n{row[1]:.2f}', color='white', ha='center', va='center', fontsize=8)
        ax.set(xlim=(0, 100), ylim=(0, 64))
        ax.set_axis_off()

    def heatmap(self, chart):
        ax = self.ax
        data = chart.data.set_index('Variable')
        image = ax.imshow(data, vmin=-1, vmax=1, cmap=LinearSegmentedColormap.from_list('correlations', DIVERGING))
        labels = [shorten(str(name), 22) for name in data]
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha='right')
        ax.set_yticks(range(len(labels)), labels)
        ax.grid(False)
        ax.figure.colorbar(image, ax=ax, shrink=.86, label='Correlation')
        if chart.options.get('annotated'):
            for (row, column), value in np.ndenumerate(data.to_numpy()):
                if np.isfinite(value):
                    ax.text(column, row, f'{value:.2f}', ha='center', va='center',
                            color='white' if abs(value) > .63 else INK, fontsize=7)

    def distribution(self, chart):
        ax, data = self.ax, chart.data
        groups = list(data.groupby(data.columns[0], sort=False))
        values = [rows.iloc[:, 1].to_numpy() for _, rows in groups]
        if chart.kind == 'violin':
            parts = ax.violinplot(values, showmedians=True)
            for i, body in enumerate(parts['bodies']):
                body.set_facecolor(PALETTE[i % len(PALETTE)])
                body.set_alpha(.6)
        else:
            parts = ax.boxplot(values, patch_artist=True)
            for i, box in enumerate(parts['boxes']):
                box.set_facecolor(PALETTE[i % len(PALETTE)])
                box.set_alpha(.65)
        labels = [shorten(str(label), 22) for label, _ in groups]
        ax.set_xticks(np.arange(1, len(labels) + 1), labels, rotation=22, ha='right')

    def forest(self, chart):
        ax, data = self.ax, chart.data
        positions = np.arange(len(data))
        terms = [shorten(str(term), 35) for term in data['Term']]
        errors = [data['Coefficient'] - data['Lower 95%'], data['Upper 95%'] - data['Coefficient']]
        if chart.kind == 'forest_vertical':
            ax.errorbar(positions, data['Coefficient'], yerr=errors, fmt='o', color=PALETTE[0], capsize=3)
            ax.set_xticks(positions, terms, rotation=24, ha='right')
            ax.axhline(0, linestyle=':', color='#789088')
        else:
            ax.errorbar(data['Coefficient'], positions, xerr=errors, fmt='o', color=PALETTE[0], capsize=3)
            ax.set_yticks(positions, terms)
            ax.invert_yaxis()
            ax.axvline(0, linestyle=':', color='#789088')

    def waterfall(self, chart):
        labels, amounts = chart.data.iloc[:, 0], chart.data.iloc[:, 1].to_numpy()
        bottoms = np.r_[0, amounts[:-2].cumsum(), 0]
        p = np.arange(len(amounts))
        self.ax.bar(p, amounts, bottom=bottoms, color=[PALETTE[0]] * (len(p) - 1) + [PALETTE[1]], width=.63)
        for i, total in enumerate(amounts[:-1].cumsum()):
            self.ax.hlines(total, i + .32, i + .68, colors='#789088', linewidth=1)
        self.ax.set_xticks(p, labels, rotation=18, ha='right')


def series_chart(title, frame, x, y, interpretation, kind='line', series=None, **options):
    if series is None:
        series = [name for name in frame if name != x]
    return Chart(title, frame, x, y, interpretation, kind, tuple(series), options=options)


def horizontal_chart(title, data, category, metric, interpretation=None, kind='horizontal'):
    first = data.loc[data[metric].idxmax()] if not data.empty else None
    note = interpretation if interpretation is not None else (
        f'{first[category]} has the highest displayed value at {first[metric]:,.2f} {metric}.'
        if first is not None else 'The current selection contains no comparable records.'
    )
    chart = series_chart(title, data, category, metric, note, kind, [metric])
    return chart


def histogram(values, title, unit, count_label='Records'):
    values = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    q1, median, q3 = values.quantile([.25, .5, .75])
    span = values.max() - values.min()
    fd_width = 2 * (q3 - q1) / np.cbrt(len(values))
    bins = int(np.clip(np.ceil(span / fd_width), 1, 50)) if fd_width > 0 else int(np.ceil(np.log2(len(values)) + 1))
    counts, edges = np.histogram(values.to_numpy(), bins=bins)
    center = (edges[1:] + edges[:-1]) / 2
    data = pd.DataFrame({unit: center, count_label: counts, 'Bin width': np.diff(edges),
                         'Lower edge': edges[:-1], 'Upper edge': edges[1:]})
    note = f'Across {len(values):,} records the median was {median:,.2f}, with the middle 50% between {q1:,.2f} and {q3:,.2f} ({unit}).'
    return series_chart(title, data, unit, count_label, note, 'histogram', [count_label])


def donut(title, data, label, value):
    rows = data.loc[data[value].gt(0), [label, value]].reset_index(drop=True)
    if rows.empty:
        return None
    lead = rows.loc[rows[value].idxmax()]
    note = f'{lead[label]} accounts for {lead[value] / rows[value].sum():.1%} of the displayed total ({value}).'
    return Chart(title, rows, '', '', note, 'donut')
