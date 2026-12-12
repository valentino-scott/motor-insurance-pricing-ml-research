"""User-controlled cleaning for tabular uploads."""

import csv
import json
from pathlib import Path

import pandas as pd
from shiny import reactive, render, req, ui

from pricing_models import safe_csv


UPLOAD_TYPES = ('.csv', '.tsv', '.xlsx', '.json', '.jsonl', '.ndjson')
MAX_ROWS = 100_000
MAX_COLUMNS = 200


def read_upload(path, extension):
    """Read one flat table without requiring insurance-specific columns."""
    if extension in ('.csv', '.tsv'):
        with open(path, 'rb') as stream:
            prefix = stream.read(4)
        encodings = ('utf-16',) if prefix.startswith((b'\xff\xfe', b'\xfe\xff')) else ('utf-8-sig', 'cp1252')
        for encoding in encodings:
            try:
                with open(path, encoding=encoding, newline='') as stream:
                    separator = '\t' if extension == '.tsv' else ','
                    if extension == '.csv':
                        sample = stream.read(8192)
                        stream.seek(0)
                        try:
                            separator = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
                        except csv.Error:
                            pass
                    data = pd.read_csv(stream, sep=separator, nrows=MAX_ROWS + 1,
                                       keep_default_na=False, na_values=[''])
                break
            except UnicodeDecodeError:
                if encoding == encodings[-1]:
                    raise
        if not isinstance(data.index, pd.RangeIndex):
            raise ValueError('Check that each row has the same number of fields as the header.')
    elif extension == '.xlsx':
        data = pd.read_excel(path, engine='openpyxl', nrows=MAX_ROWS + 1,
                             keep_default_na=False, na_values=[''])
    elif extension in ('.json', '.jsonl', '.ndjson'):
        with Path(path).open(encoding='utf-8-sig') as stream:
            if extension == '.json':
                records = json.load(stream)
            else:
                records = []
                for line in stream:
                    if line.strip():
                        records.append(json.loads(line))
                        if len(records) > MAX_ROWS:
                            break
        if not isinstance(records, list) or any(
            not isinstance(row, dict) or any(isinstance(value, (dict, list)) for value in row.values())
            for row in records
        ):
            raise ValueError('Use flat JSON objects with scalar values, one per line for JSON Lines.')
        if len(records) > MAX_ROWS or len({key for row in records for key in row}) > MAX_COLUMNS:
            raise ValueError('Maximum: 100,000 rows and 200 columns.')
        data = pd.DataFrame.from_records(records)
    else:
        raise ValueError('Choose CSV, TSV, XLSX, JSON or JSON Lines.')
    if data.empty:
        raise ValueError('The file has no data rows.')
    if len(data) > MAX_ROWS or data.shape[1] > MAX_COLUMNS:
        raise ValueError('Maximum: 100,000 rows and 200 columns.')
    data.columns = data.columns.map(str)
    return data


def cleaning_page():
    return ui.nav_panel(
        'Data cleaning',
        ui.h2('Data cleaning'),
        ui.p('Upload a tabular file in Filters. Excel uses the first sheet. JSON must contain flat records.', class_='note'),
        ui.output_ui('cleaning_options'),
        ui.output_text('cleaning_status'),
        ui.output_ui('cleaning_results'),
    )


def clean_table(raw, *, trim, markers, numeric, remove_duplicates, drop_empty, required, fill, replacement):
    data = raw.copy()
    audit = []
    before = int(data.isna().sum().sum())
    text = data.select_dtypes(include=['object', 'string']).columns
    marked = {item.strip().casefold() for item in markers.split(',') if item.strip()}
    for column in text:
        series = data[column]
        if trim:
            series = series.map(lambda value: value.strip() if isinstance(value, str) else value)
        if marked or trim:
            series = series.mask(series.map(
                lambda value: isinstance(value, str) and
                ((trim and not value.strip()) or value.strip().casefold() in marked)
            ))
        data[column] = series
    audit.append(('Missing cells after text cleanup', int(data.isna().sum().sum())))
    for column in numeric:
        values = pd.to_numeric(data[column], errors='coerce').replace([float('inf'), float('-inf')], float('nan'))
        audit.append((f'Invalid values converted to missing in {column}', int((data[column].notna() & values.isna()).sum())))
        data[column] = values

    for column in fill:
        missing_count = int(data[column].isna().sum())
        if not missing_count:
            audit.append((f'Missing cells filled in {column}', 0))
            continue
        if pd.api.types.is_datetime64_any_dtype(data[column]):
            value = pd.to_datetime(replacement, errors='coerce')
            if pd.isna(value):
                raise ValueError(f'Enter a valid date or timestamp to fill missing values in {column}.')
        elif pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column]):
            value = pd.to_numeric(replacement, errors='coerce')
            if pd.isna(value) or not float('-inf') < value < float('inf'):
                raise ValueError(f'Enter a finite number to fill missing values in {column}.')
            # A decimal replacement may require widening an integer column.
            if pd.api.types.is_integer_dtype(data[column]) and not float(value).is_integer():
                data[column] = data[column].astype(float)
        elif pd.api.types.is_bool_dtype(data[column]):
            if replacement.casefold() not in ('true', 'false'):
                raise ValueError(f'Enter true or false to fill missing values in {column}.')
            value = replacement.casefold() == 'true'
        else:
            value = replacement
        audit.append((f'Missing cells filled in {column}', missing_count))
        data[column] = data[column].fillna(value)

    def remove(label, operation):
        nonlocal data
        remaining = operation(data)
        audit.append((label, len(data) - len(remaining)))
        data = remaining

    if drop_empty:
        remove('Blank rows removed', lambda rows: rows.dropna(how='all'))
    if required:
        remove('Rows missing required values removed', lambda rows: rows.dropna(subset=required))
    if remove_duplicates:
        remove('Duplicate rows removed', lambda rows: rows.drop_duplicates())
    audit += [('Rows after cleaning', len(data)), ('Missing cells after cleaning', int(data.isna().sum().sum()))]
    columns = pd.DataFrame({
        'Column': raw.columns, 'Original type': raw.dtypes.astype(str).to_numpy(),
        'Cleaned type': data.dtypes.astype(str).to_numpy(),
        'Original missing': raw.isna().sum().to_numpy(), 'Cleaned missing': data.isna().sum().to_numpy(),
    })
    changes = pd.DataFrame([('Original rows', len(raw)), ('Original missing cells', before), *audit], columns=['Check', 'Count'])
    return data.reset_index(drop=True), changes, columns


def register_cleaning(input, upload_result):
    def value(name, default=None):
        return input[name]() if name in input else default

    @render.ui
    def cleaning_options():
        raw, _ = upload_result()
        if raw is None:
            return
        columns = list(raw.columns)
        return ui.card(
            ui.card_header('Cleaning rules'),
            ui.div(
                ui.tags.fieldset(
                    ui.tags.legend('Standardize values'),
                    ui.input_checkbox('clean_trim', 'Trim text and treat blank text as missing', False),
                    ui.input_text('clean_markers', 'Other missing-value markers', placeholder='e.g. unknown, -999'),
                    ui.input_selectize('clean_numeric', 'Columns to convert to numbers', columns, multiple=True),
                ),
                ui.tags.fieldset(
                    ui.tags.legend('Fill missing values'),
                    ui.input_selectize('clean_fill', 'Columns to fill', columns, multiple=True),
                    ui.input_text('clean_replacement', 'Replacement value'),
                ),
                ui.tags.fieldset(
                    ui.tags.legend('Remove rows'),
                    ui.input_checkbox('clean_duplicates', 'Remove identical rows', False),
                    ui.input_checkbox('clean_empty', 'Remove completely blank rows', False),
                    ui.input_selectize('clean_required', 'Columns that require a value', columns, multiple=True),
                ),
                class_='research-form cleaning-form',
            ),
            ui.input_checkbox('clean_use', 'Use cleaned data in the analysis pages', False),
            ui.p('Filling runs before row removal. Rule changes update the preview. The original upload stays available.', class_='note mb-0'),
        )

    @reactive.calc
    def result():
        raw, _ = upload_result()
        if raw is None:
            return None, 'Upload a dataset to begin.'
        groups = {
            field: [name for name in value(f'clean_{field}', ()) or () if name in raw]
            for field in ('numeric', 'required', 'fill')
        }
        try:
            cleaned = clean_table(
                raw, trim=bool(value('clean_trim')), markers=value('clean_markers', '') or '',
                **groups, remove_duplicates=bool(value('clean_duplicates')), drop_empty=bool(value('clean_empty')),
                replacement=value('clean_replacement', '') or '',
            )
        except (ValueError, TypeError, OverflowError) as error:
            return None, str(error)
        data = cleaned[0]
        return cleaned, f'{len(data):,} of {len(raw):,} rows retained.'

    active_file = reactive.Value(None)

    @reactive.effect
    @reactive.event(input.clean_use, ignore_none=False)
    def choose_analysis_source():
        active_file.set(upload_result()[0] if value('clean_use', False) else None)

    @reactive.calc
    def analysis_data():
        raw, message = upload_result()
        if raw is not None and active_file() is raw:
            cleaned, message = result()
            if cleaned is None:
                return None, f'Cleaned data unavailable. {message}'
            data = cleaned[0]
            return data, f'Using cleaned data · {len(data):,} rows.'
        return raw, message

    @render.text
    def cleaning_status():
        return result()[1]

    @render.ui
    def cleaning_results():
        if result()[0] is None:
            return
        return ui.TagList(
            ui.card(ui.card_header('Cleaning audit'), ui.output_data_frame('cleaning_audit')),
            ui.card(ui.card_header('Column checks'), ui.div(ui.output_data_frame('cleaning_columns'), class_='table-scroll')),
            ui.card(ui.card_header('Cleaned preview'), ui.div(ui.output_data_frame('cleaning_preview'), class_='table-scroll')),
            ui.download_button('cleaning_csv', 'Download cleaned CSV'),
            ui.download_button('cleaning_audit_csv', 'Download audit CSV'),
        )

    @render.data_frame
    def cleaning_audit():
        cleaned, _ = result()
        req(cleaned is not None)
        return render.DataGrid(cleaned[1])

    @render.data_frame
    def cleaning_columns():
        cleaned, _ = result()
        req(cleaned is not None)
        return render.DataGrid(cleaned[2], filters=True, height='270px')

    @render.data_frame
    def cleaning_preview():
        cleaned, _ = result()
        req(cleaned is not None)
        return render.DataGrid(cleaned[0].head(1000), filters=True, height='340px')

    @render.download(filename='cleaned_dataset.csv')
    def cleaning_csv():
        cleaned, _ = result()
        if cleaned is not None:
            yield safe_csv(cleaned[0])

    @render.download(filename='cleaning_audit.csv')
    def cleaning_audit_csv():
        cleaned, _ = result()
        if cleaned is not None:
            yield safe_csv(cleaned[1])

    return analysis_data
