"""Bounded CSV and XLSX ingestion for the dataset workspace."""

import csv
import io
from pathlib import Path
import re
from xml.parsers import expat
from zipfile import ZipFile

import pandas as pd


MAX_FILE_SIZE_MB = 20
MAX_FILE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLUMNS = 100
MAX_CELLS = 500_000
MAX_CELL_CHARACTERS = 32_767
MAX_HEADER_CHARACTERS = 256
MAX_CSV_RECORD_CHARACTERS = 512 * 1024
MAX_XLSX_EXPANDED_BYTES = 40 * 1024 * 1024
MAX_XLSX_ENTRIES = 128
_CELL_REFERENCE = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")


class DatasetError(ValueError):
    """An ingestion error whose message is suitable for the workspace."""


def _headers(values):
    headers = ["" if value is None else str(value).strip() for value in values]
    if not headers or not all(headers):
        raise DatasetError("Every column must have a non-empty header.")
    if len(headers) > MAX_COLUMNS:
        raise DatasetError(f"Use at most {MAX_COLUMNS} columns.")
    if any(len(header) > MAX_HEADER_CHARACTERS for header in headers):
        raise DatasetError(f"Use headers up to {MAX_HEADER_CHARACTERS} characters.")
    if len(set(headers)) != len(headers):
        raise DatasetError("The dataset contains duplicate column names.")
    return headers


def _check_shape(rows, columns):
    if rows > MAX_ROWS or columns > MAX_COLUMNS or rows * columns > MAX_CELLS:
        raise DatasetError(
            f"Use at most {MAX_ROWS:,} data rows, {MAX_COLUMNS} columns "
            f"and {MAX_CELLS:,} data cells."
        )


def _read_csv(content):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")

    if "\x00" in text:
        raise DatasetError("CSV files must contain plain text.")
    with io.StringIO(text, newline="") as source:
        record_size = 0

        def bounded_lines():
            nonlocal record_size
            while line := source.readline(MAX_CSV_RECORD_CHARACTERS + 1):
                record_size += len(line)
                if record_size > MAX_CSV_RECORD_CHARACTERS:
                    raise DatasetError("A CSV record exceeds the record size limit.")
                yield line

        reader = csv.reader(bounded_lines(), strict=True)
        headers = None
        rows = 0
        for row in reader:
            record_size = 0
            if not row:
                continue
            if headers is None:
                headers = _headers(row)
                continue
            rows += 1
            _check_shape(rows, len(headers))
            if len(row) != len(headers):
                raise DatasetError("Each CSV record must match the header width.")
            if any(len(value) > MAX_CELL_CHARACTERS for value in row):
                raise DatasetError("A CSV field exceeds the cell text limit.")

        if headers is None:
            raise DatasetError("The dataset must contain at least one data row.")
        source.seek(0)
        return pd.read_csv(source, header=0, names=headers, nrows=MAX_ROWS + 1)


def _check_xlsx_xml(member):
    parser = expat.ParserCreate(namespace_separator=" ")
    max_row = 0
    max_column = 0
    is_worksheet = False
    row_number = 0
    column_number = 0
    text_length = 0
    in_cell_text = False

    def reject_doctype(*args):
        raise DatasetError("Workbook XML declarations with a DTD are unsupported.")

    def start_element(name, attributes):
        nonlocal max_row, max_column, is_worksheet, row_number, column_number
        nonlocal in_cell_text, text_length
        tag = name.rsplit(" ", 1)[-1]
        in_cell_text = tag in {"t", "v"}
        text_length = 0
        if tag == "worksheet":
            is_worksheet = True
        if not is_worksheet:
            return
        if tag == "row":
            row = attributes.get("r", str(row_number + 1))
            if len(row) > 7 or not row.isascii() or not row.isdecimal():
                raise DatasetError("The workbook contains invalid row references.")
            if int(row) <= row_number:
                raise DatasetError("Worksheet rows must be in order.")
            row_number = int(row)
            column_number = 0
            max_row = max(max_row, row_number)
        if tag == "c" and "r" in attributes:
            match = _CELL_REFERENCE.fullmatch(attributes["r"])
            if match is None:
                raise DatasetError("The workbook contains invalid cell references.")
            letters, row = match.groups()
            column = 0
            for letter in letters:
                column = column * 26 + ord(letter) - ord("A") + 1
            if int(row) != row_number or column <= column_number:
                raise DatasetError("Worksheet cells must be in row and column order.")
            column_number = column
        elif tag == "c":
            column_number += 1
        max_column = max(max_column, column_number)
        _check_shape(max(0, max_row - 1), max_column)

    def read_text(value):
        nonlocal text_length
        if not in_cell_text:
            return
        text_length += len(value)
        if text_length > MAX_CELL_CHARACTERS:
            raise DatasetError("Workbook XML exceeds the cell text limit.")

    def end_element(name):
        nonlocal in_cell_text
        in_cell_text = False

    parser.EndElementHandler = end_element
    parser.CharacterDataHandler = read_text
    parser.StartDoctypeDeclHandler = reject_doctype
    parser.StartElementHandler = start_element
    parser.ParseFile(member)


def _read_xlsx(content):
    source = io.BytesIO(content)
    with ZipFile(source) as archive:
        entries = archive.infolist()
        if (
            len(entries) > MAX_XLSX_ENTRIES
            or sum(entry.file_size for entry in entries) > MAX_XLSX_EXPANDED_BYTES
        ):
            raise DatasetError("The workbook exceeds the spreadsheet expansion limit.")
        if len({entry.filename for entry in entries}) != len(entries):
            raise DatasetError("The workbook contains duplicate archive entries.")
        for entry in entries:
            if entry.is_dir():
                continue
            if not entry.filename.lower().endswith((".xml", ".rels")):
                raise DatasetError("Use a tabular XLSX without embedded files or images.")
            with archive.open(entry) as member:
                _check_xlsx_xml(member)

    source.seek(0)
    with pd.ExcelFile(source, engine="openpyxl", engine_kwargs={"keep_links": False}) as workbook:
        if not workbook.sheet_names:
            raise DatasetError("The workbook must contain a worksheet.")
        sheet = workbook.book[workbook.sheet_names[0]]
        sheet.reset_dimensions()
        raw_headers = list(next(sheet.values, ()))
        while raw_headers and raw_headers[-1] is None:
            raw_headers.pop()
        headers = _headers(raw_headers)
        data = pd.read_excel(workbook, header=0, nrows=MAX_ROWS + 1)
        if len(data.columns) != len(headers):
            raise DatasetError("Every column must have a non-empty header.")
        data.columns = headers
        return data


def load_dataset(uploaded_file):
    """Read one CSV or the first worksheet of an XLSX upload."""

    if uploaded_file is None:
        raise DatasetError("Choose a dataset to upload.")
    if uploaded_file.size > MAX_FILE_BYTES:
        raise DatasetError(f"Use a file up to {MAX_FILE_SIZE_MB} MB.")
    extension = Path(uploaded_file.name).suffix.lower()
    if extension not in {".csv", ".xlsx"}:
        raise DatasetError("Choose a CSV or XLSX file.")

    try:
        uploaded_file.seek(0)
        content = uploaded_file.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise DatasetError(f"Use a file up to {MAX_FILE_SIZE_MB} MB.")
        data = _read_csv(content) if extension == ".csv" else _read_xlsx(content)
    except DatasetError:
        raise
    except Exception:
        raise DatasetError("The file could not be read. Check that it is a valid CSV or XLSX file.") from None

    if data.empty:
        raise DatasetError("The dataset must contain at least one data row.")
    _check_shape(*data.shape)
    return data
