import io
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook

from src.data_loader import DatasetError, load_dataset


class Upload(io.BytesIO):
    def __init__(self, name, content):
        super().__init__(content)
        self.name = name
        self.size = len(content)


def xlsx_upload(headers=("Usage", "Plan"), row=(12, "Pro")):
    workbook = Workbook()
    workbook.active.append(headers)
    workbook.active.append(row)
    second_sheet = workbook.create_sheet("Other")
    second_sheet.append(["Excluded"])
    second_sheet.append([1])
    buffer = io.BytesIO()
    workbook.save(buffer)
    return Upload("synthetic.xlsx", buffer.getvalue())


class DatasetLoaderTests(unittest.TestCase):
    def test_csv_reads_quoted_headers_and_multiline_values(self):
        upload = Upload("sample.CSV", b'" Usage, monthly ",Plan\n12,"Pro\nPlus"\n')
        upload.seek(5)
        data = load_dataset(upload)
        self.assertEqual(data.columns.tolist(), ["Usage, monthly", "Plan"])
        self.assertEqual(data.iloc[0].tolist(), [12, "Pro\nPlus"])

    def test_csv_accepts_cp1252(self):
        upload = Upload("sample.csv", "Usage,Plan\n12,Pr?\n".encode("cp1252"))
        self.assertEqual(load_dataset(upload).at[0, "Plan"], "Pr?")

    def test_xlsx_reads_first_worksheet(self):
        data = load_dataset(xlsx_upload())
        self.assertEqual(data.columns.tolist(), ["Usage", "Plan"])
        self.assertEqual(data.iloc[0].tolist(), [12, "Pro"])

    def test_csv_rejects_raw_and_trimmed_duplicate_headers(self):
        for header in (b"Usage,Usage", b"Usage, Usage "):
            with self.subTest(header=header), self.assertRaisesRegex(DatasetError, "duplicate"):
                load_dataset(Upload("sample.csv", header + b"\n10,12\n"))

    def test_xlsx_rejects_raw_and_trimmed_duplicate_headers(self):
        for headers in (("Usage", "Usage"), ("Usage", " Usage ")):
            with self.subTest(headers=headers), self.assertRaisesRegex(DatasetError, "duplicate"):
                load_dataset(xlsx_upload(headers))

    def test_rejects_blank_headers(self):
        uploads = (
            Upload("sample.csv", b",Plan\n10,Pro\n"),
            xlsx_upload((None, "Plan")),
        )
        for upload in uploads:
            with self.subTest(ext=upload.name), self.assertRaisesRegex(DatasetError, "non-empty header"):
                load_dataset(upload)

    def test_invalid_files_return_safe_errors(self):
        inputs = (
            Upload("sample.txt", b"Usage\n1\n"),
            Upload("sample.xlsx", b"broken workbook"),
            Upload("sample.csv", b""),
            Upload("sample.csv", b"Usage\n"),
            Upload("sample.csv", b"Usage\n1,2\n"),
            Upload("sample.csv", b"Usage\n\x00\n"),
        )
        for upload in inputs:
            with self.subTest(ext=upload.name), self.assertRaises(DatasetError):
                load_dataset(upload)

    def test_oversized_upload_is_rejected_before_reading(self):
        upload = Upload("sample.csv", b"Usage\n12\n")
        upload.size = 21 * 1024 * 1024
        with patch.object(upload, "read", side_effect=AssertionError("unexpected read")):
            with self.assertRaisesRegex(DatasetError, "20 MB"):
                load_dataset(upload)

    def test_row_column_and_cell_limits_apply_to_both_formats(self):
        for limit, value in (("MAX_ROWS", 0), ("MAX_COLUMNS", 1), ("MAX_CELLS", 1)):
            for upload in (Upload("sample.csv", b"Usage,Plan\n12,Pro\n"), xlsx_upload()):
                with self.subTest(limit=limit, ext=upload.name):
                    with patch(f"src.data_loader.{limit}", value), self.assertRaises(DatasetError):
                        load_dataset(upload)

    def test_csv_record_budget(self):
        with patch("src.data_loader.MAX_CSV_RECORD_CHARACTERS", 12):
            with self.assertRaisesRegex(DatasetError, "record size limit"):
                load_dataset(Upload("sample.csv", b'Usage\n"first\nsecond"\n'))

    def test_xlsx_expansion_and_entry_budgets(self):
        for limit, value in (("MAX_XLSX_EXPANDED_BYTES", 10), ("MAX_XLSX_ENTRIES", 1)):
            with self.subTest(limit=limit):
                with patch(f"src.data_loader.{limit}", value):
                    with self.assertRaisesRegex(DatasetError, "expansion limit"):
                        load_dataset(xlsx_upload())

    def test_xlsx_rejects_dtd(self):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "<!DOCTYPE Types><Types/>")
        with self.assertRaisesRegex(DatasetError, "DTD"):
            load_dataset(Upload("sample.xlsx", buffer.getvalue()))

    def test_xlsx_rejects_far_away_cells_before_reading(self):
        workbook = Workbook()
        workbook.active.cell(row=50_000, column=1, value="Usage")
        buffer = io.BytesIO()
        workbook.save(buffer)
        with self.assertRaisesRegex(DatasetError, "data rows"):
            load_dataset(Upload("sample.xlsx", buffer.getvalue()))
