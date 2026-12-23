import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from PIL import Image

import document_index


def image_bytes(image_format):
    stream = io.BytesIO()
    Image.new("RGB", (80, 40), "white").save(stream, format=image_format)
    return stream.getvalue()


class DocumentOcrTests(unittest.TestCase):
    def tearDown(self):
        document_index._tesseract_runtime.cache_clear()

    def test_png_and_jpeg_are_sent_through_ocr(self):
        for suffix, image_format in (("sample.png", "PNG"), ("sample.jpg", "JPEG")):
            with self.subTest(filename=suffix), patch("document_index.ocr", return_value="recognized fixture") as ocr:
                self.assertEqual(list(document_index.parse(image_bytes(image_format), suffix)), ["recognized fixture"])
                ocr.assert_called_once()

    def test_scanned_pdf_uses_ocr_for_empty_text_page(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            data = pdf.tobytes()
        with patch("document_index.ocr", return_value="scan fixture text") as ocr:
            self.assertEqual(list(document_index.parse(data, "scan.pdf")), ["scan fixture text"])
        ocr.assert_called_once()

    def test_normal_text_pdf_does_not_invoke_ocr(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((50, 50), "Normal searchable page")
            data = pdf.tobytes()
        with patch("document_index.ocr", side_effect=AssertionError("OCR must not run for text pages")):
            self.assertIn("Normal searchable page", list(document_index.parse(data, "normal.pdf"))[0])

    def test_pdf_table_reconstruction_is_opt_in(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((50, 50), "Normal searchable page")
            data = pdf.tobytes()
        with patch.dict(os.environ, {"PDF_TABLE_EXTRACTION": "false"}), patch.object(
            pymupdf.Page, "find_tables", side_effect=AssertionError("table detection must be opt in")
        ):
            self.assertIn("Normal searchable page", list(document_index.parse(data, "normal.pdf"))[0])

    def test_configured_windows_executable_and_language_data_are_used(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "Tesseract OCR" / "tesseract.exe"
            executable.parent.mkdir()
            executable.touch()
            tessdata = Path(directory) / "tessdata"
            tessdata.mkdir()
            listed = SimpleNamespace(returncode=0, stdout="List of available languages (2):\neng\nosd\n")
            recognized = SimpleNamespace(returncode=0, stdout=b"Windows OCR output")
            with patch.dict(os.environ, {"TESSERACT_CMD":str(executable),"TESSERACT_LANG":"eng",
                                         "TESSDATA_PREFIX":str(tessdata)}, clear=False), patch(
                "document_index.subprocess.run", side_effect=[listed, recognized]
            ) as run:
                self.assertEqual(document_index.ocr(Image.new("RGB", (20, 20), "white")), "Windows OCR output")
            self.assertEqual(run.call_args_list[0].args[0], [str(executable), "--list-langs"])
            self.assertEqual(run.call_args_list[1].args[0], [str(executable), "stdin", "stdout", "-l", "eng"])
            self.assertEqual(run.call_args_list[1].kwargs["env"]["TESSDATA_PREFIX"], str(tessdata))

    def test_missing_executable_and_missing_language_are_explicit(self):
        with patch.dict(os.environ, {"TESSERACT_CMD":"contextiq-no-such-tesseract","TESSERACT_LANG":"eng"}), \
                patch("document_index.shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "Tesseract executable"):
                document_index.ocr(Image.new("RGB", (10, 10), "white"))
        document_index._tesseract_runtime.cache_clear()
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "tesseract"
            executable.touch()
            with patch.dict(os.environ, {"TESSERACT_CMD":str(executable),"TESSERACT_LANG":"eng",
                                         "TESSDATA_PREFIX":""}), patch("document_index.subprocess.run",
                                         return_value=SimpleNamespace(returncode=0,stdout="osd\n")):
                with self.assertRaisesRegex(ValueError, "language data"):
                    document_index.ocr(Image.new("RGB", (10, 10), "white"))


if __name__ == "__main__":
    unittest.main()
