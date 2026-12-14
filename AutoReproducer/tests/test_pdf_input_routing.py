"""Uploaded PDFs are validated once and always use the generic AI workflow."""
import hashlib
from unittest.mock import Mock

import pytest
from PyPDF2 import PdfWriter
from PyPDF2.generic import DecodedStreamObject, DictionaryObject, NameObject

import src.pdf_input as pdf_input


TITLE = "Neural Ordinary Differential Equations"


@pytest.fixture(autouse=True)
def isolate_legacy_parser_pair(monkeypatch):
    monkeypatch.setattr(pdf_input, '_extract_modern_pypdf', Mock(side_effect=ImportError('isolated parser pair')))
    monkeypatch.setattr(pdf_input, '_extract_pdfium', Mock(side_effect=ImportError('isolated parser pair')))


def write_pdf(path, lines=(), *, metadata_title=None, encrypted=False, later_pages=()):
    """Tiny real PDF fixture with independent header, metadata and body text."""
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    for content in (lines, *later_pages):
        writer.add_blank_page(width=612, height=792)
        page = writer.pages[-1]
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        commands = ["BT /F1 12 Tf 72 720 Td"]
        for index, line in enumerate(content):
            if index:
                commands.append("0 -18 Td")
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"({escaped}) Tj")
        commands.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(commands).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    if metadata_title is not None:
        writer.add_metadata({"/Title": metadata_title})
    if encrypted:
        writer.encrypt("fixture-password")
    with path.open("wb") as destination:
        writer.write(destination)
    return path


def test_valid_pdf_resolution_keeps_request_unchanged(tmp_path):
    path = write_pdf(tmp_path / "paper.pdf", [TITLE, "Abstract"])
    request = {"pdf_path": str(path), "paper_title": TITLE}
    result = pdf_input.resolve_pdf_request(request)
    assert result == request and result is not request
    assert "experiment_profile" not in result and "pdf_resolution" not in result


@pytest.mark.parametrize("kind", ["missing", "not_pdf", "corrupt", "blank", "encrypted"])
@pytest.mark.parametrize("mock_mode", [False, True])
def test_invalid_or_unreadable_pdf_rejected(tmp_path, kind, mock_mode):
    path = tmp_path / "paper.pdf"
    if kind == "missing":
        pass
    elif kind == "not_pdf":
        path.write_text("plain text", encoding="utf-8")
    elif kind == "corrupt":
        path.write_bytes(b"%PDF-1.4 garbage")
    elif kind == "blank":
        write_pdf(path, [])
    else:
        write_pdf(path, [TITLE], encrypted=True)
    with pytest.raises(pdf_input.PDFInputError):
        pdf_input.extract_pdf_input(path)
