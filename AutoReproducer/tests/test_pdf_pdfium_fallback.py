"""Independent native extraction retains exact page evidence and closes handles."""
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyPDF2 import PdfWriter
from PyPDF2.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                            NameObject, NumberObject)

from src import pdf_input
from src.author_table_evidence import _method_tail


def figure_and_table_pdf(path):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[-1]
    encoding = DictionaryObject({NameObject('/BaseEncoding'): NameObject('/WinAnsiEncoding'),
        NameObject('/Differences'): ArrayObject([NumberObject(3), NameObject('/asterisk'),
                                                  NumberObject(6), NameObject('/plusminus')])})
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica'),
        NameObject('/Encoding'): encoding})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({
        NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 72 720 Td (Models Alpha Beta) Tj\n'
        b'0 -18 Td (Signal\\003 84.6\\0060.5 73.7\\0060.6) Tj\n'
        b'0 -36 Td (Relative Training Time) Tj\n'
        b'0 -18 Td (Test Accuracy 48) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    with path.open('wb') as output:
        writer.write(output)
    return path


def test_real_type1_table_and_figure_text_survive_native_fallback(tmp_path, monkeypatch):
    path = figure_and_table_pdf(tmp_path / 'figure-and-table.pdf')
    payload = path.read_bytes()
    broken = ['Signal\x03 84.6\x060.5\n/uni00000014/uni00000013']
    for parser in ('_extract_pypdf', '_extract_pdfplumber', '_extract_modern_pypdf'):
        monkeypatch.setattr(pdf_input, parser, Mock(return_value=(broken, '')))
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda _raw, pages: (tuple(pages), {}))
    document = pdf_input.extract_pdf_input(path)
    row = 'Signal* 84.6±0.5 73.7±0.6'
    assert row in document.text
    assert 'Relative Training Time' in document.text and 'Test Accuracy 48' in document.text
    assert pdf_input._extraction_damage(document.text) == (0, 0)
    assert document.sha256 == hashlib.sha256(payload).hexdigest() and payload == path.read_bytes()
    assert document.extraction['source_extraction']['pages'] == [{
        'page': 1, 'parser': 'pypdfium2', 'damage': [0, 0],
        'text_sha256': hashlib.sha256(document.text.encode()).hexdigest()}]
    assert _method_tail('Signal', row) is None and _method_tail('Signal*', row) == len('Signal*')


@pytest.mark.parametrize('failure', [None, 'get_textpage', 'get_text_range'])
def test_native_text_page_and_document_handles_close_on_success_and_failure(monkeypatch, failure):
    closed = []
    def extract():
        if failure == 'get_text_range':
            raise ValueError('text extraction failed')
        return 'Original text'
    textpage = SimpleNamespace(get_text_range=extract, close=lambda: closed.append('textpage'))
    def get_textpage():
        if failure == 'get_textpage':
            raise ValueError('text page unavailable')
        return textpage
    page = SimpleNamespace(get_textpage=get_textpage, close=lambda: closed.append('page'))
    class Document:
        def __len__(self):
            return 1
        def __getitem__(self, number):
            assert number == 0
            return page
        def get_metadata_dict(self):
            return {'Title': 'Original title'}
        def close(self):
            closed.append('document')
    monkeypatch.setitem(sys.modules, 'pypdfium2', SimpleNamespace(PdfDocument=lambda raw: Document()))
    if failure:
        with pytest.raises(ValueError):
            pdf_input._extract_pdfium(b'%PDF-original bytes')
    else:
        assert pdf_input._extract_pdfium(b'%PDF-original bytes') == (['Original text'], 'Original title', [])
    assert closed == (['page', 'document'] if failure == 'get_textpage' else ['textpage', 'page', 'document'])
