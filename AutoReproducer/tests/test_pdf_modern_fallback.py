"""A same-bytes reader can recover embedded Type1 encodings without glyph guesses."""
import hashlib
from unittest.mock import Mock

import pytest
from PyPDF2 import PdfWriter
from PyPDF2.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                            NameObject, NumberObject)

from src import pdf_input
from src.author_table_evidence import _method_tail, locate_table_value


@pytest.fixture(autouse=True)
def isolate_modern_reader(monkeypatch):
    monkeypatch.setattr(pdf_input, '_extract_pdfium', Mock(side_effect=ImportError('isolated modern reader')))


def encoded_type1_pdf(path):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[-1]
    program = DecodedStreamObject()
    program.set_data(b'%!PS-AdobeFont-1.0: FixtureMath 1.0\n/Encoding 256 array\n'
        b'dup 3 /asteriskmath put\ndup 6 /plusminus put\nreadonly def\neexec\n')
    descriptor = DictionaryObject({NameObject('/Type'): NameObject('/FontDescriptor'),
        NameObject('/FontName'): NameObject('/FixtureMath'),
        NameObject('/FontFile'): writer._add_object(program)})
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/FixtureMath'),
        NameObject('/FirstChar'): NumberObject(0), NameObject('/LastChar'): NumberObject(255),
        NameObject('/Widths'): ArrayObject([NumberObject(500)] * 256),
        NameObject('/FontDescriptor'): writer._add_object(descriptor)})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({
        NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 72 720 Td (Independent encoding study) Tj\n'
        b'0 -18 Td (Models Alpha Beta) Tj\n'
        b'0 -18 Td (Signal\\003 84.6\\0060.5 73.7\\0060.6) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    with path.open('wb') as output:
        writer.write(output)
    return path


def test_real_embedded_type1_encoding_recovers_exact_symbols_and_method_identity(tmp_path, monkeypatch):
    path = encoded_type1_pdf(tmp_path / 'embedded-font.pdf')
    original_bytes = path.read_bytes()
    legacy, _, _ = pdf_input._extract_pypdf(original_bytes)
    assert 'Signal\x03' in legacy[0] and '\x06' in legacy[0]
    monkeypatch.setattr(pdf_input, '_extract_pdfplumber', Mock(return_value=([legacy[0] + '\x00' * 20], '')))
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda _raw, pages: (tuple(pages), {}))
    document = pdf_input.extract_pdf_input(path)
    row = 'Signal∗ 84.6±0.5 73.7±0.6'
    assert row in document.text and pdf_input._extraction_damage(document.text) == (0, 0)
    assert document.page_count == 1 and document.page_texts == (document.text,)
    assert path.read_bytes() == original_bytes
    assert document.sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert document.extraction['source_extraction']['pages'] == [{
        'page': 1, 'parser': 'pypdf', 'damage': [0, 0],
        'text_sha256': hashlib.sha256(document.text.encode()).hexdigest()}]
    assert _method_tail('Signal', row) is None
    assert _method_tail('Signal∗', row) == len('Signal∗')
    reference = {'method': 'Signal∗', 'dataset': 'Alpha', 'name': 'accuracy', 'value': 84.6, 'std': .5}
    assert locate_table_value(reference, row, 'Models Alpha Beta', page_text=document.text)['status'] == 'verified'


@pytest.mark.parametrize('alternate', [
    ['Independent study', 'Signal∗ 84.6±0.5'],
    ['Independent study', 'Signal∗ 84.6±0.5', ''],
    ['Independent study', 'Signal∗ 84.6±0.5\x00\x00', 'Complete appendix'],
    ['Independent study', 'Signal/uni0041/uni0042/uni0043 84.6±0.5', 'Complete appendix'],
])
def test_modern_fallback_cannot_drop_pages_or_select_worse_glyphs(tmp_path, monkeypatch, alternate):
    path = tmp_path / 'paper.pdf'
    path.write_bytes(b'%PDF-current bytes')
    primary = ['Independent study', 'Signal\x03 84.6\x060.5', 'Complete appendix']
    monkeypatch.setattr(pdf_input, '_extract_pypdf', Mock(return_value=(primary, '')))
    monkeypatch.setattr(pdf_input, '_extract_pdfplumber', Mock(return_value=(primary, '')))
    monkeypatch.setattr(pdf_input, '_extract_modern_pypdf', Mock(return_value=(alternate, '')))
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda _raw, pages: (tuple(pages), {}))
    document = pdf_input.extract_pdf_input(path)
    assert document.page_texts == tuple(primary)
    assert all(page['parser'] == 'PyPDF2' for page in document.extraction['source_extraction']['pages'])


def test_modern_fallback_selects_complete_better_pages_without_damaging_other_pages(tmp_path, monkeypatch):
    path = tmp_path / 'paper.pdf'
    path.write_bytes(b'%PDF-current bytes')
    primary = ['Signal\x03 84.6\x060.5', 'Complete equation page']
    modern = ['Signal∗ 84.6±0.5', 'Incomplete equation\x00']
    monkeypatch.setattr(pdf_input, '_extract_pypdf', Mock(return_value=(primary, '')))
    monkeypatch.setattr(pdf_input, '_extract_pdfplumber', Mock(return_value=(primary, '')))
    fallback = Mock(return_value=(modern, ''))
    monkeypatch.setattr(pdf_input, '_extract_modern_pypdf', fallback)
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda _raw, pages: (tuple(pages), {}))
    document = pdf_input.extract_pdf_input(path)
    assert document.page_texts == (modern[0], primary[1])
    assert [page['parser'] for page in document.extraction['source_extraction']['pages']] == ['pypdf', 'PyPDF2']
    fallback.assert_called_once_with(path.read_bytes())


def test_clean_primary_does_not_require_a_modern_parse(tmp_path, monkeypatch):
    path = tmp_path / 'paper.pdf'
    path.write_bytes(b'%PDF-current bytes')
    monkeypatch.setattr(pdf_input, '_extract_pypdf', Mock(return_value=(['Complete study 84.6'], '')))
    modern = Mock(side_effect=AssertionError('Clean input needs no additional reader'))
    monkeypatch.setattr(pdf_input, '_extract_modern_pypdf', modern)
    monkeypatch.setattr(pdf_input, 'convert_pdf_pages', lambda _raw, pages: (tuple(pages), {}))
    assert pdf_input.extract_pdf_input(path).text == 'Complete study 84.6'
    modern.assert_not_called()


def test_unresolved_glyph_names_are_not_mistaken_for_clean_printed_numbers():
    assert pdf_input._extraction_damage('/uni00000014/uni00000013/uni00000013') == (3, 0)
