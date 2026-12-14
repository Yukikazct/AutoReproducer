"""Published values and routing for the deterministic convolution examples."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src import conv_arithmetic as conv, pdf_input
from src.repository_profiles import get_profile
from src.experiments.conv_arithmetic import _read_output


def cases():
    result = []
    for name, side in zip(conv.GEOMETRY, (2, 6, 5, 7, 2, 3, 3), strict=True):
        result.append(dict(name=name, size=side, frames=side**2))
        transposed = conv.GEOMETRY[name][0]
        result.append(dict(name=name + '_transposed', size=transposed, frames=transposed**2))
    result.append(dict(name='dilation', size=3, frames=9))
    for name, (_, matrix) in conv.NUMERICAL.items():
        result.append(dict(name=name, size=3, frames=9, matrix=deepcopy(matrix)))
    return result


def test_all_relationships_and_cells():
    examples = cases()
    rows, matrices, counts = conv.verify(examples, get_profile(conv.PROFILE)['parameters'])
    assert len(rows) == 19 and all(row['actual'] == row['reference'] for row in rows)
    assert sum(example['frames'] for example in examples) == 358
    assert matrices['1.1'] == [[12, 12, 17], [10, 17, 19], [9, 6, 14]]
    assert matrices['1.2'] == [[6, 17, 3], [8, 17, 13], [6, 4, 4]]
    assert matrices['1.5'] == [[1.7, 1.7, 1.7], [1.0, 1.2, 1.8], [1.1, 0.8, 1.3]]
    assert matrices['1.6'] == [[3, 3, 3], [3, 3, 3], [3, 2, 3]]
    assert len(counts) == 15 and min(counts.values()) > 0 and sum(counts.values()) == 4452


def test_wrong_value_or_transposed_border_is_rejected():
    examples = cases()
    examples[-2]['matrix'][0][0] = 1.8
    with pytest.raises(ValueError, match='1.5'):
        conv.verify(examples, conv.profile()['parameters'])
    examples = cases()
    examples[13].update(size=5, frames=25)
    with pytest.raises(ValueError, match='4.7'):
        conv.verify(examples, conv.profile()['parameters'])


def test_tikz_coordinates_are_read_in_image_order():
    tex = br"""\draw[fill=cyan] (0,0) rectangle (2,2);
    \draw[step=10mm, base03, thick] (0,0) grid (2,2);
    \draw[base03, thick] (1,0) rectangle (2,1);
    \node (node) at (0.5,0.5) {\tiny 3.0};
    \node (node) at (0.5,1.5) {\tiny 1.0};
    \node (node) at (1.5,1.5) {\tiny 2.0};
    \node (node) at (1.5,0.5) {\tiny 4.0};"""
    assert _read_output(tex, 3, True) == (2, [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match='highlighted'):
        _read_output(tex, 0, True)


def test_upload_binds_the_original_paper(monkeypatch):
    doc = SimpleNamespace(sha256=conv.PDF_SHA256, page_count=31, byte_size=913752, repository_links=[])
    monkeypatch.setattr(pdf_input, 'extract_pdf_input', lambda path: doc)
    request = {'pdf_path': 'upload.pdf'}
    routed = pdf_input.resolve_pdf_request(request)
    assert routed['experiment_profile'] == conv.PROFILE
    assert routed['pdf_resolution']['sha256'] == conv.PDF_SHA256
    assert 'experiment_profile' not in pdf_input.resolve_pdf_request(dict(request, strict_validation=True))
    doc.sha256 = '0'*64
    with pytest.raises(pdf_input.PDFInputError, match='卷积算术'):
        pdf_input.resolve_pdf_request(routed)
