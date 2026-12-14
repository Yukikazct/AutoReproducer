"""The PDF loader can upgrade without mutating an active host's module."""
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

import frontend.repository_entrypoint as entrypoint


def test_stale_pdf_parser_is_isolated_from_running_globals(monkeypatch, tmp_path):
    legacy = ModuleType("src.pdf_input")
    legacy.PDF_INPUT_API_VERSION = 2
    legacy.owner = {"running": True}
    exec("def extract_pdf_input(path):\n    return owner\n", vars(legacy))
    legacy.resolve_pdf_request = Mock()
    old_extract = legacy.extract_pdf_input
    monkeypatch.setitem(sys.modules, "src.pdf_input", legacy)
    current = entrypoint.load_pdf_input()
    assert current is not legacy and current.PDF_INPUT_API_VERSION == 3
    assert sys.modules["src.pdf_input"] is legacy
    assert old_extract.__globals__ is vars(legacy) and old_extract(None) is legacy.owner
    from test_pdf_input_routing import write_pdf
    path = write_pdf(tmp_path / "paper.pdf", ["A Paper", "Abstract"])
    request = {"pdf_path": str(path)}
    assert current.resolve_pdf_request(request) == request
    legacy.resolve_pdf_request.assert_not_called()
