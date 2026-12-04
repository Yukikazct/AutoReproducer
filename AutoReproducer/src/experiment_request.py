"""Optional user selection, kept separate from paper/source evidence."""
import re


_NUMBER = r'[1-9][0-9]{0,3}[A-Za-z]?'
_TABLE_NAME = r'(?:Table[ \t]+|表[ \t]*)'
_QUALIFIED_METHOD = re.compile(rf'{_TABLE_NAME}({_NUMBER})(?:[ \t]*[:：][ \t]*|[ \t]+)(.+)', re.I)


def normalize_experiment_request(value=None):
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {'method', 'dataset', 'table'}:
        raise ValueError('experiment_request must contain only method, dataset and table selectors')
    selected = {}
    for name, text in value.items():
        if (not isinstance(text, str) or len(text) > 128
                or any(ord(char) < 32 or ord(char) == 127 for char in text)):
            raise ValueError('Experiment ' + name + ' must be a single name of at most 128 characters')
        if text.strip():
            selected[name] = text.strip()
    if 'table' in selected:
        match = re.fullmatch(rf'(?:{_TABLE_NAME})?({_NUMBER})', selected['table'], re.I)
        if not match:
            raise ValueError('Use a numbered paper table such as 1 or 2a')
        selected['table'] = match[1].casefold()
    prefix = _QUALIFIED_METHOD.fullmatch(selected.get('method', ''))
    if prefix:
        number = prefix[1].casefold()
        if selected.get('table', number) != number:
            raise ValueError('The method qualifier and requested table name different tables')
        selected.update(table=number, method=prefix[2].strip())
    return selected


def bind_experiment_request(protocol, value=None, *, pdf=None):
    """A strict protocol cannot quietly select a different requested experiment.

    Names ignore punctuation/case (e.g. a paper's marked model row). This is
    selection only: citations and the frozen command still establish identity.
    """
    requested = normalize_experiment_request(value)
    for kind in ('method', 'dataset'):
        if kind not in requested:
            continue
        expected = requested[kind]
        actual = (protocol.get(kind) or {}).get('name', '')
        canonical = lambda text: re.sub(r'[\W_]+', '', text.casefold())
        if requested.get('table'):
            # Mathematical variants (e.g. GCN+) identify distinct table rows.
            canonical = lambda text: re.sub(r'[\s_-]+', '', text.casefold())
        if not isinstance(actual, str) or not canonical(expected) or canonical(actual) != canonical(expected):
            raise ValueError('Selected experiment ' + kind + ' differs from the user request: ' + expected)
    if 'table' in requested:
        from src.requested_table import bind_requested_table
        protocol['requested_table_evidence'] = bind_requested_table(protocol, requested['table'], pdf)
    return requested
