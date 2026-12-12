"""Read original entrypoints and defaults when README prose omits a command.

This is source navigation, never author-code execution. Inferred commands retain
native defaults, and unresolved required values remain questions for planning.
"""
import ast
import hashlib
from pathlib import Path, PurePosixPath
import posixpath
import re

from src.safety.paths import workspace_path


_ENTRY = re.compile(r'^(?:train(?:ing)?|main|run|fit)(?:[_-].*)?\.py$', re.I)
_CONFIG_SUFFIXES = {'.yaml', '.yml', '.json', '.toml', '.cfg'}
_DOCUMENT_SUFFIXES = {'.md', '.rst', '.txt'}
_PATH_MENTION_END = r'(?:(?![\w./-])|(?=\.(?:\s|$)))'
_MARKDOWN_LINK = re.compile(r'\[[^\]\r\n]*\]\(([^\s)#]+)(?:#[^\s)]*)?(?:\s+[^)]*)?\)')


def _mentioned(text, path):
    return bool(re.search(r'(?<![\w./-])' + re.escape(path) + _PATH_MENTION_END, text))


def _mentioned_paths(text, paths):
    """A basename in prose identifies a file only when inventory makes it unique."""
    basenames = {}
    for name in paths:
        basenames.setdefault(PurePosixPath(name).name, []).append(name)
    return {name for name in paths if _mentioned(text, name) or (
        len(basenames[PurePosixPath(name).name]) == 1 and _mentioned(text, PurePosixPath(name).name))}


class _PathMentionMatcher:
    """Reuse one inventory index and regex for a bounded discovery operation."""

    def __init__(self, paths):
        basenames = {}
        self.aliases = {name: {name} for name in paths}
        for name in paths:
            basenames.setdefault(PurePosixPath(name).name, []).append(name)
        for basename, names in basenames.items():
            if len(names) == 1:
                self.aliases.setdefault(basename, set()).update(names)
        tokens = sorted(self.aliases, key=lambda item: (-len(item), item))
        self.pattern = re.compile(r'(?<![\w./-])(?:' + '|'.join(re.escape(token) for token in tokens)
                                  + r')' + _PATH_MENTION_END) if tokens else None
        self.cache = {}

    def __call__(self, text):
        if text in self.cache:
            return set(self.cache[text])
        result, start = set(), 0
        while self.pattern is not None and start <= len(text):
            match = self.pattern.search(text, start)
            if match is None:
                break
            token = match[0]
            result.update(self.aliases[token])
            # Independent searches can match a shorter name at this same
            # offset when punctuation separates its suffix (a and a+b.py).
            for index, character in enumerate(token):
                if index and not re.fullmatch(r'[\w./-]', character):
                    result.update(self.aliases.get(token[:index], ()))
            # Keep overlapping matches, including b.py inside a+b.py, with
            # exactly the original left and right filename boundaries.
            start = match.start() + 1
        self.cache[text] = frozenset(result)
        return result


def _local_link_target(name, value):
    if ':' in value or '\\' in value or value.startswith('/'):
        return None
    target = posixpath.normpath((PurePosixPath(name).parent / value).as_posix())
    if target not in {'.', '..'} and not target.startswith('../'):
        return target
    return None


def _local_readme_links(name, text, inventory):
    """Resolve local source and guide links against real frozen files only."""
    targets = []
    for match in _MARKDOWN_LINK.finditer(text):
        target = _local_link_target(name, match[1])
        if target is None:
            continue
        if target in inventory or any(path.startswith(target.rstrip('/') + '/') for path in inventory):
            if target not in targets:
                targets.append(target)
                if len(targets) == 24:
                    break
    return targets


def _document_path_mentions(name, text, links, mention_paths):
    """Keep source line numbers and resolve Markdown destinations in the guide's directory."""
    lines = text.splitlines()
    text = '\n'.join(lines)
    linked_by_line = {}
    offset, index = 0, 0

    def replace_link(match):
        nonlocal offset, index
        index += text.count('\n', offset, match.start())
        offset = match.start()
        target = _local_link_target(name, match[1])
        if target in links:
            linked_by_line.setdefault(index, set()).add(target)
        return ' ' + '\n ' * match[0].count('\n')

    plain_lines = _MARKDOWN_LINK.sub(replace_link, text).split('\n')
    for number, (line, plain) in enumerate(zip(lines, plain_lines), 1):
        yield number, line, mention_paths(plain).union(linked_by_line.get(number - 1, ()))


def _source(packet, workspace, name, *, publish=True):
    from src.discovered_repository_plan import _load_execution_source, _read_source
    if publish:
        return _load_execution_source(packet, workspace, name)
    return _read_source(workspace, name, packet['file_inventory'][name]['sha256'],
                        max_bytes=2 * 1024 * 1024)


def _deferred_function(function):
    """A direct call creates a coroutine/generator without running its body."""
    if isinstance(function, ast.AsyncFunctionDef):
        return True
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        pending.extend(ast.iter_child_nodes(node))
    return False


def _reachable(tree, defaults=()):
    """Walk executed module statements and local functions they actually call."""
    functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    visited, result = set(), []
    values = {item['dest']: item['value'] for item in defaults}
    namespaces = {node.targets[0].id for node in ast.walk(tree) if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call)
        and (isinstance(node.value.func, ast.Attribute) and node.value.func.attr in {'parse_args', 'parse_known_args'}
             or isinstance(node.value.func, ast.Name) and node.value.func.id in {'get_args', 'parse_args', 'parse_config'})}
    unknown = object()

    def literal(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id == '__name__':
            return '__main__'
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in namespaces:
            return values.get(node.attr, unknown)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = literal(node.operand)
            return not value if value is not unknown else unknown
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = literal(node.left), literal(node.comparators[0])
            if left is not unknown and right is not unknown:
                if isinstance(node.ops[0], ast.Eq):
                    return left == right
                if isinstance(node.ops[0], ast.NotEq):
                    return left != right
        return unknown

    def block(statements):
        # A lexical block cannot execute statements after an unconditional
        # transfer of control. Do not let a dead fit/backward call establish a
        # runnable training invocation.
        selected = []
        for statement in statements:
            selected.append(statement)
            if isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break
        return selected

    def children(node):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                values = block(value) if value and all(isinstance(item, ast.stmt) for item in value) else value
                yield from (item for item in values if isinstance(item, ast.AST))
            elif isinstance(value, ast.AST):
                yield value

    pending = block(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        result.append(node)
        if isinstance(node, ast.Lambda):
            # Constructing a lambda evaluates its defaults, not its body. A
            # possible later call needs source reasoning, never an automatic
            # command selected from the deferred body alone.
            pending.extend(node.args.defaults)
            pending.extend(item for item in node.args.kw_defaults if item is not None)
            continue
        if isinstance(node, ast.GeneratorExp):
            # Only the outer iterator expression is evaluated at construction;
            # element expressions and subsequent generators remain deferred.
            pending.append(node.generators[0].iter)
            continue
        if isinstance(node, (ast.If, ast.While)):
            condition = literal(node.test)
            # Unknown control flow is model navigation evidence, not proof that
            # a default invocation reaches training. Resolve only static branches.
            if condition is not unknown:
                pending.extend(block(node.body if condition else node.orelse))
            continue
        if isinstance(node, ast.For):
            try:
                iterable = ast.literal_eval(node.iter)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                iterable = unknown
            if isinstance(iterable, (list, tuple, set, dict, str, bytes)) and not iterable:
                pending.append(node.iter)
                pending.extend(block(node.orelse))
                continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            try:
                iterable = ast.literal_eval(node.generators[0].iter)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                iterable = unknown
            if isinstance(iterable, (list, tuple, set, dict, str, bytes)) and not iterable:
                pending.append(node.generators[0].iter)
                continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = functions.get(node.func.id)
            if function and function.name not in visited and not _deferred_function(function):
                visited.add(function.name)
                pending.extend(block(function.body))
        pending.extend(children(node))
    return result


def _training_evidence(tree, text, defaults=()):
    result = []
    deferred = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _deferred_function(node)}
    for node in _reachable(tree, defaults):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Name) and function.id in deferred:
            continue
        name = function.id if isinstance(function, ast.Name) else function.attr if isinstance(function, ast.Attribute) else ''
        if name in {'backward', 'fit', 'fit_generator', 'train', 'training', 'train_model', 'train_and_eval'}:
            # model.train() only changes module mode; it does not prove training.
            if name == 'train' and isinstance(function, ast.Attribute) and not node.args and not node.keywords:
                continue
            result.append({'line': node.lineno, 'quote': ast.get_source_segment(text, node) or name})
    return result[:6]


def _input_paths(tree, text):
    result = []
    for node in _reachable(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
        if name not in {'open', 'load', 'loadtxt', 'genfromtxt', 'read_csv', 'read_table', 'read_parquet', 'read_json'}:
            continue
        if name == 'open':
            mode = node.args[1] if len(node.args) > 1 else next((v.value for v in node.keywords if v.arg == 'mode'), ast.Constant('r'))
            if not isinstance(mode, ast.Constant) or not isinstance(mode.value, str) or any(c in mode.value for c in 'wax+'):
                continue
        value = node.args[0]
        if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value and not re.match(r'\w+://', value.value):
            result.append({'value': value.value, 'line': node.lineno, 'quote': ast.get_source_segment(text, node)})
    return result[:16]


def _related_sources(tree, name, inventory):
    """Locate local imports for model review without importing author code."""
    parent = PurePosixPath(name).parent
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
            roots = [parent, PurePosixPath('.')]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module] if node.module else []
            modules.extend('.'.join(filter(None, (node.module, alias.name)))
                           for alias in node.names if alias.name != '*')
            root = parent
            for _ in range(max(0, node.level - 1)):
                root = root.parent
            roots = [root] if node.level else [parent, PurePosixPath('.')]
        else:
            continue
        for module in modules:
            for root in roots:
                path = root.joinpath(*module.split('.'))
                for candidate in (path.with_suffix('.py').as_posix(), (path / '__init__.py').as_posix()):
                    if candidate in inventory and candidate != name and candidate not in result:
                        result.append(candidate)
    return result[:8]


def _review_entrypoint(tree, name, mentioned, cli):
    """Keep incomplete entrypoints visible without authorizing their execution."""
    main_guard = any(isinstance(node, ast.Compare) and any(
        isinstance(item, ast.Name) and item.id == '__name__' for item in ast.walk(node))
        and any(isinstance(item, ast.Constant) and item.value == '__main__' for item in ast.walk(node))
        for node in ast.walk(tree))
    executable_calls = any(isinstance(node, ast.Call) for node in _reachable(tree))
    return executable_calls and (main_guard or cli is not None or name in mentioned)


def _cwd_and_argv(name, tree, paths, inventory, *, cwd_hint=None):
    path = PurePosixPath(name)
    package = []
    parent = path.parent
    while parent.as_posix() != '.' and (parent / '__init__.py').as_posix() in inventory:
        package.insert(0, parent.name)
        parent = parent.parent
    relative_imports = any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree))
    if package and relative_imports:
        module = '.'.join([*package, path.stem])
        return parent.as_posix(), ['python', '-m', module], 'package_relative_imports'
    if cwd_hint is not None:
        directory = PurePosixPath(cwd_hint)
        target = path.relative_to(directory).as_posix() if directory.as_posix() != '.' else name
        return directory.as_posix(), ['python', target], 'readme_working_directory'
    choices = list(dict.fromkeys([path.parent.as_posix(), '.']))
    scores = {}
    for directory in choices:
        hits = 0
        for item in paths:
            candidate = PurePosixPath(directory) / item['value']
            parts = []
            safe = True
            for part in candidate.parts:
                if part == '..':
                    if not parts:
                        safe = False
                        break
                    parts.pop()
                elif part != '.':
                    parts.append(part)
            normalized = '/'.join(parts)
            if safe and any(key == normalized or key.startswith(normalized.rstrip('/') + '/') for key in inventory):
                hits += 1
        scores[directory] = hits
    cwd = max(choices, key=lambda directory: scores[directory])
    target = path.relative_to(PurePosixPath(cwd)).as_posix() if cwd != '.' else name
    return cwd, ['python', target], 'original_input_paths' if scores[cwd] else 'entrypoint_directory'


def discover_author_commands(packet, workspace, *, max_files=24, max_bytes=1024 * 1024):
    """Return bounded candidates plus their real README/parser/config context."""
    inventory = packet['file_inventory']
    readmes, consumed, linked_paths = [], 0, set()
    pending = sorted((name for name in inventory if Path(name).name.lower().startswith('readme')),
                     key=lambda name: (len(PurePosixPath(name).parts), name))
    visited = set()
    while pending and len(readmes) < 8:
        name = pending.pop(0)
        if name in visited:
            continue
        visited.add(name)
        size = inventory[name].get('bytes', 0)
        if size > 100000 or consumed + size > max_bytes:
            continue
        if not Path(name).name.lower().startswith('readme') and name not in packet['repository']['files']:
            files = packet['repository']['files']
            limits = packet['limits']
            if (len(files) >= limits['source_files'] or
                    sum(item.get('bytes', 0) for item in files.values()) + size > limits['source_bytes']):
                continue
        try:
            source = _source(packet, workspace, name)
        except (ValueError, OSError, UnicodeError):
            continue
        consumed += size
        links = _local_readme_links(name, source['text'], inventory)
        readmes.append((name, source, set(links)))
        linked_paths.update(links)
        linked_documents = []
        for path in links:
            if path not in inventory:
                continue
            is_readme = Path(path).name.lower().startswith('readme')
            if not is_readme and Path(path).suffix.lower() not in _DOCUMENT_SUFFIXES:
                continue
            linked_documents.append(path)
        # Follow explicitly linked guides before unrelated project READMEs;
        # the same document count, byte limit and visited set bound traversal.
        pending = linked_documents + pending
    mention_paths = _PathMentionMatcher(inventory)
    mentioned, references, cwd_quotes = set(), [], []
    for readme_name, readme, links in readmes:
        for number, line, paths in _document_path_mentions(readme_name, readme['text'], links, mention_paths):
            hint = re.search(r'\b(?:navigate\s+(?:into|to)|change\s+(?:the\s+)?(?:working\s+)?directory\s+to)\s+`([^`\r\n]+)`', line, re.I)
            root_hint = re.search(r'\b(?:run|execute|launch|training)\b.*\bfrom\s+(?:the\s+)?(?:repository|project)\s+root\b', line, re.I)
            if paths or hint or root_hint:
                quote = {'path': readme_name, 'sha256': readme['sha256'], 'line': number, 'quote': line[:1800]}
                if paths:
                    mentioned.update(paths)
                    references.append((paths, quote))
                if hint or root_hint:
                    cwd_quotes.append((paths, {**quote, 'value': hint[1] if hint else '.'}))
    preferred_configs = {name for name in mentioned if Path(name).suffix.lower() in _CONFIG_SUFFIXES
                         and any(word in name.lower() for word in ('config', 'setting'))}
    names = [name for name in inventory if name.endswith('.py') and (
        _ENTRY.fullmatch(Path(name).name) or name in mentioned
        or len(PurePosixPath(name).parts) <= 2 and not Path(name).name.startswith('_')
        or any(name == link or name.startswith(link.rstrip('/') + '/') for link in linked_paths))
        and not any(part.lower() in {'tests', 'test', 'vendor', 'third_party'} for part in Path(name).parts)]
    names.sort(key=lambda name: (name not in mentioned,
                                not any(name == link or name.startswith(link.rstrip('/') + '/') for link in linked_paths),
                                not bool(_ENTRY.fullmatch(Path(name).name)),
                                len(Path(name).parts), name))
    candidates, review_candidates, failures = [], [], []
    from src.author_cli_inference import infer_cli
    for name in names[:max_files]:
        entry = inventory[name]
        if entry.get('bytes', 0) > 200000 or consumed + entry.get('bytes', 0) > max_bytes:
            continue
        consumed += entry.get('bytes', 0)
        try:
            source = _source(packet, workspace, name, publish=False)
            tree = ast.parse(source['text'])
            cli = infer_cli(source['text'], inventory=inventory, source_path=name,
                            preferred_configs=preferred_configs)
            training = _training_evidence(tree, source['text'], (cli or {}).get('defaults', []))
            if not training and not _review_entrypoint(tree, name, mentioned, cli):
                continue
            # Bounded static scanning must not expose unrelated helper bodies
            # before a model source request consumes its shared read allowance.
            packet['repository']['files'][name] = source
            inputs = _input_paths(tree, source['text'])
            if cli:
                inputs.extend({'value': item['value'], 'quote': item.get('quote', ''), 'line': item.get('line')}
                              for item in cli['defaults'] if isinstance(item.get('value'), str)
                              and re.search(r'data|path|root|config|cfg', str(item.get('dest', item.get('name', item.get('option', '')))), re.I))
            candidate_cwd_quotes = []
            for names_in_quote, hint in cwd_quotes:
                directory = PurePosixPath(hint['value'])
                named_scripts = {path for path in names_in_quote if path.endswith('.py')}
                associated = name in named_scripts
                if not named_scripts:
                    training_context = re.search(r'\b(?:train(?:ing)?|experiment|reproduc\w*)\b', hint['quote'], re.I)
                    inside_directory = directory.as_posix() != '.' and directory in PurePosixPath(name).parents
                    associated = bool(training_context or inside_directory)
                if associated:
                    candidate_cwd_quotes.append(hint)
            cwd_values = {item['value'] for item in candidate_cwd_quotes}
            cwd_hint = next(iter(cwd_values)) if len(cwd_values) == 1 else None
            if cwd_hint is not None:
                workspace_path(workspace, cwd_hint, 'author working directory', must_exist=True, forbid_git=True)
            cwd, argv, cwd_reason = _cwd_and_argv(name, tree, inputs, inventory, cwd_hint=cwd_hint)
            if cli:
                cli = infer_cli(source['text'], inventory=inventory, source_path=name,
                                preferred_configs=preferred_configs, cwd=cwd)
                argv.extend(cli['arguments'])
            # A script consuming sys.argv or an unknown parser needs model/source
            # analysis; a bare filename is not a complete inferred invocation.
            dynamic_cli = cli is None and any(
                isinstance(node, ast.Attribute) and node.attr in {'argv', 'parse_args', 'parse_known_args'}
                or isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and re.fullmatch(r'(?:get|parse)_(?:args|arguments|config|options)', node.func.id)
                for node in ast.walk(tree))
            missing = list(cli['missing']) if cli else ['unresolved command-line interface'] if dynamic_cli else []
            if not training:
                missing.append('training behavior requires source review')
            if len(cwd_values) > 1:
                missing.append('ambiguous README working directories')
            readme_evidence = [quote for paths, quote in references if name in paths or paths & preferred_configs]
            context = []
            for config in (cli or {}).get('config_paths', [])[:4]:
                try:
                    size = inventory[config].get('bytes', 0)
                    if size > 64000 or consumed + size > max_bytes:
                        continue
                    file = workspace_path(workspace, config, 'original configuration', must_exist=True, forbid_git=True)
                    raw = file.read_bytes()
                    if len(raw) > 64000 or hashlib.sha256(raw).hexdigest() != inventory[config]['sha256']:
                        continue
                    text = raw.decode('utf-8-sig')
                    consumed += len(raw)
                    context.append({'path': config, 'sha256': inventory[config]['sha256'], 'text': text[:16000]})
                    if Path(config).suffix.lower() != '.json':
                        _source(packet, workspace, config)
                except (ValueError, OSError, UnicodeError):
                    continue
            entry_hint = name in mentioned
            score = 10 * entry_hint + 2 * bool(context) + bool(inputs)
            candidate = {'source_path': name, 'source_sha256': source['sha256'],
                'argv': argv, 'cwd': cwd, 'cwd_evidence': cwd_reason,
                'complete': not missing and (cli is None or cli['complete']), 'missing': missing,
                'training_evidence': training, 'readme_evidence': readme_evidence[:8],
                'cwd_readme_evidence': candidate_cwd_quotes[:8],
                'cli': cli, 'input_paths': inputs, 'configuration_sources': context, 'selection_score': score,
                'related_sources': _related_sources(tree, name, inventory)}
            if training:
                candidates.append(candidate)
            else:
                # Unknown control flow, imported helpers and custom parsers need
                # actual source reasoning. A suggested argv is never automatic
                # execution evidence merely because an entrypoint exists.
                candidate['review_only'] = True
                review_candidates.append(candidate)
        except (ValueError, OSError, UnicodeError, SyntaxError) as exc:
            failures.append({'path': name, 'reason': str(exc)[:500]})
    candidates.sort(key=lambda item: (-item['selection_score'], item['source_path']))
    review_candidates.sort(key=lambda item: (-item['selection_score'], item['source_path']))
    return {'candidates': candidates[:8], 'review_candidates': review_candidates[:8],
            'documentation_sources': [name for name, _, _ in readmes],
            'files_examined': min(len(names), max_files),
            'bytes_examined': consumed, 'failures': failures[:8]}


def select_author_command(discovery, *, required_entrypoint=None, dataset=None):
    candidates = [item for item in discovery['candidates'] if item['complete']
                  and (not required_entrypoint or item['source_path'] == required_entrypoint)]
    if dataset:
        from src.author_experiment_selection import dataset_cli_from_metadata, _name
        def selection(item):
            argv = item['argv']
            position = 2 if argv[1] == '-u' else 1
            position += argv[position] == '-m'
            return dataset_cli_from_metadata(item.get('cli'), argv[position + 1:])
        selections = [(item, selection(item)) for item in candidates]
        matches = [item for item, selection in selections
                   if selection['status'] == 'observed_cli_selection' and _name(selection['value']) == _name(dataset)]
        candidates = matches or [item for item, selection in selections if selection['status'] == 'unverified']
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[0]['selection_score'] == candidates[1]['selection_score']:
        return None  # The model may disambiguate using the paper; never guess a protocol.
    return candidates[0]
