"""Project-owned capture around unchanged, evidence-bound author entrypoints."""
from copy import deepcopy
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from src.artifact_io import digest, read_json, write_json
from src.safety.paths import workspace_path
from src.author_values import selector_parts


SINGLE_CAPTURE_SCHEMA = {
    "kind": "torch_classification", "model": "author_identifier_or_fixed_storage_path_selector",
    "forward_args": ["author_identifier_or_fixed_storage_path_selector"], "labels": "author_integer_tensor_or_array_selector",
    "test_indices": "author_selector_or_null_for_complete_labels",
    "output_alignment": "full_dataset|selected_test (selected_test requires test_indices also in forward_args)",
    "expected_optimizer_steps": "positive_source_cited_integer",
    "expected_test_samples": "positive_source_cited_integer",
    "reported_metric": {"label": "literal_author_printed_accuracy_label", "unit": "fraction|percent"},
    "citations": ["repository_citation_ids"],
}
SERIES_CAPTURE_SCHEMA = {
    **SINGLE_CAPTURE_SCHEMA,
    "kind": "torch_classification_series", "device": "cpu|cuda",
    "scope": "{path, function, selection?} for one complete native run per unique top-level function's natural return, optionally retaining weights at an original validation selection; OR {path, function?:'unique top-level function containing the repetition loop', loop_counter:'original identifier (including _) ', selection:{validation_metric:'original identifier OR fixed storage path selector',comparison:'lt|le|gt|ge',best_metric,result,result_unit:'fraction|percent'}} for an original repetition loop",
    "forward_args": ["author_local_or_global_tensor_tree_or_scalar_selector"],
    "expected_runs": "positive_source_cited_integer",
    "expected_test_samples": "ordered source-cited integer list OR {kind:'stratified_remainder',mode:'dense|sparse|full|semi_rnd',rate_source:{path,function},sampler_source:{path,function}}. For a guarded full/semi_rnd split use rate_source.function='__main__'. Cite all original split code. Fractions and seeds are source-derived.",
    "expected_optimizer_steps": "source_cited_per_run_maximum_optimizer_steps",
    "completion": {"kind": "fixed_steps OR author_epoch_counter",
                   "epoch_counter": "local_identifier_only_for_author_epoch_counter",
                   "epoch_offset": "0_or_1_only_for_author_epoch_counter",
                   "updates_per_epoch": "positive_source_cited_integer_only_for_author_epoch_counter"},
    "aggregation": "mean",
}
CAPTURE_SCHEMA = {"single_run": SINGLE_CAPTURE_SCHEMA, "native_series": SERIES_CAPTURE_SCHEMA}
CAPTURE_DIR = "_autorepro_capture"
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,127}")


def _selector_names(selector):
    name, _ = selector_parts(selector)
    return [name]


def _source_selector_paths(files):
    """Collect fixed AST chains without evaluating any author Python source."""
    from src.native_loop import selector_from_expression
    paths = set()
    for name, item in files.items():
        if not name.endswith('.py'):
            continue
        try:
            tree = ast.parse(item['text'])
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Attribute, ast.Subscript)):
                continue
            try:
                root, steps = selector_parts(selector_from_expression(node))
            except ValueError:
                continue
            paths.add((root, tuple(steps)))
    return paths


def _normalize_stored_selector(selector):
    """Translate dotted field notation to the existing raw-storage selector.

    Never evaluate an expression or invoke getattr/property access. The same
    pinned-source and runtime direct-storage checks apply after translation.
    """
    if isinstance(selector, str):
        parts = selector.split('.')
        if 2 <= len(parts) <= 9 and all(_IDENTIFIER.fullmatch(part) for part in parts):
            return {'name': parts[0], 'attributes': parts[1:]}
    return selector


def _source_epoch_offset(tree, counter):
    """Compile the zero/one-based count for an unambiguous original range."""
    from src.native_loop import owned_nodes
    loops = [node for node in owned_nodes(tree) if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == counter]
    if len(loops) != 1:
        return None
    iterator = loops[0].iter
    if (not isinstance(iterator, ast.Call) or not isinstance(iterator.func, ast.Name)
            or iterator.func.id != 'range' or iterator.keywords or not 1 <= len(iterator.args) <= 3):
        return None
    start = iterator.args[0] if len(iterator.args) > 1 else ast.Constant(value=0)
    if not isinstance(start, ast.Constant) or type(start.value) is not int or start.value not in {0, 1}:
        return None
    if len(iterator.args) == 3:
        step = iterator.args[2]
        if not isinstance(step, ast.Constant) or type(step.value) is not int or step.value != 1:
            return None
    return 1 - start.value


def _reject_early_stopping_fixed_steps(tree, container, scope, selection=None):
    """A source loop with a possible early exit cannot promise exact updates."""
    from src.native_loop import owned_nodes

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    helpers = set()

    def trains(node):
        calls = [item.func for item in owned_nodes(node) if isinstance(item, ast.Call)]
        # A scheduler, environment or iterator may also expose step().
        # Only use an identifiable original optimizer as a static training hint.
        optimizers = {ast.dump(call.value) for call in calls
                      if isinstance(call, ast.Attribute) and call.attr == 'zero_grad'}
        return any(isinstance(call, ast.Name) and call.id in helpers or
                   isinstance(call, ast.Attribute) and call.attr == 'step' and
                   (ast.dump(call.value) in optimizers or
                    isinstance(call.value, ast.Name) and call.value.id == 'optimizer')
                   for call in calls)

    # Original training work can live in a local helper, as in train(model,
    # optimizer, data). Follow only the pinned top-level calls, never imports.
    for _ in functions:
        found = {function.name for function in functions if trains(function)}
        if found <= helpers:
            break
        helpers.update(found)

    if 'loop_counter' in scope:
        # A second, independent experiment may exist in the same module.
        container = next(node for node in owned_nodes(container)
                         if isinstance(node, ast.For) and node.lineno == selection['loop_line'])
    nodes = list(owned_nodes(container))
    parents = {child: parent for parent in nodes for child in ast.iter_child_nodes(parent)}
    loops = [node for node in nodes if isinstance(node, (ast.For, ast.While))]
    selection_line = selection.get('selection_start') if selection else None
    for loop in loops:
        if (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                and loop.target.id == scope.get('loop_counter')):
            continue  # The native repetition loop is not a per-run epoch loop.
        selected = selection_line is not None and loop.lineno <= selection_line <= loop.end_lineno
        if not selected and not trains(loop):
            continue
        # A normal return in for/while-else runs only after full exhaustion.
        for instruction in (item for statement in loop.body for item in owned_nodes(statement)):
            if not isinstance(instruction, (ast.Break, ast.Return)):
                continue
            parent = parents.get(instruction)
            while parent is not None and parent is not loop:
                if isinstance(instruction, ast.Break) and isinstance(parent, (ast.For, ast.While)):
                    break  # An inner loop's break does not terminate this loop.
                parent = parents.get(parent)
            if parent is not loop:
                continue
            counter = loop.target.id if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) else None
            hint = f' with epoch_counter={counter!r}' if counter else ' with the original epoch counter'
            raise ValueError(
                f"fixed_steps cannot describe a potentially early-stopping training loop at "
                f"{scope['path']}:{loop.lineno}; replan using completion.kind=author_epoch_counter"
                f"{hint}, source-backed epoch_offset and updates_per_epoch. "
                "Keep expected_optimizer_steps as the per-run upper bound and preserve the original author command.")


def validate_capture(capture, packet, workspace, *, selected_steps=None, selected_citations=None):
    """Only named author globals are selectable; no expressions or new programs."""
    if not isinstance(capture, dict) or capture.get("kind") not in {"torch_classification", "torch_classification_series"}:
        raise ValueError("Only full-test PyTorch classification capture is supported")
    capture = deepcopy(capture)
    for key in ('model', 'labels', 'test_indices'):
        if key in capture:
            capture[key] = _normalize_stored_selector(capture[key])
    if isinstance(capture.get('forward_args'), list):
        capture['forward_args'] = [_normalize_stored_selector(value) for value in capture['forward_args']]
    required = {"kind", "model", "forward_args", "labels", "test_indices",
                "expected_optimizer_steps", "expected_test_samples", "reported_metric", "citations"}
    series = capture["kind"] == "torch_classification_series"
    if series:
        required |= {"device", "scope", "expected_runs", "completion", "aggregation"}
    if set(capture) - {'output_alignment'} != required:
        raise ValueError("Capture must use the complete fixed schema without executable extensions")
    alignment = capture.get('output_alignment', 'full_dataset')
    if not isinstance(alignment, str) or alignment not in {'full_dataset', 'selected_test'}:
        raise ValueError('Capture output alignment must be explicit full data or selected test rows')
    args = capture.get("forward_args")
    if not isinstance(args, list) or not 1 <= len(args) <= 16:
        raise ValueError("Capture needs a bounded ordered list of named forward tensors")
    names = [capture.get("model"), capture.get("labels"), *args]
    if capture.get("test_indices") is not None:
        names.append(capture["test_indices"])
    source = "\n".join(item["text"] for name, item in packet["repository"]["files"].items()
                       if name.endswith(".py"))
    source_paths = None
    for selector in names:
        for name in _selector_names(selector):
            if (not _IDENTIFIER.fullmatch(name)
                    or not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", source)):
                raise ValueError("Capture selectors must identify values present in author Python source")
        if isinstance(selector, dict):
            if 'path' in selector:
                if source_paths is None:
                    source_paths = _source_selector_paths(packet['repository']['files'])
                root, steps = selector_parts(selector)
                if (root, tuple(steps)) not in source_paths:
                    raise ValueError('Capture ordered storage path is absent from the pinned author source')
            for key in selector.get('keys', []):
                if isinstance(key, str) and not re.search(r"['\"]" + re.escape(key) + r"['\"]", source):
                    raise ValueError('Capture dictionary key is absent from the pinned author source')
            for key in selector.get('attributes', []):
                if not re.search(r'\.\s*' + re.escape(key) + r'(?!\w)', source):
                    raise ValueError('Capture stored field is absent from the pinned author source')
    if alignment == 'selected_test' and (capture['test_indices'] is None or capture['test_indices'] not in args):
        raise ValueError('Selected-test output must use the same complete author test indices as a forward input')
    for key in ("expected_optimizer_steps",) if series else ("expected_optimizer_steps", "expected_test_samples"):
        if type(capture.get(key)) is not int or not 0 < capture[key] <= 10000000:
            raise ValueError("Capture requires positive, bounded prospective completion counts")
    if series:
        if capture["device"] not in {"cpu", "cuda"} or capture["aggregation"] != "mean":
            raise ValueError("Native series needs a fixed device and all-run mean aggregation")
        runs, samples = capture["expected_runs"], capture["expected_test_samples"]
        # A scalar asserts the same complete test size for EVERY native run.
        # Each real capture and independent evaluation still verifies that size.
        if type(samples) is int and type(runs) is int and 1 <= runs <= 100:
            samples = capture['expected_test_samples'] = [samples] * runs
        derived = isinstance(samples, dict) and samples.get('kind') == 'stratified_remainder'
        if (type(runs) is not int or not 1 <= runs <= 100 or
                (not derived and (not isinstance(samples, list) or len(samples) != runs
                                  or any(type(n) is not int or not 0 < n <= 10000000 for n in samples)))):
            raise ValueError("Native series requires one complete prospective test count for every run")
        if derived:
            from src.split_counts import compile_command_split
            if not selected_steps or not selected_citations:
                raise ValueError('Derived test counts need the validated author command and original citations')
            train = next(step for step in selected_steps if step['kind'] == 'train')
            citations = {item['id']: item for item in selected_citations}
            refs = [citations[key] for key in capture['citations']]
            original = {key: value for key, value in samples.items()
                        if key not in {'train_fraction', 'validation_fraction', 'seeds'}}
            compiled = compile_command_split(original, packet, train, workspace, capture, refs)
            if samples != original and json.dumps(samples, sort_keys=True) != json.dumps(compiled, sort_keys=True):
                raise ValueError('Derived test-count fractions or seeds differ from pinned author source')
            capture['expected_test_samples'] = compiled
        scope = capture["scope"]
        if (not isinstance(scope, dict) or not isinstance(scope.get('path'), str)
                or scope.get('path') not in packet["repository"]["files"]
                or not scope['path'].endswith('.py')):
            raise ValueError("Capture scope must name pinned author Python source")
        tree = ast.parse(packet["repository"]["files"][scope["path"]]["text"])
        selection = None
        if 'loop_counter' in scope:
            from src.native_loop import resolve_module_loop
            selection = resolve_module_loop(packet['repository']['files'][scope['path']]['text'], scope)
        else:
            if (set(scope) not in ({'path','function'}, {'path','function','selection'}) or not isinstance(scope['function'], str)
                    or not _IDENTIFIER.fullmatch(scope['function'])):
                raise ValueError('Capture scope must name an original function or module loop')
            functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and node.name == scope["function"]]
            if len(functions) != 1 or functions[0] not in tree.body or isinstance(functions[0], ast.AsyncFunctionDef):
                raise ValueError("Capture scope must resolve to one unique synchronous top-level author function")
            if 'selection' in scope:
                from src.native_loop import resolve_function_selection
                selection = resolve_function_selection(packet['repository']['files'][scope['path']]['text'], scope)
        container = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                          and node.name == scope.get('function')), tree)
        completion = capture["completion"]
        if not isinstance(completion, dict):
            raise ValueError("Series completion must have a fixed, non-executable rule")
        if completion.get("kind") == "fixed_steps":
            if set(completion) != {"kind"}:
                raise ValueError("Fixed-step completion cannot carry executable or extra fields")
            _reject_early_stopping_fixed_steps(tree, container, scope, selection)
        elif completion.get("kind") == "author_epoch_counter":
            if (set(completion) != {"kind", "epoch_counter", "epoch_offset", "updates_per_epoch"}
                    or not isinstance(completion["epoch_counter"], str)
                    or not _IDENTIFIER.fullmatch(completion["epoch_counter"])
                    or type(completion["updates_per_epoch"]) is not int
                    or not 0 < completion["updates_per_epoch"] <= capture["expected_optimizer_steps"]):
                raise ValueError("Author epoch completion needs a local counter and fixed source-backed multiplier")
            offset = completion['epoch_offset']
            source_offset = _source_epoch_offset(container, completion['epoch_counter'])
            numeric_offset = type(offset) is int and offset in (0, 1)
            source_backed_digit = source_offset is not None and type(offset) is str and offset in ('0', '1')
            if not (numeric_offset or source_backed_digit):
                raise ValueError("completion.epoch_offset must be the JSON integer 0 or 1; "
                                 "a quoted digit requires an unambiguous pinned author range")
            if source_offset is not None:
                completion['epoch_offset'] = source_offset
        else:
            raise ValueError("Unknown native series completion rule")
    reported = capture.get("reported_metric")
    if (not isinstance(reported, dict) or set(reported) != {"label", "unit"}
            or reported.get("unit") not in {"fraction", "percent"}
            or not isinstance(reported.get("label"), str)
            or not 1 <= len(reported["label"].strip()) <= 200
            or any(c in reported["label"] for c in "\r\n\x00")):
        raise ValueError("Capture requires the literal author accuracy label and unit")
    if series and 'loop_counter' in scope:
        from src.selection_summary import selection_mean_unit
        unit = selection_mean_unit(tree, container, selection, scope['selection'], reported['label'])
        if unit:
            reported['unit'] = unit
    if not isinstance(capture.get("citations"), list) or not capture["citations"]:
        raise ValueError("Capture requires source citations")
    for name, item in packet["repository"]["files"].items():
        path = workspace_path(workspace, name, "capture source", must_exist=True, forbid_git=True)
        if digest(path) != item["sha256"]:
            raise ValueError("Capture source changed after planning")
    return deepcopy(capture)


def materialize_capture(workspace, plan, spec_hash, *, snapshot=None):
    root = Path(workspace).resolve()
    destination = workspace_path(root, CAPTURE_DIR, "capture directory", forbid_git=True)
    if destination.exists():
        raise ValueError("Project capture directory would overwrite author repository content")
    destination.mkdir()
    runtime = Path(__file__).parent / "experiments" / "discovered_capture.py"
    series = plan["capture"]["kind"] == "torch_classification_series"
    (destination / 'author_values.py').write_bytes((Path(__file__).parent / 'author_values.py').read_bytes())
    (destination / 'split_counts.py').write_bytes((Path(__file__).parent / 'split_counts.py').read_bytes())
    runtime_files = ["runtime.py", "config.json", 'author_values.py', 'split_counts.py']
    for name in ('strict_numeric_compatibility.py', 'author_numeric_compatibility.py'):
        (destination / name).write_bytes((runtime.parent / name).read_bytes())
        runtime_files.append(name)
    if series:
        (destination / "common.py").write_bytes(runtime.read_bytes())
        runtime = runtime.with_name("discovered_series_capture.py")
        runtime_files.append("common.py")
        (destination / 'native_loop.py').write_bytes((Path(__file__).parent / 'native_loop.py').read_bytes())
        runtime_files.append('native_loop.py')
    (destination / "runtime.py").write_bytes(runtime.read_bytes())
    train = next(step for step in plan["steps"] if step["kind"] == "train")
    config = {"version": 1, "spec_sha256": spec_hash, "capture": deepcopy(plan["capture"]),
              "train": deepcopy(train), "source_files": deepcopy((snapshot or {}).get("files", {})),
              'numeric_compatibility': []}
    graph_modules = {'torch-sparse': 'torch_sparse', 'torch-scatter': 'torch_scatter', 'dgl': 'dgl'}
    config['operator_imports'] = sorted({graph_modules[pin.split('==')[0]]
        for pin in plan['requirements']['compatibility'] if pin.split('==')[0] in graph_modules})
    write_json(destination / "config.json", config)
    steps = []
    for original in plan["steps"]:
        step = deepcopy(original)
        # Verification must not shorten the author's original experiment using
        # an estimated planner budget. Independent inference has its own limit.
        step['timeout_s'] = None
        step["env"] = {"PYTHONUNBUFFERED": "1"}
        if 'CUBLAS_WORKSPACE_CONFIG' in plan.get('author_environment', {}):
            step['env']['CUBLAS_WORKSPACE_CONFIG'] = plan['author_environment']['CUBLAS_WORKSPACE_CONFIG']['value']
        if any(pin.startswith('dgl==') for pin in plan['requirements']['compatibility']):
            step['env']['DGLBACKEND'] = 'pytorch'
        if plan["capture"].get("device", "cpu") == "cpu":
            step["env"]["CUDA_VISIBLE_DEVICES"] = ""
        if step["kind"] == "train":
            step.update(argv=["python", "-u", f"{CAPTURE_DIR}/runtime.py", "capture"], cwd=".")
            step["artifacts"] = [f"{CAPTURE_DIR}/capture.json"] + [f"{CAPTURE_DIR}/{name}" for name in
                (series_artifact_names(plan["capture"]["expected_runs"]) if series else ["model.pt", "tensors.pt"])]
        steps.append(step)
    if any(step["id"] == "independent_evaluation" for step in steps):
        raise ValueError("Author step identifier collides with independent evaluation")
    steps.append({"id": "independent_evaluation", "kind": "eval", "required": True,
                  "depends_on": [step['id'] for step in steps],
                  "requires": [f"{CAPTURE_DIR}/capture.json"] + [f"{CAPTURE_DIR}/{name}" for name in
                      (series_artifact_names(plan['capture']['expected_runs']) if series else ['model.pt', 'tensors.pt'])],
                  "argv": ["python", "-u", f"{CAPTURE_DIR}/runtime.py", "evaluate"], "cwd": ".",
                  "timeout_s": 300,
                  "env": {"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"},
                  "artifacts": [f"{CAPTURE_DIR}/independent_metrics.json"]})
    return {"files": {f"{CAPTURE_DIR}/{name}": digest(destination / name)
                       for name in runtime_files}, "steps": steps}


def series_artifact_names(runs):
    return [f"run_{index:03d}_{suffix}" for index in range(runs) for suffix in ("model.pt", "tensors.pt")]


def _reported_accuracy(plan, execution, independent_metrics):
    identifier = next(step["id"] for step in plan["steps"] if step["kind"] == "train")
    step = next(item for item in execution["steps"] if item["id"] == identifier)
    log_root = Path(execution["run_dir"]).resolve(strict=True)
    stdout_path = Path(step["stdout_path"]).resolve(strict=True)
    if (stdout_path != log_root / f"{identifier}.stdout.log" or not stdout_path.is_file()
            or stdout_path.stat().st_size > 64 * 1024 * 1024):
        raise ValueError("Author metric log must be the bounded complete owned training stdout file")
    stdout = stdout_path.read_text(encoding="utf-8", errors="strict")
    reported = plan["capture"]["reported_metric"]
    pattern = re.escape(reported["label"]) + r"\s*[:=]?\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    values = re.findall(pattern, stdout)
    if not values:
        raise ValueError("The completed author training log has no declared final accuracy")
    from decimal import Decimal
    divisor = 100 if reported["unit"] == "percent" else 1

    def parsed(literal):
        value = float(literal)
        if not math.isfinite(value):
            raise ValueError("The author accuracy is non-finite")
        # Half of EACH value's least printed decimal digit is its actual
        # rounding allowance, including scientific notation and percent units.
        rounding = 0.5 * 10.0 ** Decimal(literal).as_tuple().exponent
        return {"value": value / divisor, "rounding_tolerance": rounding / divisor + 1e-8,
                "literal": literal}

    contract = plan['capture']
    series = contract['kind'] == 'torch_classification_series'
    if series and len(values) != 1:
        expected = contract['expected_runs']
        if len(values) != expected or contract.get('aggregation') != 'mean':
            raise ValueError('Author native series metric log must contain one aggregate or exactly '
                             + str(expected) + ' ordered per-run values')
        independent = independent_metrics.get('runs')
        if not isinstance(independent, list) or len(independent) != expected:
            raise ValueError('Author per-run metrics require every independent native repetition')
        reconciled = []
        for index, (literal, evaluated) in enumerate(zip(values, independent)):
            row = parsed(literal)
            actual = evaluated.get('accuracy')
            if (evaluated.get('index') != index or type(actual) not in (int, float)
                    or not math.isfinite(actual) or not 0 <= actual <= 1
                    or abs(row['value'] - actual) > row['rounding_tolerance']):
                raise ValueError('Author printed accuracy and fresh model evaluation disagree for native run '
                                 + str(index))
            reconciled.append({**row, 'index': index, 'independent_value': actual, 'pass': True})
        return {'value': sum(row['value'] for row in reconciled) / expected,
                'rounding_tolerance': sum(row['rounding_tolerance'] for row in reconciled) / expected,
                'unit': reported['unit'], 'label': reported['label'], 'aggregation': 'mean',
                'source': 'ordered_per_run_author_output', 'per_run': reconciled}
    result = {**parsed(values[-1]), 'unit': reported['unit'], 'label': reported['label']}
    if series:
        result.update(aggregation='mean', source='author_aggregate', per_run=[])
    return result


def verify_label_layout_receipts(captured, evaluated):
    """Reconcile the lossless label evidence recomputed by the fresh evaluator."""
    metadata = captured.get('label_normalization')
    independent = evaluated.get('label_normalization')
    if metadata is None and independent is None:
        return  # Backwards-compatible, one-dimensional legacy evidence.
    keys = {'version', 'original_shape', 'original_dtype', 'original_numpy_dtype', 'original_sha256',
            'normalized_shape', 'normalized_dtype', 'normalized_sha256', 'transformation'}
    if not isinstance(metadata, dict) or set(metadata) != keys or metadata != independent:
        raise ValueError('Training and independent label normalization evidence disagree')
    shape = metadata['original_shape']
    dtype = metadata['original_numpy_dtype']
    dtype_match = re.fullmatch(r'([<>])([iu])(2|4|8)|([|])([iu])1', dtype) if isinstance(dtype, str) else None
    original_dtype = ('torch.' + ('uint' if (dtype_match[2] or dtype_match[5]) == 'u' else 'int')
                      + str(int(dtype_match[3] or 1) * 8)) if dtype_match else None
    if (type(metadata['version']) is not int or metadata['version'] != 2
            or not isinstance(shape, list) or len(shape) not in {1, 2}
            or any(type(n) is not int or n <= 0 for n in shape)
            or len(shape) == 2 and shape[1] != 1
            or shape[0] != captured.get('total_samples')
            or metadata['normalized_shape'] != [shape[0]]
            or type(metadata['normalized_shape']) is not list
            or any(type(n) is not int for n in metadata['normalized_shape'])
            or original_dtype is None or metadata['original_dtype'] != original_dtype
            or metadata['normalized_dtype'] != 'torch.int64'
            or metadata['transformation'] != ('squeeze_column' if len(shape) == 2 else 'identity')
            or any(not isinstance(metadata[k], str) or not re.fullmatch(r'[0-9a-f]{64}', metadata[k])
                   for k in ('original_sha256', 'normalized_sha256'))
            or dtype == ('<i8' if sys.byteorder == 'little' else '>i8')
               and metadata['original_sha256'] != metadata['normalized_sha256']):
        raise ValueError('Label normalization lacks a complete lossless integer layout receipt')


def verify_capture(plan, workspace, execution, spec_hash):
    """Accept only completed owned processes and their independently checked files."""
    expected_ids = [step["id"] for step in plan["steps"]] + ["independent_evaluation"]
    records = execution.get("steps", [])
    for record in [execution, *records]:
        receipt = record.get('cleanup_receipt')
        if (record.get('cleanup_unconfirmed') or record.get('process_cleanup_confirmed') is False
                or isinstance(receipt, dict) and receipt.get('process_cleanup_confirmed') is False):
            raise ValueError('Every required process must have confirmed cleanup before independent acceptance')
    if (execution.get("success") is not True or execution.get("skipped")
            or [record.get("id") for record in records] != expected_ids
            or any(record.get("success") is not True or record.get("executed") is not True
                   or record.get("exit_code") != 0 or record.get("timed_out") or record.get("cancelled")
                   for record in records)):
        raise ValueError("Every required author and independent evaluation process must finish successfully")
    root = Path(workspace) / CAPTURE_DIR
    capture, metrics = read_json(root / "capture.json"), read_json(root / "independent_metrics.json")
    for record in (capture, metrics):
        if record.get("spec_sha256") != spec_hash or record.get("pass") is not True:
            raise ValueError("Independent runtime evidence does not match the frozen experiment")
    from src.experiments.strict_numeric_compatibility import verify_numeric_receipts
    configuration = read_json(root / 'config.json')
    if (configuration.get('spec_sha256') != spec_hash or configuration.get('capture') != plan['capture']
            or configuration.get('train') != next(step for step in plan['steps'] if step['kind'] == 'train')):
        raise ValueError('Strict numeric runtime configuration differs from the frozen experiment')
    numeric_repairs = verify_numeric_receipts(configuration, workspace, capture, metrics)
    series = plan["capture"]["kind"] == "torch_classification_series"
    if series:
        verify_series_receipts(plan["capture"], root, capture, metrics)
    else:
        verify_label_layout_receipts(capture, metrics)
    if ((not series and capture.get("optimizer_steps") != plan["capture"]["expected_optimizer_steps"])
            or (not (series and isinstance(plan['capture']['expected_test_samples'], dict))
                and capture.get("test_samples") != plan["capture"]["expected_test_samples"])
            or capture.get("parameters_changed") is not True
            or metrics.get("test_samples") != capture["test_samples"]
            or metrics.get("capture_sha256") != digest(root / "capture.json")
            or metrics.get("predictions_match") is not True
            or metrics.get("numpy_torch_crosscheck") is not True):
        raise ValueError("Training updates, complete test split or independent prediction identity failed")
    for name in series_artifact_names(plan["capture"]["expected_runs"]) if series else ("model.pt", "tensors.pt"):
        if capture.get("files_sha256", {}).get(name) != digest(root / name):
            raise ValueError("Training artifact changed after independent evaluation")
    accuracy, loss = metrics.get("accuracy"), metrics.get("cross_entropy")
    if (isinstance(accuracy, bool) or not isinstance(accuracy, (int, float))
            or not math.isfinite(accuracy) or not 0 <= accuracy <= 1
            or isinstance(loss, bool) or not isinstance(loss, (int, float))
            or not math.isfinite(loss) or loss < 0):
        raise ValueError("Independent metrics are missing, invalid or non-finite")
    reported = _reported_accuracy(plan, execution, metrics)
    if abs(reported["value"] - accuracy) > reported["rounding_tolerance"]:
        raise ValueError("Author printed accuracy and fresh model evaluation disagree")
    comparisons = []
    for metric in plan["metrics"]:
        actual = accuracy if metric["name"] == "accuracy" else loss
        if metric["unit"] == "percent":
            actual *= 100
        tolerance = abs(metric["reference"]) * metric["tolerance_relative"]
        passed = (actual >= metric["reference"] - tolerance if metric["direction"] == "maximize"
                  else actual <= metric["reference"] + tolerance)
        comparisons.append({**metric, "actual": actual, "pass": passed,
                            "absolute_tolerance": tolerance})
    accepted = all(item["pass"] for item in comparisons)
    return {"status": "reproduced" if accepted else "reference_not_met", "is_reproduced": accepted,
            "result_level": "reproduced" if accepted else "experiment_completed",
            "reason": "完整作者训练与独立评估通过，所选论文实验指标达到预设容差" if accepted else
                      "完整作者训练与独立评估已完成，指标未达到论文参考值的预设容差",
            "scope": "selected_paper_experiment", "protocol_pass": True,
            "independent_metrics_pass": True, "comparisons": comparisons,
            "completion_checks": {"required_processes_exited": True,
                "full_training_and_test_capture": True, "all_native_runs_evaluated": True,
                "fresh_model_predictions_verified": True, "author_metric_reconciled": True,
                "paper_reference_met": accepted},
            "metrics_comparison": {"paper": {item["name"]: item["reference"] for item in comparisons},
                                   "actual": {item["name"]: item["actual"] for item in comparisons},
                                   "paper_units": {item["name"]: item["unit"] for item in comparisons},
                                   "actual_units": {item["name"]: item["unit"] for item in comparisons}},
            "metric_records": [{"name": item["name"], "value": item["actual"], "unit": item["unit"],
                                "spec_sha256": spec_hash, "source": "independent_evaluation",
                                "split": "test", "stage": "eval", "direction": item["direction"]}
                               for item in comparisons],
            "training_summary": {"optimizer_steps": capture["optimizer_steps"],
                                 "steps_completed": capture["optimizer_steps"],
                                 "runs_completed": len(capture['runs']) if series else 1,
                                 "runs_required": plan['capture'].get('expected_runs', 1),
                                 "test_samples": capture["test_samples"], "complete": True},
            "metrics": {item["name"]: item["actual"] for item in comparisons},
            "capture": capture, "independent_metrics": metrics, "author_reported_metric": reported,
            'numeric_compatibility': numeric_repairs}


def verify_series_receipts(contract, root, capture, metrics):
    """Reconcile every natural return, update count, full split and fresh metric."""
    runs, independent = capture.get("runs"), metrics.get("runs")
    expected = contract["expected_runs"]
    if (capture.get("kind") != "torch_classification_series" or capture.get("aggregation") != "mean"
            or metrics.get("aggregation") != "mean" or capture.get("training_device") != contract["device"]
            or metrics.get("device") != "cpu" or not isinstance(runs, list) or len(runs) != expected
            or not isinstance(independent, list) or len(independent) != expected):
        raise ValueError("Every declared native repetition must have training and fresh evaluation evidence")
    for index, (run, evaluated) in enumerate(zip(runs, independent)):
        verify_label_layout_receipts(run, evaluated)
        steps = run.get("optimizer_steps")
        rule = contract["completion"]
        loop = 'loop_counter' in contract['scope']
        samples = contract['expected_test_samples']
        if isinstance(samples, dict):
            from src.split_counts import expected_from_census
            census = run.get('split_census')
            expected_samples = expected_from_census(samples, census)
            if (evaluated.get('split_census') != census or run.get('total_samples') != sum(census)
                    or expected_from_census(samples, evaluated['split_census']) != expected_samples):
                raise ValueError('Complete label census differs between training and independent evaluation')
            if 'seeds' in samples and any(row.get('split_masks_verified') is not True
                    or type(row.get('split_seed')) is not int or row['split_seed'] != samples['seeds'][index]
                    for row in (run, evaluated)):
                raise ValueError('Seeded partition evidence differs between training and independent evaluation')
        else:
            expected_samples = samples[index]
        if (run.get("index") != index or evaluated.get("index") != index
                or (run.get('native_loop_completed') is not True if loop else run.get("natural_return") is not True)
                or run.get("parameters_changed") is not True
                or type(steps) is not int or not 0 < steps <= contract["expected_optimizer_steps"]
                or run.get("test_samples") != expected_samples
                or evaluated.get("test_samples") != run["test_samples"]
                or evaluated.get("predictions_match") is not True
                or evaluated.get("numpy_torch_crosscheck") is not True):
            raise ValueError("A native repetition lacks complete training or independent full-test evidence")
        if 'selection' in contract['scope']:
            selection = run.get('validation_selection') or {}
            value, selected_steps = selection.get('accuracy'), selection.get('optimizer_steps')
            if ((loop and run.get('author_loop_counter') != index) or selection.get('source') != contract['scope']['selection']
                    or type(selected_steps) is not int or not 0 < selected_steps <= steps
                    or type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                    or not math.isclose(value, evaluated.get('accuracy', float('nan')), rel_tol=1e-10, abs_tol=1e-8)):
                raise ValueError('Validation-selected weights do not match the original selected result')
        if rule["kind"] == "fixed_steps":
            if steps != contract["expected_optimizer_steps"]:
                raise ValueError("Native repetition did not complete all fixed optimizer steps")
        elif (type(run.get("author_epoch_counter")) is not int
              or run["author_epoch_counter"] < 0
              or (run["author_epoch_counter"] + rule["epoch_offset"]) * rule["updates_per_epoch"] != steps):
            raise ValueError("Observed updates disagree with the author's actual completion counter")
        for field in ("accuracy", "cross_entropy"):
            value = evaluated.get(field)
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or (field == "accuracy" and value > 1)):
                raise ValueError("Native repetition has an invalid independent metric")
        for name in series_artifact_names(expected)[2 * index:2 * index + 2]:
            if run.get("files_sha256", {}).get(name) != digest(root / name):
                raise ValueError("A native repetition artifact changed after evaluation")
    if (capture.get("optimizer_steps") != sum(run["optimizer_steps"] for run in runs)
            or capture.get("parameters_changed") is not True
            or capture.get('test_samples') != [run['test_samples'] for run in runs]):
        raise ValueError("Aggregate training evidence does not reconcile with every repetition")
    for field in ("accuracy", "cross_entropy"):
        if not math.isclose(metrics.get(field, float("nan")), sum(row[field] for row in independent) / expected,
                            rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Reported aggregate is not the mean of every independent repetition")
