"""Bind native repetition bounds to dimensions of a pinned author tensor archive."""
import ast
from pathlib import Path
import zipfile

from src.frozen_tensor_shape import frozen_tensor_evidence


def _field(node, owner):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == owner:
        return node.attr


def _dataset_path(node, namespace, parameters):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _dataset_path(node.left, namespace, parameters) + _dataset_path(node.right, namespace, parameters)
    name = _field(node, namespace)
    value = parameters.get(name, {}).get('value')
    if not name or not isinstance(value, str) or not value or '/' in value or '\\' in value or value in {'.','..'}:
        raise ValueError('tensor file path is not a literal or a frozen string argument')
    return value


def _plain_assign(node, name):
    return (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name)


def _range_field(node, namespace):
    if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == 'range' and len(node.iter.args) == 1 and not node.iter.keywords):
        return _field(node.iter.args[0], namespace)


def _split_masks(loop, container, bound_key):
    """The original loop must assign all three complete mask columns to one data object."""
    if not isinstance(loop.target, ast.Name):
        return None
    roles = {'train_mask': 'train', 'val_mask': 'validation', 'test_mask': 'test'}
    for statement in loop.body:
        if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Tuple) or not isinstance(statement.value, ast.Tuple)):
            continue
        targets, columns = statement.targets[0].elts, statement.value.elts
        if len(targets) != 3 or len(columns) != 3:
            continue
        owner, masks = None, {}
        for target, column in zip(targets, columns):
            if (not isinstance(target, ast.Attribute) or target.attr not in roles
                    or not isinstance(target.value, ast.Name) or owner not in (None, target.value.id)
                    or not isinstance(column, ast.Subscript) or not isinstance(column.value, ast.Subscript)
                    or not isinstance(column.value.value, ast.Name) or column.value.value.id != container
                    or not isinstance(column.value.slice, ast.Constant) or type(column.value.slice.value) is not str):
                break
            indices = column.slice.elts if isinstance(column.slice, ast.Tuple) else []
            if (len(indices) != 2 or not isinstance(indices[0], ast.Slice) or any(ast.iter_child_nodes(indices[0]))
                    or not isinstance(indices[1], ast.Name) or indices[1].id != loop.target.id):
                break
            owner = target.value.id
            masks[roles[target.attr]] = column.value.slice.value
        if len(masks) != 3 or masks['train'] != bound_key or len(set(masks.values())) != 3:
            continue
        for other in (s for s in loop.body if s is not statement):
            if any(isinstance(n, ast.Name) and n.id == container
                   or _field(n, owner) in roles and isinstance(n.ctx, (ast.Store, ast.Del))
                   for n in ast.walk(other)):
                return None
        return statement, owner + '.test_mask', masks
    return None


def _binding(nodes, statement, loop, field, namespace, packet, workspace, step, entry, parameters):
    assignment = statement.value
    if (not isinstance(assignment, ast.Subscript) or not isinstance(assignment.value, ast.Attribute)
            or assignment.value.attr != 'shape' or not isinstance(assignment.slice, ast.Constant)
            or type(assignment.slice.value) is not int or assignment.slice.value < 0):
        raise ValueError('expected a fixed tensor key and a literal shape dimension')
    tensor = assignment.value.value
    if (not isinstance(tensor, ast.Subscript) or not isinstance(tensor.value, ast.Name)
            or not isinstance(tensor.slice, ast.Constant) or type(tensor.slice.value) is not str):
        raise ValueError('expected a named tensor from an original archive')
    key, container, axis = tensor.slice.value, tensor.value.id, assignment.slice.value
    before = nodes[:nodes.index(statement)]
    writes = [n for block in before for n in ast.walk(block)
              if isinstance(n, ast.Name) and n.id == container and isinstance(n.ctx, (ast.Store, ast.Del))]
    loads = [n for n in before if _plain_assign(n,container)]
    if len(writes) != 1 or len(loads) != 1:
        raise ValueError('the tensor archive lacks a unique unconditional load')
    load = loads[0]
    call = load.value
    if (not isinstance(call, ast.Call) or _field(call.func,'torch') != 'load' or len(call.args) != 1 or call.keywords):
        raise ValueError('the tensor archive is not a direct torch.load from a fixed path')
    source = packet['repository']['files'][entry]
    from src.discovered_repository_plan import _read_source
    if workspace is None or _read_source(workspace, entry, packet['file_inventory'][entry]['sha256'],
                                         max_bytes=2*1024*1024) != source:
        raise ValueError('the run-bound assignment differs from the frozen author source')
    tree = ast.parse(source['text'])
    if (not any(isinstance(n, ast.Import) and any(a.name == 'torch' and a.asname in (None, 'torch') for a in n.names)
                for n in tree.body) or any(
            isinstance(n, ast.Name) and n.id in {'torch', 'range'} and isinstance(n.ctx, (ast.Store, ast.Del))
            or _field(n, 'torch') == 'load' and isinstance(n.ctx, (ast.Store, ast.Del))
            or isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in {'torch', 'range'}
            for n in ast.walk(tree))):
        raise ValueError('torch.load is not bound to the original torch import')
    for block in before[before.index(load)+1:]:
        for n in ast.walk(block):
            if isinstance(n,ast.Name) and n.id == container:
                # Other dictionary values may be read, but the observed mask
                # cannot have escaped or changed before its shape is measured.
                if not any(isinstance(s, ast.Subscript) and s.value is n and isinstance(s.ctx, ast.Load)
                           and isinstance(s.slice, ast.Constant) and s.slice.value != key for s in ast.walk(block)):
                    raise ValueError('tensor archive or selected mask escapes before reading its shape')
    for block in nodes[:nodes.index(loop)]:
        for n in ast.walk(block):
            if isinstance(n, ast.Name) and n.id == namespace and isinstance(n.ctx, (ast.Store, ast.Del)):
                raise ValueError('the parsed namespace is replaced before the native series')
            if _field(n,namespace) and isinstance(n.ctx,(ast.Store,ast.Del)) and n not in statement.targets:
                raise ValueError('author CLI values change before the native series')
            if isinstance(n,ast.Name) and n.id == namespace and isinstance(n.ctx,ast.Load):
                parents = [p for p in ast.walk(block) if n in ast.iter_child_nodes(p)]
                if not all(isinstance(p,ast.Attribute) and p.value is n
                           or isinstance(p,ast.Call) and isinstance(p.func,ast.Name) and p.func.id=='print'
                           for p in parents):
                    raise ValueError('author CLI namespace escapes before the native series')
    file = (Path(step.get('cwd','.')) / _dataset_path(call.args[0],namespace,parameters)).as_posix()
    if workspace is None or file not in packet['file_inventory']:
        raise ValueError('missing SHA-bound file evidence for ' + file)
    record = packet['file_inventory'][file]
    after = nodes[nodes.index(statement) + 1:nodes.index(loop)]
    archive_reused = any(isinstance(n, ast.Name) and n.id == container for s in after for n in ast.walk(s))
    split = None if archive_reused else _split_masks(loop, container, key)
    shape, counts = frozen_tensor_evidence(workspace, file, record, key, axis, split[2] if split else None)
    if axis >= len(shape):
        raise ValueError('selected dimension is absent in the frozen tensor')
    origin = {'source':'repository','path':entry,'sha256':source['sha256'],'revision':packet['repository']['revision'],
              'quote':ast.get_source_segment(source['text'],statement)}
    binding = {'path': file, 'sha256': record['sha256'], 'bytes': record['bytes'],
               'tensor_key': key, 'shape': shape, 'axis': axis, 'loader': ast.get_source_segment(source['text'],load),
               'loop': ast.unparse(loop.iter), 'argparse_source': parameters[field]['source']}
    if counts is not None:
        binding['partition'] = {'mask_keys': split[2], 'counts': counts, 'test_indices': split[1],
                                'assignment': ast.get_source_segment(source['text'], split[0]),
                                'complete_disjoint': True}
    return {**parameters[field], 'value': shape[axis], 'source': origin, 'tensor_shape_binding': binding}


def bind_repetition_parameters(packet, workspace, entry, step, parameters):
    tree = ast.parse(packet['repository']['files'][entry]['text'])
    main_guard = ast.dump(ast.parse("__name__ == '__main__'",mode='eval').body)
    bodies = [tree.body, *(s.body for s in tree.body if isinstance(s,ast.If) and ast.dump(s.test) == main_guard)]
    for body in bodies:
        for index,parse in enumerate(body):
            if (not isinstance(parse,ast.Assign) or len(parse.targets)!=1 or not isinstance(parse.targets[0],ast.Name)
                    or not isinstance(parse.value,ast.Call) or not isinstance(parse.value.func,ast.Attribute)
                    or parse.value.func.attr != 'parse_args'):
                continue
            namespace = parse.targets[0].id
            nodes = body[index+1:]
            for loop in nodes:
                field = _range_field(loop,namespace)
                if field not in parameters:
                    continue
                writes = [n for stmt in nodes for n in ast.walk(stmt)
                          if _field(n,namespace)==field and isinstance(n.ctx,(ast.Store,ast.Del))]
                if not writes:
                    continue
                try:
                    candidates = [n for n in nodes[:nodes.index(loop)] if isinstance(n,ast.Assign)
                                  and len(n.targets)==1 and n.targets[0] is writes[0]]
                    if len(writes)!=1 or len(candidates)!=1:
                        raise ValueError('the loop bound has no unique unconditional assignment')
                    parameters[field] = _binding(nodes,candidates[0],loop,field,namespace,packet,
                                                 workspace,step,entry,parameters)
                except (ValueError,OSError,TypeError,KeyError,IndexError,zipfile.BadZipFile) as exc:
                    raise ValueError(f'Author loop parameter {field} is overwritten after argparse; '
                                     f'the CLI/default is not its effective value: {exc}') from exc


def check_capture_partition(capture, parameters, references, datasets):
    """Diagnose wrong counts using original mask slicing and immutable tensor bytes.

    This check never substitutes a count or relaxes source citation and independent capture requirements.
    """
    if capture.get('kind') != 'torch_classification_series':
        return
    for declaration in parameters.values():
        binding = declaration.get('tensor_shape_binding') or {}
        part = binding.get('partition')
        if not part or capture.get('test_indices') != part['test_indices']:
            continue
        if not any(item.get('kind') == 'bundled' and binding['path'] in item.get('paths', [])
                   for item in datasets):
            continue
        if not any(ref.get('source') == 'repository' and ref.get('path') == declaration['source']['path']
                   and ref.get('sha256') == declaration['source']['sha256'] and part['assignment'] in ref['quote']
                   for ref in references):
            continue
        runs = declaration['value']
        tests = part['counts']['test']
        samples = capture.get('expected_test_samples')
        actual = tests[0] if len(set(tests)) == 1 else tests
        stated = [samples] * runs if type(samples) is int else samples
        if capture.get('expected_runs') != runs or (not isinstance(samples, dict) and stated != tests):
            val = part['counts']['validation']
            val = val[0] if len(set(val)) == 1 else val
            raise ValueError(f"Frozen author capture counts conflict: expected_runs={capture.get('expected_runs')}, "
                f"expected_test_samples={samples}; the original selector {part['test_indices']} reads "
                f"{binding['path']} (SHA-256 {binding['sha256']}), key {part['mask_keys']['test']!r}. "
                f"Its {runs} complete, disjoint split columns have test samples={actual}, validation samples={val}. "
                f"Source: {declaration['source']['path']}: {part['assignment']}")
