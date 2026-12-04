"""Read shapes from bounded, flat torch.save tensor dictionaries without unpickling."""
import hashlib
import io
import pickletools
import re
import zipfile
from dataclasses import dataclass

from src.safety.paths import workspace_path


@dataclass(frozen=True)
class _Symbol:
    name: str


@dataclass(frozen=True)
class _Storage:
    elements: int
    member: str
    dtype: str


@dataclass(frozen=True)
class _Tensor:
    shape: tuple
    storage: _Storage
    offset: int
    strides: tuple


_STORAGE_BYTES = {'torch ' + dtype + 'Storage': size for dtype, size in {
    'Bool': 1, 'Byte': 1, 'Char': 1, 'Short': 2, 'Int': 4, 'Long': 8,
    'Half': 2, 'BFloat16': 2, 'Float': 4, 'Double': 8}.items()}
_MARK = object()


def _storage(spec, members, prefix):
    if not isinstance(spec, tuple) or len(spec) != 5:
        raise ValueError('Unsupported tensor storage description')
    tag, dtype, key, device, count = spec
    if not (tag == 'storage' and isinstance(dtype, _Symbol) and type(key) is str and key.isdecimal()
            and type(device) is str and re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device)
            and type(count) is int and count > 0):
        raise ValueError('Unsupported tensor storage metadata')
    size = _STORAGE_BYTES.get(dtype.name)
    name = prefix + 'data/' + key
    if size is None or name not in members or count * size != members[name].file_size:
        raise ValueError('Tensor storage member size differs from its declaration')
    return _Storage(count, name, dtype.name)


def _reduce(symbol, args):
    if symbol == _Symbol('collections OrderedDict') and args == ():
        return {}  # Only the empty hook dictionary is supported.
    if symbol != _Symbol('torch._utils _rebuild_tensor_v2') or not isinstance(args, tuple) or len(args) != 6:
        raise ValueError('Unsupported operation in tensor metadata')
    storage, offset, shape, strides, requires_grad, hooks = args
    if (not isinstance(storage, _Storage) or type(offset) is not int or offset < 0
            or not isinstance(shape, tuple) or not 1 <= len(shape) <= 8
            or not isinstance(strides, tuple) or len(shape) != len(strides)
            or not all(type(x) is int and 0 < x <= storage.elements for x in shape)
            or not all(type(x) is int and 0 <= x <= storage.elements for x in strides)
            or type(requires_grad) is not bool or type(hooks) is not dict or hooks
            or offset + sum((s-1)*k for s,k in zip(shape,strides)) >= storage.elements):
        raise ValueError('Invalid tensor shape or storage span')
    return _Tensor(shape, storage, offset, strides)


def _metadata(raw, members, prefix):
    """Interpret literal metadata opcodes. GLOBAL and REDUCE never call archive-supplied functions."""
    stack, memo = [], {}
    for count, (op, arg, pos) in enumerate(pickletools.genops(raw)):
        name = op.name
        if count > 4096 or len(stack) > 256:
            raise ValueError('Tensor metadata exceeds the inspection limit')
        if name == 'PROTO' and pos == 0 and arg == 2:
            continue
        if name in {'BININT', 'BININT1', 'BININT2', 'BINUNICODE'}:
            stack.append(arg)
        elif name == 'GLOBAL':
            stack.append(_Symbol(arg))
        elif name in {'BINPUT', 'LONG_BINPUT'}:
            if arg in memo:
                raise ValueError('Duplicate tensor metadata memo')
            memo[arg] = stack[-1]
        elif name in {'BINGET', 'LONG_BINGET'}:
            stack.append(memo[arg])
        elif name == 'MARK':
            stack.append(_MARK)
        elif name in {'EMPTY_DICT', 'EMPTY_TUPLE', 'NEWFALSE', 'NEWTRUE'}:
            stack.append({'EMPTY_DICT': {}, 'EMPTY_TUPLE': (), 'NEWFALSE': False, 'NEWTRUE': True}[name])
        elif name in {'TUPLE1','TUPLE2','TUPLE3'}:
            n = int(name[-1])
            if len(stack) < n:
                raise ValueError('Incomplete tensor metadata tuple')
            value = tuple(stack[-n:])
            stack[-n:] = [value]
        elif name in {'TUPLE','SETITEMS'}:
            mark = max(i for i,item in enumerate(stack) if item is _MARK)
            values = stack[mark+1:]
            del stack[mark:]
            if name == 'TUPLE':
                stack.append(tuple(values))
            else:
                if not stack or type(stack[-1]) is not dict or len(values) % 2:
                    raise ValueError('Invalid tensor dictionary')
                for key, value in zip(values[::2],values[1::2]):
                    if type(key) is not str or key in stack[-1] or not isinstance(value, _Tensor):
                        raise ValueError('Expected uniquely named dense tensors')
                    stack[-1][key] = value
        elif name == 'SETITEM':
            value, key = stack.pop(), stack.pop()
            if type(stack[-1]) is not dict or type(key) is not str or key in stack[-1] or not isinstance(value, _Tensor):
                raise ValueError('Invalid tensor dictionary entry')
            stack[-1][key] = value
        elif name == 'BINPERSID':
            stack[-1] = _storage(stack[-1],members,prefix)
        elif name == 'REDUCE':
            args, symbol = stack.pop(), stack.pop()
            stack.append(_reduce(symbol,args))
        elif name == 'STOP' and pos == len(raw)-1 and len(stack) == 1 and type(stack[0]) is dict:
            return stack[0]
        else:
            raise ValueError('Unsupported tensor archive metadata opcode')
    raise ValueError('Incomplete tensor metadata')


def _partition_counts(archive, values, masks, axis):
    import numpy as np
    tensors = [values.get(masks[name]) for name in ('train', 'validation', 'test')]
    if (axis != 1 or not all(isinstance(t, _Tensor) for t in tensors)
            or len(tensors[0].shape) != 2 or len({t.shape for t in tensors}) != 1):
        return None
    rows, columns = tensors[0].shape
    if rows * columns > 2_000_000 or columns > 100:
        return None
    arrays = []
    for tensor in tensors:
        if tensor.storage.dtype != 'torch BoolStorage' or tensor.storage.elements > 2_000_000:
            return None
        raw = archive.read(tensor.storage.member)
        mask = np.ndarray(tensor.shape, dtype='uint8', buffer=raw, offset=tensor.offset, strides=tensor.strides)
        if np.any(mask > 1):
            return None
        arrays.append(mask)
    if not np.all(arrays[0] + arrays[1] + arrays[2] == 1):
        return None
    return {name: array.sum(axis=0).tolist() for name, array in zip(('train','validation','test'), arrays)}


def frozen_tensor_evidence(workspace, filename, record, key, axis, masks=None):
    path = workspace_path(workspace, filename, 'parameter tensor evidence', must_exist=True, forbid_git=True)
    if not (path.suffix.lower() in {'.pt','.pth'} and 0 < path.stat().st_size == record['bytes'] <= 32 * 1024 * 1024):
        raise ValueError('Frozen tensor archive is unavailable or exceeds the inspection limit')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('Frozen tensor archive SHA-256 differs')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        members = {info.filename: info for info in infos}
        metadata = [i for i in infos if re.fullmatch(r'[^/]+/data\.pkl', i.filename)]
        if (len(infos) > 256 or len(members) != len(infos) or any(i.flag_bits & 1 for i in infos) or len(metadata) != 1
                or not 0 < metadata[0].file_size <= 65536):
            raise ValueError('Unsupported tensor archive directory')
        values = _metadata(archive.read(metadata[0]), members, metadata[0].filename[:-len('data.pkl')])
        tensor = values.get(key)
        if not isinstance(tensor, _Tensor):
            raise ValueError('Requested tensor is absent from the frozen archive')
        counts = _partition_counts(archive, values, masks, axis) if masks else None
    return list(tensor.shape), counts
