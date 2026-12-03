"""Recognize a small, provably literal Python process wrapper without running it.

This is deliberately incomplete source analysis. Unknown calls, imports, values
and control flow leave the original entrypoint alone. In particular, this is not
a replacement interpreter or a way to choose a different author experiment.
"""
import ast
from copy import deepcopy
from dataclasses import dataclass
import posixpath
import re
import shlex


class _Unresolved(Exception):
    pass


class _Returned(Exception):
    def __init__(self, value):
        self.value = value


@dataclass(frozen=True)
class _Module:
    name: str


@dataclass(frozen=True)
class _Function:
    node: ast.FunctionDef


@dataclass(frozen=True)
class _Operation:
    name: str
    receiver: object = None


@dataclass(frozen=True)
class _Items:
    receiver: dict


_UNKNOWN = object()
_INTERPRETER = object()
_STDLIB = {'os', 'sys', 'copy', 'json', 'datetime', 'subprocess'}
_BUILTINS = {'dict', 'list', 'tuple', 'str', 'int', 'float', 'bool', 'len', 'range', 'print'}
_LAUNCHES = {'os.system', 'subprocess.run', 'subprocess.call', 'subprocess.check_call',
             'subprocess.check_output', 'subprocess.Popen'}


class _LiteralWrapper:
    """Propagate bounded primitives through an explicit, closed AST grammar."""

    def __init__(self, text, cwd, inventory):
        self.text, self.cwd, self.inventory = text, cwd, inventory
        self.globals = {'__name__': '__main__'}
        self.launches, self.remaining, self.depth, self.items_depth = [], 4000, 0, 0

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise _Unresolved

    def assign(self, target, value, env):
        if isinstance(value, _Items):
            raise _Unresolved  # A stored live view needs wider alias/lifetime analysis.
        if isinstance(target, ast.Name):
            if target.id.startswith('__') and target.id.endswith('__'):
                raise _Unresolved
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (list, tuple)):
            if len(target.elts) != len(value):
                raise _Unresolved
            for item, part in zip(target.elts, value):
                self.assign(item, part, env)
        elif isinstance(target, ast.Subscript):
            if self.items_depth:
                raise _Unresolved  # Do not approximate mutation during dictionary-view iteration.
            receiver, key = self.expr(target.value, env), self.expr(target.slice, env)
            if not isinstance(receiver, dict) or not isinstance(key, (str, int)):
                raise _Unresolved
            receiver[key] = value
            if len(receiver) > 64:
                raise _Unresolved
        else:
            raise _Unresolved

    def block(self, statements, env):
        for node in statements:
            self.tick()
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name not in _STDLIB:
                        raise _Unresolved
                    env[alias.asname or alias.name] = _Module(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level or node.module not in _STDLIB:
                    raise _Unresolved
                for alias in node.names:
                    operation = node.module + '.' + alias.name
                    if operation not in _LAUNCHES | {'copy.deepcopy'}:
                        raise _Unresolved
                    env[alias.asname or alias.name] = _Operation(operation)
            elif isinstance(node, ast.FunctionDef):
                args = node.args
                if (self.depth or node.decorator_list or node.returns or args.defaults or args.kw_defaults
                        or args.vararg or args.kwarg or args.kwonlyargs
                        or any(arg.annotation for arg in (*args.posonlyargs, *args.args))):
                    raise _Unresolved
                env[node.name] = _Function(node)
            elif isinstance(node, ast.Assign):
                value = self.expr(node.value, env)
                for target in node.targets:
                    self.assign(target, value, env)
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
                left, right = self.expr(node.target, env), self.expr(node.value, env)
                self.assign(node.target, self.add(left, right), env)
            elif isinstance(node, ast.Expr):
                self.expr(node.value, env)
            elif isinstance(node, ast.For):
                values = self.expr(node.iter, env)
                items = isinstance(values, _Items)
                if items:
                    values = tuple(values.receiver.items())
                if not isinstance(values, (list, tuple, range)) or len(values) > 32:
                    raise _Unresolved
                self.items_depth += int(items)
                try:
                    for value in values:
                        self.assign(node.target, value, env)
                        self.block(node.body, env)
                finally:
                    self.items_depth -= int(items)
                self.block(node.orelse, env)
            elif isinstance(node, ast.If):
                condition = self.expr(node.test, env)
                if condition is _UNKNOWN:
                    raise _Unresolved
                self.block(node.body if condition else node.orelse, env)
            elif isinstance(node, ast.Return):
                raise _Returned(self.expr(node.value, env) if node.value else None)
            elif not isinstance(node, ast.Pass):
                raise _Unresolved

    def add(self, left, right):
        if (type(left) is str and type(right) is str
                or type(left) in (int, float) and type(right) in (int, float)):
            value = left + right
            if isinstance(value, str) and len(value) > 16000:
                raise _Unresolved
            return value
        raise _Unresolved

    def expr(self, node, env):
        self.tick()
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _BUILTINS:
                return _Operation(node.id)
            raise _Unresolved
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) <= 64:
            values = [self.expr(item, env) for item in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.Dict) and len(node.keys) <= 64 and all(node.keys):
            return {self.expr(key, env): self.expr(value, env) for key, value in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            value, key = self.expr(node.value, env), self.expr(node.slice, env)
            if isinstance(value, (dict, list, tuple, str)) and isinstance(key, (str, int)):
                return value[key]
            raise _Unresolved
        if isinstance(node, ast.Attribute):
            value = self.expr(node.value, env)
            if isinstance(value, _Module):
                name = value.name + '.' + node.attr
                if name == 'sys.executable':
                    return _INTERPRETER  # Only its identity, never a guessed executable path.
                if name in _LAUNCHES | {'copy.deepcopy'}:
                    return _Operation(name)
            if isinstance(value, dict) and node.attr in {'items', 'copy'}:
                return _Operation('dict.' + node.attr, value)
            raise _Unresolved
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.add(self.expr(node.left, env), self.expr(node.right, env))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = self.expr(node.operand, env)
            if type(value) in (int, float):
                return -value if isinstance(node.op, ast.USub) else value
            raise _Unresolved
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            left, right = self.expr(node.left, env), self.expr(node.comparators[0], env)
            if left is _UNKNOWN or right is _UNKNOWN:
                raise _Unresolved
            return (left == right) if isinstance(node.ops[0], ast.Eq) else (left != right)
        if isinstance(node, ast.Call):
            function = self.expr(node.func, env)
            args = [self.expr(arg, env) for arg in node.args]
            if any(keyword.arg is None for keyword in node.keywords):
                raise _Unresolved
            kwargs = {keyword.arg: self.expr(keyword.value, env) for keyword in node.keywords}
            if isinstance(function, _Function):
                definition = function.node
                parameters = [*definition.args.posonlyargs, *definition.args.args]
                if kwargs or len(args) != len(parameters) or self.depth >= 8:
                    raise _Unresolved
                local = dict(self.globals)
                # Python decides local bindings for the entire function, even
                # when the assignment follows a read or sits in a dead branch.
                for statement in definition.body:
                    for item in ast.walk(statement):
                        if isinstance(item, (ast.Global, ast.Nonlocal, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            raise _Unresolved
                        if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del)):
                            local[item.id] = _UNKNOWN
                        if isinstance(item, ast.alias):
                            local[item.asname or item.name.split('.')[0]] = _UNKNOWN
                local.update((parameter.arg, value) for parameter, value in zip(parameters, args))
                self.depth += 1
                try:
                    self.block(definition.body, local)
                except _Returned as returned:
                    return returned.value
                finally:
                    self.depth -= 1
                return None
            if isinstance(function, _Operation):
                return self.operation(function, args, kwargs, node)
        raise _Unresolved

    def operation(self, function, args, kwargs, node):
        name = function.name
        if name in _LAUNCHES:
            self.launch(name, args, kwargs, node)
            return _UNKNOWN  # A child status is never presumed successful.
        if kwargs or any(value is _UNKNOWN for value in args):
            raise _Unresolved
        if name == 'dict' and not args:
            return {}
        if name == 'copy.deepcopy' and len(args) == 1:
            if not self.primitive(args[0]):
                raise _Unresolved
            return deepcopy(args[0])
        if name == 'dict.items' and not args:
            return _Items(function.receiver)
        if name == 'dict.copy' and not args:
            return function.receiver.copy()
        if name == 'range' and 1 <= len(args) <= 3 and all(type(value) is int for value in args):
            values = range(*args)
            if len(values) <= 32:
                return values
        if name in {'str', 'int', 'float', 'bool'} and len(args) == 1:
            value = args[0]
            if type(value) in (str, int, float, bool, type(None)):
                return {'str': str, 'int': int, 'float': float, 'bool': bool}[name](value)
        if name == 'len' and len(args) == 1 and self.primitive(args[0]):
            return len(args[0])
        if name in {'list', 'tuple'} and len(args) == 1 and isinstance(args[0], (list, tuple, range)):
            return list(args[0]) if name == 'list' else tuple(args[0])
        if name == 'print':
            return None  # Source analysis emits no author output.
        raise _Unresolved

    def primitive(self, value, depth=0):
        if depth > 8:
            return False
        if type(value) in (str, int, float, bool, type(None)):
            return True
        if type(value) in (list, tuple):
            return len(value) <= 64 and all(self.primitive(part, depth + 1) for part in value)
        if type(value) is dict:
            return len(value) <= 64 and all(self.primitive(key, depth + 1) and self.primitive(part, depth + 1)
                                           for key, part in value.items())
        return False

    def launch(self, name, args, kwargs, node):
        permitted = {'cwd', 'shell'}
        if name == 'subprocess.run':
            permitted |= {'check', 'text', 'encoding', 'capture_output'}
        if len(args) != 1 or set(kwargs) - permitted:
            raise _Unresolved
        if name == 'os.system' and kwargs:
            raise _Unresolved
        for key in {'shell', 'check', 'text', 'capture_output'} & kwargs.keys():
            if type(kwargs[key]) is not bool:
                raise _Unresolved
        if 'encoding' in kwargs and not isinstance(kwargs['encoding'], str):
            raise _Unresolved
        command = args[0]
        normalized_interpreter = False
        if isinstance(command, str):
            if (name != 'os.system'
                    or not re.fullmatch(r'[A-Za-z0-9_./:+,= \t-]+', command)):
                raise _Unresolved
            argv = shlex.split(command)
        elif isinstance(command, (list, tuple)) and command:
            if kwargs.get('shell'):
                raise _Unresolved
            normalized_interpreter = command[0] is _INTERPRETER
            if not all(isinstance(value, str) for value in command[1:]):
                raise _Unresolved
            argv = ['python' if normalized_interpreter else command[0], *command[1:]]
        else:
            raise _Unresolved
        if len(argv) < 2 or argv[0] not in {'python', 'python3'}:
            raise _Unresolved
        cwd = self.cwd
        if 'cwd' in kwargs:
            directory = kwargs['cwd']
            if not isinstance(directory, str) or ':' in directory or '\\' in directory or directory.startswith('/'):
                raise _Unresolved
            cwd = posixpath.normpath(posixpath.join(cwd, directory))
        if cwd == '..' or cwd.startswith('../'):
            raise _Unresolved
        index = 2 if argv[1] == '-u' else 1
        if index >= len(argv):
            raise _Unresolved
        target = argv[index]
        if target == '-m' and index + 1 < len(argv):
            module = argv[index + 1]
            if not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*', module):
                raise _Unresolved
            base = posixpath.join(cwd, module.replace('.', '/'))
            candidates = [base + '.py', posixpath.join(base, '__main__.py')]
        elif target.endswith('.py') and ':' not in target and '\\' not in target and not target.startswith('/'):
            candidates = [posixpath.join(cwd, target)]
        else:
            raise _Unresolved
        paths = [posixpath.normpath(path) for path in candidates]
        present = [path for path in paths if path in self.inventory and not path.startswith('../')]
        if len(present) != 1:
            raise _Unresolved
        source_path = present[0]
        self.launches.append({'argv': argv, 'cwd': cwd, 'source_path': source_path,
                              'line': node.lineno, 'quote': ast.get_source_segment(self.text, node),
                              **({'interpreter_source': 'sys.executable'} if normalized_interpreter else {})})


def single_python_launcher(text, *, cwd='.', inventory=()):
    """Return evidence only for one statically resolved, solely delegated run.

    Multiple launches remain native batch entrypoints; this guard must never
    flatten their repetitions into a single child invocation. A returned argv is
    source evidence for model review, never a generated fallback command.
    """
    try:
        tree = ast.parse(text)
        # Even a stdlib-looking import can be a frozen local training module.
        local_names = set()
        for name in inventory:
            for root in {cwd, '.'}:
                relative = posixpath.relpath(name, root)
                if relative != '..' and not relative.startswith('../'):
                    local_names.add(relative.split('/')[0].removesuffix('.py'))
        if local_names & _STDLIB:
            return None
        from src.author_command_inference import _training_evidence
        if _training_evidence(tree, text):
            return None
        wrapper = _LiteralWrapper(text, cwd, set(inventory))
        wrapper.block(tree.body, wrapper.globals)
        return wrapper.launches[0] if len(wrapper.launches) == 1 else None
    except (_Unresolved, _Returned, ValueError, TypeError, KeyError, IndexError,
            SyntaxError, OverflowError, RecursionError, MemoryError):
        return None
