"""Static call-site analysis for Python source (standard-library ast only).

Pure functions over source text that was read through the permission-checked
repository layer. Analysed code is never imported or executed. A RESOLVED call
means "this call expression names that definition in the source"; it is not
proof that the call runs, or which code runs, at runtime.
"""

import ast
import builtins
from dataclasses import dataclass
from typing import Any, Callable

RESOLVED, EXTERNAL, BUILTIN, UNRESOLVED = "RESOLVED", "EXTERNAL", "BUILTIN", "UNRESOLVED"
_BUILTINS = frozenset(dir(builtins))
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class ModuleInfo:
    path: str
    tree: ast.Module
    lines: list[str]
    defs: dict[str, tuple[int, str]]            # top-level name -> (line, "function" | "class")
    classes: dict[str, dict[str, int]]          # class -> method -> line
    imports: dict[str, list[dict[str, Any]]]    # local name -> bindings (one per import statement)


def _module_file(dotted: str, base: str, files: set[str]) -> str | None:
    relative = dotted.replace(".", "/")
    prefix = f"{base}/" if base else ""
    for candidate in (f"{prefix}{relative}.py", f"{prefix}{relative}/__init__.py"):
        if candidate in files:
            return candidate
    return None


def _bases(importer: str, level: int) -> list[str]:
    directory = importer.rsplit("/", 1)[0] if "/" in importer else ""
    if level == 0:  # package-absolute from the repository root, or script-style sibling
        return list(dict.fromkeys(["", directory]))
    for _ in range(level - 1):
        if not directory:
            return []
        directory = directory.rsplit("/", 1)[0] if "/" in directory else ""
    return [directory]


def _module_level(body: list[ast.stmt]):
    """Module-level statements, including inside if/try/with, never inside defs."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.With, ast.AsyncWith)) or (
                hasattr(ast, "TryStar") and isinstance(node, ast.TryStar)):
            for block in ("body", "orelse", "finalbody"):
                yield from _module_level(getattr(node, block, []))
            for handler in getattr(node, "handlers", []):
                yield from _module_level(handler.body)


def analyse_module(path: str, source: str, files: set[str]) -> ModuleInfo | None:
    """Parse one Python file; None if it is not Python or does not parse."""
    if not path.endswith(".py"):
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    info = ModuleInfo(path, tree, source.splitlines(), {}, {}, {})
    for node in _module_level(tree.body):
        if isinstance(node, _FUNCTIONS):
            info.defs.setdefault(node.name, (node.lineno, "function"))
        elif isinstance(node, ast.ClassDef):
            info.defs.setdefault(node.name, (node.lineno, "class"))
            info.classes[node.name] = {item.name: item.lineno for item in node.body
                                       if isinstance(item, _FUNCTIONS)}
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                dotted = alias.name if alias.asname else local
                found = {_module_file(dotted, base, files) for base in _bases(path, 0)} - {None}
                info.imports.setdefault(local, []).append(
                    {"line": node.lineno, "targets": [("module", p, None) for p in sorted(found)]})
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                targets = set()
                for base in _bases(path, node.level):
                    joined = ".".join(part for part in (node.module, alias.name) if part)
                    module = _module_file(joined, base, files)
                    if module:
                        targets.add(("module", module, None))
                        continue
                    parent = (_module_file(node.module, base, files) if node.module
                              else (f"{base}/__init__.py" if base else "__init__.py"))
                    if parent in files:
                        targets.add(("symbol", parent, alias.name))
                info.imports.setdefault(local, []).append(
                    {"line": node.lineno, "targets": sorted(targets)})
    return info


def binding(info: ModuleInfo, name: str) -> tuple[str, Any, list[int]]:
    """('module'|'symbol', target, import lines), ('external', None, lines),
    or ('ambiguous', targets, lines) when imports bind the name differently."""
    bindings = info.imports.get(name, [])
    lines = [b["line"] for b in bindings]
    targets = {t for b in bindings for t in b["targets"]}
    if not targets:
        return "external", None, lines
    if len(targets) > 1:
        return "ambiguous", sorted(targets), lines
    kind, path, symbol = next(iter(targets))
    return kind, (path if kind == "module" else (path, symbol)), lines


def find_function(info: ModuleInfo, name: str, line: int) -> tuple[ast.AST | None, str | None]:
    """The function defined as `name` at `line`, and its enclosing class if any."""
    for node in ast.walk(info.tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, _FUNCTIONS) and item.name == name and item.lineno == line:
                    return item, node.name
    for node in ast.walk(info.tree):
        if isinstance(node, _FUNCTIONS) and node.name == name and node.lineno == line:
            return node, None
    return None, None


def _chain(expr: ast.AST) -> list[str] | None:
    if isinstance(expr, ast.Name):
        return [expr.id]
    if isinstance(expr, ast.Attribute):
        base = _chain(expr.value)
        return base + [expr.attr] if base else None
    return None


def calls_in(info: ModuleInfo, function: ast.AST, enclosing_class: str | None,
             load: Callable[[str], ModuleInfo | None]) -> list[dict[str, Any]]:
    """Every call expression in `function`, classified. First occurrence per expression."""
    arguments = function.args
    parameters = {a.arg for a in arguments.posonlyargs + arguments.args + arguments.kwonlyargs}
    parameters |= {a.arg for a in (arguments.vararg, arguments.kwarg) if a}
    nested = {n.name: n.lineno for n in ast.walk(function)
              if isinstance(n, _FUNCTIONS) and n is not function}
    assigned = {n.id for n in ast.walk(function)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def via(lines_in: ModuleInfo, numbers: list[int]) -> list[dict[str, Any]]:
        return [{"path": lines_in.path, "line": n, "text": lines_in.lines[n - 1]}
                for n in numbers if 0 < n <= len(lines_in.lines)]

    def symbol(path: str, name: str, trail: list[dict[str, Any]], hops: int = 1) -> tuple:
        module = load(path)
        if module is None:
            return UNRESOLVED, f"{path} could not be analysed", None, trail
        if name in module.defs:
            line, kind = module.defs[name]
            return RESOLVED, f"defined in {path}", {"path": path, "line": line, "name": name,
                                                    "kind": kind}, trail
        if name in module.imports and hops > 0:  # one re-export hop
            kind, target, lines = binding(module, name)
            if kind == "symbol":
                return symbol(target[0], target[1], trail + via(module, lines), hops - 1)
        return UNRESOLVED, f"{name} is not defined in {path}", None, trail

    def classify(expr: ast.AST) -> tuple:
        chain = _chain(expr)
        if chain is None:
            return UNRESOLVED, "dynamic call expression; target decided at runtime", None, []
        base, *rest = chain
        if not rest:
            if base in nested:
                return RESOLVED, "nested function", {"path": info.path, "line": nested[base],
                                                     "name": base, "kind": "function"}, []
            if base in parameters or base in assigned:
                return UNRESOLVED, f"{base} is a parameter or local value; target decided at runtime", None, []
            if base in info.defs:
                line, kind = info.defs[base]
                return RESOLVED, "defined in the same module", {"path": info.path, "line": line,
                                                                "name": base, "kind": kind}, []
            if base in info.imports:
                kind, target, lines = binding(info, base)
                if kind == "symbol":
                    return symbol(target[0], target[1], via(info, lines))
                if kind == "ambiguous":
                    return UNRESOLVED, f"{base} is imported from different places", None, via(info, lines)
                if kind == "external":
                    return EXTERNAL, "not imported from an authorised repository file", None, []
                return UNRESOLVED, f"{base} is a module, not a function", None, []
            if base in _BUILTINS:
                return BUILTIN, "Python builtin", None, []
            return UNRESOLVED, f"{base} is not defined or imported in this module", None, []
        if base in ("self", "cls"):
            methods = info.classes.get(enclosing_class or "", {})
            if len(rest) == 1 and rest[0] in methods:
                return RESOLVED, "method of the enclosing class (subclasses may override)", {
                    "path": info.path, "line": methods[rest[0]], "name": rest[0], "kind": "function"}, []
            return UNRESOLVED, "attribute of self; target decided at runtime", None, []
        if base in parameters or base in assigned:
            return UNRESOLVED, f"method on runtime value {base}", None, []
        if base not in info.imports:
            return UNRESOLVED, f"{base} is not an imported module", None, []
        kind, target, lines = binding(info, base)
        if kind == "external":
            return EXTERNAL, "not imported from an authorised repository file", None, []
        if kind == "ambiguous":
            return UNRESOLVED, f"{base} is imported from different places", None, via(info, lines)
        if kind != "module":
            return UNRESOLVED, f"attribute of imported object {base}", None, []
        trail, current = via(info, lines), target
        for attribute in rest[:-1]:  # e.g. existing_agent.repo.search(...)
            module = load(current)
            if module is None or attribute not in module.imports:
                return UNRESOLVED, f"{attribute} is not an imported module of {current}", None, trail
            kind, target, lines = binding(module, attribute)
            if kind != "module":
                return UNRESOLVED, f"{attribute} in {current} is not a single repository module", None, trail
            trail, current = trail + via(module, lines), target
        return symbol(current, rest[-1], trail)

    parents = {child: node for node in ast.walk(function) for child in ast.iter_child_nodes(node)}

    def condition(call: ast.AST) -> dict[str, Any] | None:
        """Innermost construct inside `function` that makes `call` run only on some paths."""
        child, node = call, parents.get(call)
        while node is not None and node is not function:
            kind = None
            if isinstance(node, (ast.If, ast.IfExp, ast.While)) and child is not node.test:
                kind = {ast.If: "if/else branch", ast.IfExp: "conditional expression",
                        ast.While: "while loop"}[type(node)]
            elif isinstance(node, (ast.For, ast.AsyncFor)) and child is not node.iter:
                kind = "for loop"
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                kind = "comprehension"
            elif isinstance(node, ast.ExceptHandler):
                kind = "except handler"
            elif isinstance(node, ast.Try) and child in node.orelse:
                kind = "try/else branch"
            elif isinstance(node, ast.BoolOp) and child is not node.values[0]:
                kind = "short-circuit and/or"
            elif isinstance(node, ast.match_case):
                kind = "match case"
            elif isinstance(node, _FUNCTIONS + (ast.Lambda,)):
                kind = "nested function or lambda (runs only if called)"
            if kind:
                line = getattr(node, "lineno", None) or getattr(node.pattern, "lineno", 0)
                text = info.lines[line - 1].strip() if 0 < line <= len(info.lines) else ""
                return {"kind": kind, "line": line, "text": text}
            child, node = node, parents.get(node)
        return None

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for node in sorted((n for n in ast.walk(function) if isinstance(n, ast.Call)),
                       key=lambda n: (n.lineno, n.col_offset)):
        expression = ast.unparse(node.func)[:80]
        if expression in seen:
            continue
        seen.add(expression)
        status, reason, target, trail = classify(node.func)
        found.append({"expr": expression, "line": node.lineno, "status": status,
                      "reason": reason, "target": target, "via": trail,
                      "condition": condition(node),
                      "text": info.lines[node.lineno - 1] if node.lineno <= len(info.lines) else ""})
    return found
