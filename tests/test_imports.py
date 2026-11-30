"""Every `from <sibling> import <name>` names something that module actually defines.

The pgd_attack.py -> attack_objectives.py rename was done with a substitution that also rewrote
the imported function, leaving twelve files, eval_pipeline.py among them, importing the module as
if it were the function. Nothing failed until a job was submitted, because the import sits inside
the function that needs it. This reads the source rather than importing it, so it runs without
torch, Vista or a GPU.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"EWMBench", "submodel", "processing", "Vista", ".venv", "__pycache__", "node_modules", "causal", "surgical"}


def _files():
    for p in sorted((ROOT / "pipelines").rglob("*.py")):
        if not SKIP & set(p.parts):
            yield p


def _exported(path):
    """Top-level names a module binds: defs, classes, assignments, and its own imports."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return None
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:                         # x = 1, and also H, W = 576, 1024
                for leaf in ast.walk(t):
                    if isinstance(leaf, ast.Name):
                        names.add(leaf.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name.split(".")[0]) for a in node.names)
    return names


def test_every_local_import_names_something_that_exists():
    # the pipelines put their own directories on sys.path, so a module is addressed by basename
    modules = {}
    for p in _files():
        modules.setdefault(p.stem, []).append(p)

    missing = []
    for path in _files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            if "." in node.module:
                continue                                   # a package path, not a sibling file
            target = node.module
            if target not in modules:
                continue                                   # third-party or not in this tree
            for cand in modules[target]:
                exported = _exported(cand)
                if exported is None:
                    continue
                for alias in node.names:
                    if alias.name != "*" and alias.name not in exported:
                        missing.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} imports "
                            f"{alias.name!r} from {target}, which does not define it")
    assert not missing, "imports that would fail at run time:\n" + "\n".join(sorted(set(missing)))
