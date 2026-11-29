from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "statstudio"
STATS = SRC / "stats"

# Model kinds produced dynamically by stats/predictive.py through _run_model().
DYNAMIC_ANALYSIS_TYPES = {
    "cart",
    "random_forest",
    "neural",
    "svm",
    "naive_bayes",
    "xgboost",
}

# analysis_type values that are intentionally replayed by bespoke code in
# core/scripting.py rather than a plain ANALYSIS_SPECS entry.
SPECIAL_CASED_SPECS = {"multi_response_optimization"}


def _dict_literal_keys(path: Path, name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if not any(isinstance(target, ast.Name) and target.id == name for target in targets):
            continue
        if isinstance(node.value, ast.Dict):
            return {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    raise AssertionError(f"{name} not found in {path}")


def _dict_literal_values(path: Path, name: str) -> dict[str, tuple[str, ...]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if not any(isinstance(target, ast.Name) and target.id == name for target in targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        values: dict[str, tuple[str, ...]] = {}
        for key, value in zip(node.value.keys, node.value.values):
            if not isinstance(key, ast.Constant):
                continue
            if isinstance(value, ast.Call):
                values[str(key.value)] = tuple(
                    argument.value
                    for argument in value.args
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                )
        return values
    raise AssertionError(f"{name} not found in {path}")


def _produced_analysis_types() -> set[str]:
    produced = set(DYNAMIC_ANALYSIS_TYPES)
    for path in STATS.glob("*.py"):
        for match in re.finditer(r'analysis_type\s*=\s*["\']([^"\']+)["\']', path.read_text(encoding="utf-8")):
            produced.add(match.group(1))
    return produced


def _dialog_for_analysis_keys() -> set[str]:
    source = (SRC / "ui" / "main_window.py").read_text(encoding="utf-8")
    match = re.search(r"def _dialog_for_analysis.*?\n(.*?)\n\s*\}\.get\(kind\)", source, re.S)
    assert match, "_dialog_for_analysis mapping not found"
    return set(re.findall(r'"([a-z0-9_]+)"\s*:\s*[A-Z]', match.group(1)))


def _help_topic_ids() -> set[str]:
    payload = json.loads((SRC / "resources" / "help_topics.json").read_text(encoding="utf-8"))
    return {topic["id"] for topic in payload["topics"]}


def _emitted_plot_kinds() -> set[str]:
    kinds: set[str] = set()
    for path in STATS.glob("*.py"):
        kinds.update(re.findall(r'add_plot\("([^"]+)"', path.read_text(encoding="utf-8")))
    return kinds


def _plot_builder_keys() -> set[str]:
    source = (SRC / "plots" / "registry.py").read_text(encoding="utf-8")
    block = re.search(r"BUILDERS[^=]*=\s*\{(.*?)\n\}", source, re.S)
    assert block, "BUILDERS mapping not found"
    return set(re.findall(r'"([a-z0-9_]+)"\s*:', block.group(1)))


def _stats_registered_modules() -> set[str]:
    tree = ast.parse((SRC / "stats" / "__init__.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and node.targets:
            target = node.targets[0]
        else:
            continue
        if isinstance(target, ast.Name) and target.id == "_MODULES" and isinstance(node.value, ast.Set):
            return {element.value for element in node.value.elts if isinstance(element, ast.Constant)}
    raise AssertionError("stats._MODULES not found")


def test_every_analysis_type_has_dialog_and_help_topic():
    produced = _produced_analysis_types()
    dialog_keys = _dialog_for_analysis_keys()
    analysis_topics = _dict_literal_keys(SRC / "ui" / "dialogs" / "help_topics.py", "_ANALYSIS_TOPICS")
    assert produced - dialog_keys == set(), f"missing dialogs: {sorted(produced - dialog_keys)}"
    assert produced - analysis_topics == set(), f"missing help topics: {sorted(produced - analysis_topics)}"


def test_every_analysis_type_has_replay_spec():
    produced = _produced_analysis_types()
    specs = _dict_literal_keys(SRC / "core" / "scripting.py", "ANALYSIS_SPECS")
    missing = produced - specs - SPECIAL_CASED_SPECS
    assert missing == set(), f"missing ANALYSIS_SPECS: {sorted(missing)}"


def test_analysis_specs_resolve_to_real_functions():
    specs = _dict_literal_values(SRC / "core" / "scripting.py", "ANALYSIS_SPECS")
    problems: list[str] = []
    for key, values in specs.items():
        if len(values) < 2:
            problems.append(f"{key}: incomplete spec")
            continue
        module, function = values[0], values[1]
        path = STATS / f"{module}.py"
        if not path.exists():
            problems.append(f"{key}: missing module {module}")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if function not in functions:
            problems.append(f"{key}: missing function {module}.{function}")
    assert problems == [], "broken analysis specs:\n" + "\n".join(problems)


def test_help_context_mappings_reference_existing_topics():
    topic_ids = _help_topic_ids()
    for name in ("_DIALOG_TOPICS", "_ANALYSIS_TOPICS"):
        mapping = _dict_literal_keys(SRC / "ui" / "dialogs" / "help_topics.py", name)
        del mapping  # keys are not topic ids; values are checked below
    from statstudio.ui.dialogs import help_topics

    referenced = set(help_topics._DIALOG_TOPICS.values()) | set(help_topics._ANALYSIS_TOPICS.values())
    referenced.discard("")
    assert referenced - topic_ids == set(), f"help maps reference unknown topics: {sorted(referenced - topic_ids)}"


def test_every_emitted_plot_kind_has_a_builder():
    emitted = _emitted_plot_kinds()
    builders = _plot_builder_keys()
    assert emitted - builders == set(), f"plots without builders: {sorted(emitted - builders)}"


def test_every_plot_definition_has_a_builder():
    definitions = _dict_literal_keys(SRC / "plots" / "registry.py", "PLOT_DEFINITIONS")
    builders = _plot_builder_keys()
    assert definitions - builders == set(), f"defined plots without builders: {sorted(definitions - builders)}"


def test_analysis_spec_modules_are_registered():
    specs = _dict_literal_values(SRC / "core" / "scripting.py", "ANALYSIS_SPECS")
    modules = {values[0] for values in specs.values() if values}
    registered = _stats_registered_modules()
    assert modules - registered == set(), f"spec modules not exposed by statstudio.stats: {sorted(modules - registered)}"
