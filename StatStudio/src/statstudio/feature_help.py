from __future__ import annotations

import html
import importlib.resources
import importlib.util
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


class HelpCatalogError(ValueError):
    """Raised when the bundled help catalog is malformed."""


@dataclass(frozen=True)
class HelpCategory:
    title: str
    description: str = ""


@dataclass(frozen=True)
class HelpTopic:
    id: str
    title: str
    category: str
    summary: str
    menu_path: str = ""
    aliases: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    field_notes: tuple[tuple[str, str], ...] = ()
    expected: tuple[str, ...] = ()
    troubleshooting: tuple[tuple[str, str], ...] = ()
    next_steps: tuple[str, ...] = ()
    example: str = ""
    libraries: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    scripting: str = ""
    see_also: tuple[str, ...] = ()

    @property
    def search_fields(self) -> tuple[tuple[str, int], ...]:
        return (
            (self.title, 40),
            (" ".join(self.keywords + self.aliases), 30),
            (self.menu_path, 12),
            (self.summary, 9),
            (" ".join(self.libraries), 10),
            (" ".join(self.steps), 5),
            (" ".join(self.prerequisites + self.expected + self.next_steps), 4),
            (" ".join(self.capabilities), 4),
            (" ".join(f"{field} {guidance}" for field, guidance in self.field_notes), 4),
            (" ".join(f"{problem} {fix}" for problem, fix in self.troubleshooting), 3),
            (" ".join(self.limitations), 3),
            (self.example, 3),
            (self.scripting, 2),
        )


@dataclass
class HelpCatalog:
    version: int
    categories: tuple[HelpCategory, ...]
    topics: tuple[HelpTopic, ...]
    by_id: dict[str, HelpTopic] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.by_id = {topic.id: topic for topic in self.topics}

    def topic(self, topic_id: str) -> HelpTopic | None:
        return self.by_id.get(topic_id)

    @property
    def category_titles(self) -> tuple[str, ...]:
        return tuple(category.title for category in self.categories)


@dataclass(frozen=True)
class DependencyInfo:
    label: str
    module: str
    extra: str = ""
    description: str = ""

    @property
    def install_command(self) -> str:
        if self.extra:
            return f'python -m pip install "statstudio[{self.extra}]"'
        return f"python -m pip install {self.module}"


@dataclass(frozen=True)
class DependencyStatus:
    info: DependencyInfo
    installed: bool


DEPENDENCIES: dict[str, DependencyInfo] = {
    "arviz": DependencyInfo("ArviZ", "arviz", "bayesian", "Bayesian diagnostics and plotting"),
    "keyring": DependencyInfo("keyring", "keyring", "", "Operating-system credential storage"),
    "pymc": DependencyInfo("PyMC", "pymc", "bayesian", "Bayesian model sampling"),
    "pyodbc": DependencyInfo("pyodbc", "pyodbc", "", "ODBC database connections"),
    "pyreadstat": DependencyInfo("pyreadstat", "pyreadstat", "spss", "SPSS .sav import"),
    "ydf": DependencyInfo("YDF", "ydf", "", "Decision-tree, forest, and gradient-boosted predictive models"),
    "shap": DependencyInfo("SHAP", "shap", "", "SHAP model-explainability plots"),
    "xlrd": DependencyInfo("xlrd", "xlrd", "excel", "Legacy .xls import"),
}

_DEPENDENCY_ALIASES = {
    "arviz": "arviz",
    "keyring": "keyring",
    "pymc": "pymc",
    "pyodbc": "pyodbc",
    "pyreadstat": "pyreadstat",
    "xgboost": "ydf",
    "ydf": "ydf",
    "shap": "shap",
    "xlrd": "xlrd",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "find",
    "for",
    "from",
    "get",
    "how",
    "i",
    "in",
    "is",
    "it",
    "make",
    "me",
    "my",
    "need",
    "of",
    "on",
    "open",
    "or",
    "perform",
    "run",
    "see",
    "show",
    "the",
    "to",
    "use",
    "want",
    "what",
    "with",
}

_CSS = """
body { color: #263241; font-family: sans-serif; font-size: 10.5pt; line-height: 1.45; }
h1 { color: #172231; font-size: 20pt; margin: 0 0 4px 0; }
h2 { color: #24364b; font-size: 13pt; margin: 18px 0 6px 0; }
p { margin: 6px 0; }
.category { color: #4a6fa5; font-size: 9pt; font-weight: 600; letter-spacing: 0.4px; }
.crumbs { color: #647184; font-size: 9.5pt; }
.summary { color: #35475c; font-size: 11pt; }
ul, ol { margin: 4px 0 8px 20px; padding: 0; }
li { margin: 3px 0; }
.libs li { color: #314257; }
.badge { border-radius: 7px; color: #ffffff; font-size: 8pt; font-weight: 600; padding: 1px 6px; }
.ok { background: #3f7f58; }
.missing { background: #a45132; }
.callout { background: #f4eee5; border: 1px solid #d8c7ae; border-radius: 6px; margin: 10px 0; padding: 9px 11px; }
.callout .hint { color: #5d5141; font-size: 9pt; }
.checklist li { list-style: none; margin-left: -16px; }
.checklist li:before { content: "\2713  "; color: #3f7f58; font-weight: 700; }
ol.steps li { margin: 7px 0; }
ul.expected li { color: #29455f; }
table.notes { border-collapse: collapse; margin: 6px 0 12px 0; width: 100%; }
table.notes th, table.notes td { border: 1px solid #d8dee6; padding: 5px 7px; text-align: left; vertical-align: top; }
table.notes th { background: #f1f4f8; color: #2b3a4b; white-space: nowrap; }
.problem { background: #fbf5f2; border-left: 3px solid #a45132; margin: 7px 0; padding: 7px 9px; }
.problem .fix { color: #38523f; }
ul.next li { color: #2f553b; }
.limits { color: #5b3c34; }
code { background: #eef1f4; color: #25313e; font-family: monospace; font-size: 9.5pt; }
pre { background: #f2f4f6; border: 1px solid #dce1e6; color: #25313e; font-family: monospace; font-size: 9.5pt; margin: 6px 0 12px 0; padding: 9px 10px; white-space: pre-wrap; }
a { color: #2f64a3; text-decoration: none; }
.related li { margin: 5px 0; }
.meta { color: #6b7787; font-size: 9pt; margin-top: 18px; }
"""


def _as_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values: Iterable[Any] = (value,)
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        values = (value,)
    return tuple(text for item in values if (text := _as_text(item)))


def _as_pairs(value: Any, first_key: str, second_key: str, label: str) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise HelpCatalogError(f"Help topic {label} must be a list.")
    pairs: list[tuple[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            first = _as_text(item.get(first_key))
            second = _as_text(item.get(second_key))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            first = _as_text(item[0])
            second = _as_text(item[1])
        else:
            raise HelpCatalogError(f"Help topic {label} entries must be two-item objects or lists.")
        if first and second:
            pairs.append((first, second))
    return tuple(pairs)


def _parse_topic(raw: Any, index: int) -> HelpTopic:
    if not isinstance(raw, dict):
        raise HelpCatalogError(f"Help topic #{index + 1} must be an object.")
    topic_id = _as_text(raw.get("id"))
    title = _as_text(raw.get("title"))
    category = _as_text(raw.get("category"))
    summary = _as_text(raw.get("summary"))
    if not topic_id or not title or not category or not summary:
        raise HelpCatalogError(f"Help topic #{index + 1} is missing id, title, category, or summary.")
    return HelpTopic(
        id=topic_id,
        title=title,
        category=category,
        summary=summary,
        menu_path=_as_text(raw.get("menu_path")),
        aliases=_as_tuple(raw.get("aliases")),
        prerequisites=_as_tuple(raw.get("prerequisites")),
        steps=_as_tuple(raw.get("steps")),
        field_notes=_as_pairs(raw.get("field_notes"), "field", "guidance", f"{topic_id!r} field_notes"),
        expected=_as_tuple(raw.get("expected")),
        troubleshooting=_as_pairs(raw.get("troubleshooting"), "problem", "fix", f"{topic_id!r} troubleshooting"),
        next_steps=_as_tuple(raw.get("next_steps")),
        example=_as_text(raw.get("example")),
        libraries=_as_tuple(raw.get("libraries")),
        capabilities=_as_tuple(raw.get("capabilities")),
        limitations=_as_tuple(raw.get("limitations")),
        keywords=_as_tuple(raw.get("keywords")),
        scripting=_as_text(raw.get("scripting")),
        see_also=_as_tuple(raw.get("see_also")),
    )


def parse_catalog(payload: Any) -> HelpCatalog:
    if not isinstance(payload, dict):
        raise HelpCatalogError("Help catalog must be a JSON object.")
    try:
        version = int(payload.get("version", 1))
    except (TypeError, ValueError) as exc:
        raise HelpCatalogError("Help catalog version must be an integer.") from exc
    raw_categories = payload.get("categories")
    if not isinstance(raw_categories, list) or not raw_categories:
        raise HelpCatalogError("Help catalog must define at least one category.")
    categories: list[HelpCategory] = []
    for index, raw in enumerate(raw_categories):
        if isinstance(raw, str):
            title = raw.strip()
            description = ""
        elif isinstance(raw, dict):
            title = _as_text(raw.get("title"))
            description = _as_text(raw.get("description"))
        else:
            raise HelpCatalogError(f"Help category #{index + 1} must be a string or object.")
        if not title:
            raise HelpCatalogError(f"Help category #{index + 1} has no title.")
        categories.append(HelpCategory(title, description))
    category_titles = {category.title for category in categories}
    raw_topics = payload.get("topics")
    if not isinstance(raw_topics, list) or not raw_topics:
        raise HelpCatalogError("Help catalog must define at least one topic.")
    topics = tuple(_parse_topic(raw, index) for index, raw in enumerate(raw_topics))
    seen: set[str] = set()
    for topic in topics:
        if topic.id in seen:
            raise HelpCatalogError(f"Duplicate help topic id: {topic.id}")
        seen.add(topic.id)
        if topic.category not in category_titles:
            raise HelpCatalogError(f"Help topic {topic.id!r} uses unknown category {topic.category!r}.")
    for topic in topics:
        missing = [related for related in topic.see_also if related not in seen]
        if missing:
            raise HelpCatalogError(f"Help topic {topic.id!r} references unknown topics: {', '.join(missing)}")
    return HelpCatalog(version=version, categories=tuple(categories), topics=topics)


def _catalog_path() -> Any:
    try:
        return importlib.resources.files("statstudio").joinpath("resources").joinpath("help_topics.json")
    except (AttributeError, ImportError, ModuleNotFoundError):  # pragma: no cover - old Python fallback
        return Path(__file__).with_name("resources") / "help_topics.json"


@lru_cache(maxsize=1)
def _builtin_catalog() -> HelpCatalog:
    resource = _catalog_path()
    text = resource.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HelpCatalogError(f"Could not parse help catalog: {exc}") from exc
    return parse_catalog(payload)


def load_help_catalog(path: str | Path | None = None) -> HelpCatalog:
    if path is None:
        return _builtin_catalog()
    text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HelpCatalogError(f"Could not parse help catalog: {exc}") from exc
    return parse_catalog(payload)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def _query_tokens(query: str) -> list[str]:
    tokens = _tokens(query)
    useful = [token for token in tokens if token not in _STOP_WORDS]
    return useful or tokens


def _token_forms(token: str) -> set[str]:
    forms = {token}
    if len(token) > 3 and token.endswith("s"):
        forms.add(token[:-1])
    if len(token) > 5 and token.endswith("ing"):
        forms.add(token[:-3])
        forms.add(token[:-3] + "e")
    if len(token) > 4 and token.endswith("ed"):
        forms.add(token[:-2])
        forms.add(token[:-1])
    return forms


def _score(topic: HelpTopic, query_tokens: list[str], query_phrase: str) -> int:
    score = 0
    for token in query_tokens:
        best = 0
        forms = _token_forms(token)
        for text, weight in topic.search_fields:
            if forms & set(_tokens(text)):
                best = max(best, weight)
        if not best:
            return 0
        score += best
    title = " ".join(_tokens(topic.title))
    keywords = " ".join(_tokens(" ".join(topic.keywords + topic.aliases)))
    menu_path = " ".join(_tokens(topic.menu_path))
    if title == query_phrase:
        score += 300
    elif query_phrase and query_phrase in title:
        score += 120
    if query_phrase and query_phrase in keywords:
        score += 70
    if query_phrase and query_phrase in menu_path:
        score += 25
    if topic.category == "Quick Start":
        score -= 20
    return score


def search_topics(catalog: HelpCatalog, query: str, category: str = "") -> list[HelpTopic]:
    topics = list(catalog.topics)
    if category:
        topics = [topic for topic in topics if topic.category == category]
    needle = query.strip()
    if not needle:
        return topics
    query_tokens = _query_tokens(needle)
    if not query_tokens:
        return []
    query_phrase = " ".join(query_tokens)
    ranked = [
        (score, topic)
        for topic in topics
        if (score := _score(topic, query_tokens, query_phrase)) > 0
    ]
    ranked.sort(key=lambda item: (-item[0], item[1].title.casefold()))
    return [topic for _, topic in ranked]


def _dependency_key(name: str) -> str | None:
    candidate = name.strip().casefold()
    if not candidate:
        return None
    first = re.split(r"\s+[—–-]\s+|\s*:\s*|\s+", candidate, maxsplit=1)[0]
    first = first.strip("(),[]")
    return _DEPENDENCY_ALIASES.get(first)


@lru_cache(maxsize=1)
def dependency_status() -> dict[str, DependencyStatus]:
    statuses: dict[str, DependencyStatus] = {}
    for key, info in DEPENDENCIES.items():
        try:
            installed = importlib.util.find_spec(info.module) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            installed = False
        statuses[key] = DependencyStatus(info, installed)
    return statuses


def _library_parts(value: str) -> tuple[str, str]:
    for separator in (" — ", " – ", " - ", ": "):
        if separator in value:
            name, role = value.split(separator, 1)
            return name.strip(), role.strip()
    return value.strip(), ""


def _escape(text: str) -> str:
    return html.escape(str(text), quote=True)


def _list_html(items: Iterable[str], class_name: str = "") -> str:
    values = [f"<li>{_escape(item)}</li>" for item in items]
    if not values:
        return ""
    attribute = f' class="{class_name}"' if class_name else ""
    return f"<ul{attribute}>{''.join(values)}</ul>"


def _library_html(topic: HelpTopic, statuses: dict[str, DependencyStatus]) -> tuple[str, list[DependencyStatus]]:
    items: list[str] = []
    missing: list[DependencyStatus] = []
    seen_missing: set[str] = set()
    for library in topic.libraries:
        name, role = _library_parts(library)
        detail = f" <span style=\"color:#657386;\">— {_escape(role)}</span>" if role else ""
        key = _dependency_key(name)
        status = statuses.get(key) if key else None
        badge = ""
        if status is not None:
            if status.installed:
                badge = ' <span class="badge ok">installed</span>'
            else:
                badge = ' <span class="badge missing">not installed</span>'
                if status.info.module not in seen_missing:
                    missing.append(status)
                    seen_missing.add(status.info.module)
        items.append(f"<li><b>{_escape(name)}</b>{detail}{badge}</li>")
    return f'<ul class="libs">{"".join(items)}</ul>', missing


def _missing_html(missing: list[DependencyStatus]) -> str:
    if not missing:
        return ""
    commands: list[str] = []
    seen: set[str] = set()
    for status in missing:
        info = status.info
        if info.install_command in seen:
            continue
        seen.add(info.install_command)
        commands.append(
            f"<li><b>{_escape(info.label)}</b>: <code>{_escape(info.install_command)}</code></li>"
        )
    return (
        '<div class="callout"><b>Optional Python packages are missing.</b>'
        f"<ul>{''.join(commands)}</ul>"
        '<p class="hint">Install these into the same Python environment that runs StatStudio. '
        "The packaged desktop app uses its bundled Python interpreter; installing packages into a "
        "system Python does not change the app. Rebuild the bundle to include extra packages.</p></div>"
    )


def render_topic(
    topic: HelpTopic,
    catalog: HelpCatalog,
    *,
    statuses: dict[str, DependencyStatus] | None = None,
    include_related: bool = True,
) -> str:
    statuses = statuses if statuses is not None else dependency_status()
    parts = [
        "<html><head><style>",
        _CSS,
        "</style></head><body>",
        f'<div class="category">{_escape(topic.category)}</div>',
        f"<h1>{_escape(topic.title)}</h1>",
    ]
    if topic.menu_path:
        parts.append(f'<div class="crumbs">Menu: {_escape(topic.menu_path)}</div>')
    parts.append(f'<p class="summary">{_escape(topic.summary)}</p>')

    if topic.prerequisites:
        parts.append(
            '<h2>Before you begin</h2><div class="callout"><ul class="checklist">'
            + "".join(f"<li>{_escape(item)}</li>" for item in topic.prerequisites)
            + "</ul></div>"
        )

    if topic.steps:
        steps = "".join(f"<li>{_escape(step)}</li>" for step in topic.steps)
        parts.append(f"<h2>Step-by-step instructions</h2><ol class=\"steps\">{steps}</ol>")

    if topic.field_notes:
        rows = "".join(
            f"<tr><th>{_escape(field)}</th><td>{_escape(guidance)}</td></tr>"
            for field, guidance in topic.field_notes
        )
        parts.append(
            '<h2>Settings guide</h2><table class="notes"><thead><tr>'
            "<th>Control</th><th>What to choose</th></tr></thead><tbody>"
            + rows
            + "</tbody></table>"
        )

    if topic.example:
        parts.append(f'<h2>Example</h2><div class="callout">{_escape(topic.example)}</div>')

    if topic.expected:
        parts.append(
            '<h2>What you should see</h2><ul class="expected">'
            + "".join(f"<li>{_escape(item)}</li>" for item in topic.expected)
            + "</ul>"
        )

    if topic.troubleshooting:
        problems = "".join(
            '<div class="problem"><b>Problem:</b> '
            f"{_escape(problem)}<br><span class=\"fix\"><b>Fix:</b> {_escape(fix)}</span></div>"
            for problem, fix in topic.troubleshooting
        )
        parts.append(f'<h2>If something goes wrong</h2><div class="problems">{problems}</div>')

    if topic.next_steps:
        parts.append(
            '<h2>Next steps</h2><ul class="next">'
            + "".join(f"<li>{_escape(item)}</li>" for item in topic.next_steps)
            + "</ul>"
        )

    if topic.capabilities:
        parts.append("<h2>Capabilities</h2>" + _list_html(topic.capabilities))

    if topic.libraries:
        library_list, missing = _library_html(topic, statuses)
        parts.append("<h2>Python libraries</h2>" + library_list)
        parts.append(_missing_html(missing))

    if topic.limitations:
        parts.append("<h2>Limitations and notes</h2>" + _list_html(topic.limitations, "limits"))

    if topic.scripting:
        parts.append(
            "<h2>Automation example</h2>"
            f"<pre>{_escape(topic.scripting)}</pre>"
        )

    if include_related and topic.see_also:
        links = []
        for related_id in topic.see_also:
            related = catalog.topic(related_id)
            if related is not None:
                links.append(
                    f'<li><a href="topic:{_escape(related.id)}">{_escape(related.title)}</a></li>'
                )
        if links:
            parts.append('<h2>Related help</h2><ul class="related">' + "".join(links) + "</ul>")

    parts.append('<p class="meta">StatStudio built-in help · searchable and available offline</p>')
    parts.append("</body></html>")
    return "".join(parts)


def library_install_command(name: str) -> str | None:
    key = _dependency_key(name)
    if not key:
        return None
    info = DEPENDENCIES.get(key)
    return info.install_command if info else None
