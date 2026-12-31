"""The rules page (`docs/receiver-rules.md`) names functions, constants with their values,
sections and the classes of a comparison. Each of them is held here to what it names, so
that a rename or a changed value fails a test instead of leaving the page behind. What a
sentence says of a rule is not read: that is the cases' business.
"""

import ast
import re
from pathlib import Path

import pyrx._obsquality
import pyrx._obstime
import pyrx.bitsync
import pyrx.navdecode
import pyrx.observables
import pyrx.tracking

import fpgamodel.loop
import fpgamodel.nav
import fpgamodel.obs

REPO = Path(__file__).resolve().parents[3]
WHOLE = (REPO / "docs" / "receiver-rules.md").read_text()
PAGE = re.sub(r"```.*?```", "", WHOLE, flags=re.DOTALL)  # the prose, without command lines
PYRX = REPO / "pyrx" / "src" / "pyrx"
MODEL = REPO / "fpga" / "model" / "src" / "fpgamodel"
CORE = REPO / "firmware" / "core"
# where a name of the page may be a word: the three sources, their tests and tools
TREES = [
    PYRX,
    MODEL,
    CORE,
    REPO / "pyrx" / "tests",
    REPO / "fpga" / "model" / "tests",
    REPO / "firmware" / "tests",
    REPO / "firmware" / "tools",
]
# names in backticks that are no code of this tree: the two packages, RINEX's signals and
# system letters, an argument of a command line
NO_CODE = {"pyrx", "fpgamodel", "G1C", "G5Q", "E5Q", "E1C", "E", "G", "OUT"}
CONSTANTS = [
    pyrx.bitsync,
    pyrx.navdecode,
    pyrx._obstime,
    pyrx._obsquality,
    pyrx.observables,
    pyrx.tracking,
    fpgamodel.loop,
    fpgamodel.nav,
    fpgamodel.obs,
]
UNITS = {"ms": 1e-3, "microsecond": 1e-6, "s": 1.0, "cycle": 1.0, "": 1.0}
NAME = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?"
FILE = r"\.(py|c|h|md|sha256)$"


def _text(tree: Path, patterns=("*.py", "*.c", "*.h")) -> str:
    return "\n".join(p.read_text() for pattern in patterns for p in sorted(tree.rglob(pattern)))


def _ticks(text: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", text.replace("\n", " "))


def _defined_in_python(name: str, tree: Path) -> bool:
    """`name` is a function or a class of a module in `tree`; `Class.method` a method of
    that class."""
    owner, _, member = name.rpartition(".")
    for path in sorted(tree.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ClassDef | ast.FunctionDef):
                continue
            if not owner and node.name == member:
                return True
            if (
                isinstance(node, ast.ClassDef)
                and node.name == owner
                and any(isinstance(n, ast.FunctionDef) and n.name == member for n in node.body)
            ):
                return True
    return False


def _forms() -> list[tuple[str, str]]:
    """(form, the names in parentheses after its bold lead) of every rule that has them."""
    lead = r"\*\*(From a recording|In a receiver that runs)\*\* \(([^)]*)\)"
    return re.findall(lead, PAGE.replace("\n", " "))


def test_the_functions_a_rule_names_are_defined_where_it_says():
    forms = _forms()
    assert len(forms) >= 19
    for form, names in forms:
        if form == "From a recording":
            for name in _ticks(names):
                assert _defined_in_python(name, PYRX), f"pyrx has no {name}"
            continue
        model, _, core = names.partition(";")
        for name in _ticks(model):
            if not name.startswith("fpgamodel."):
                assert _defined_in_python(name, MODEL), f"the model has no {name}"
        *functions, file = _ticks(core)
        source = (CORE / Path(file).name).read_text()
        for name in functions:
            assert re.search(rf"^[\w \*]*\b{name}\(", source, re.MULTILINE), f"{file}: no {name}"


def test_every_name_in_backticks_is_a_word_of_the_tree():
    words = set(re.findall(r"[A-Za-z_]\w*", "\n".join(_text(tree) for tree in TREES)))
    names = {t for t in _ticks(PAGE) if re.fullmatch(NAME, t) and not re.search(FILE, t)}
    names -= NO_CODE
    assert len(names) > 120
    lost = sorted(n for n in names if not set(n.split(".")) <= words)
    assert not lost, f"named on the page and nowhere in the tree: {lost}"


def test_every_file_and_module_the_page_names_is_there():
    files = {t.split()[0] for t in _ticks(PAGE) if re.search(FILE, t.split()[0])}
    assert len(files) > 20
    for name in sorted(files):
        if "/" in name:
            assert (REPO / name).is_file() or (REPO / "firmware" / name).is_file(), name
        else:
            assert any(REPO.glob(f"*/**/{name}")), name
    for module in sorted({t for t in _ticks(PAGE) if re.fullmatch(r"(pyrx|fpgamodel)\.\w+", t)}):
        package, _, name = module.partition(".")
        assert ((PYRX if package == "pyrx" else MODEL) / f"{name}.py").is_file(), module
    commands = re.findall(r"\S+\.py\b", "".join(re.findall(r"```.*?```", WHOLE, flags=re.DOTALL)))
    assert len(commands) == 6
    for name in commands:
        assert (REPO / name).is_file(), name


def _constant(name: str):
    found = [getattr(m, name) for m in CONSTANTS if hasattr(m, name)]
    assert found, f"no module has a constant {name}"
    assert all(v == found[0] for v in found), name
    return found[0]


def test_a_constant_s_value_on_the_page_is_its_value():
    # `NAME` (value unit, ...), and a sum of two names with one value
    pairs = re.findall(
        r"`([A-Z][A-Z0-9_]*(?: \+ [A-Z][A-Z0-9_]*)?)` \((\d[^)]*)\)", PAGE.replace("\n", " ")
    )
    assert len(pairs) >= 18
    for names, said in pairs:
        number, unit = re.match(r"([\d.,]+) ?([a-z]*)", said).groups()
        value = float(number.replace(",", "")) * UNITS[unit]
        have = sum(_constant(n) for n in names.split(" + "))
        assert abs(have - value) <= 1e-12 * max(1.0, abs(value)), f"{names}: {have}, not {said}"


def _titles() -> list[str]:
    return re.findall(r"^#+ (.+)$", PAGE, re.MULTILINE)


def _anchor(title: str) -> str:
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def test_the_sections_cited_by_title_or_by_link_are_sections():
    titles = {re.sub(r" \(.*\)$", "", t) for t in _titles()}  # without a title's signal
    cited = set()
    for path in sorted(MODEL.glob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
        if "receiver-rules.md" in doc:
            # the titles stand in the sentence that names the page
            sentence = next(s for s in doc.replace("\n", " ").split(". ") if "receiver-rules" in s)
            cited |= set(re.findall(r'"([^"]+)"', sentence))
    assert {"A bit", "A frame and a time tag", "Doppler and C/N0"} <= cited
    assert cited <= titles, cited - titles
    anchors = {_anchor(t) for t in _titles()}
    linked = set()
    for path in sorted(REPO.glob("**/*.md")):
        if "third_party" not in path.parts:
            linked |= set(re.findall(r"receiver-rules\.md#([\w-]+)", path.read_text()))
    assert "where-the-two-forms-differ" in linked
    assert linked <= anchors, linked - anchors


def test_the_page_s_links_lead_to_sections_that_are_there():
    links = re.findall(r"\]\(([^)#\s]+\.md)#([\w-]+)\)", PAGE)
    assert len(links) >= 10
    for target, anchor in links:
        text = (REPO / "docs" / target).resolve().read_text()
        anchors = {_anchor(t) for t in re.findall(r"^#+ (.+)$", text, re.MULTILINE)}
        assert anchor in anchors, f"{target}#{anchor}"


def test_the_classes_of_the_last_section_are_the_comparison_s():
    section = PAGE.split("## Where the two forms differ")[1].split("\n## ")[0]
    named = set()
    for classes in re.findall(r"\(class(?:es)? ([^)]*)\)", section.replace("\n", " ")):
        named |= set(_ticks(classes))
    source = (REPO / "fpga" / "model" / "tests" / "test_rules_against_pyrx.py").read_text()
    classify = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == "classify"
    )
    returned = {
        c.value
        for r in ast.walk(classify)
        if isinstance(r, ast.Return)
        for c in ast.walk(r)
        if isinstance(c, ast.Constant) and isinstance(c.value, str)
    }
    assert "`other`" in section and "other" in returned
    assert named == returned - {"other"}
