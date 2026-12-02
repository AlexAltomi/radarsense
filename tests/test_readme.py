"""Checks that the README keeps what the lab hand-in needs: setup, how to run, the architecture picture and the
dataset credit that the CC BY 4.0 licence requires. Plain text checks, no network and no dataset."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def section(title: str) -> str:
    """The text of the '## title' section, up to the next '## ' heading."""
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", README, re.DOTALL | re.MULTILINE)
    assert match, f"README has no '## {title}' section"
    return match.group(1)


def test_every_relative_link_and_image_points_at_a_file_that_exists():
    targets = re.findall(r"!?\[[^\]]*\]\(([^)\s]+)\)", README)
    local = [t.split("#")[0] for t in targets if not re.match(r"(https?:|mailto:|#)", t)]
    missing = [t for t in local if t and not (ROOT / t).exists()]
    assert not missing, f"README links to files that do not exist: {missing}"


def test_the_architecture_picture_is_in_the_readme_and_names_every_part():
    assert "![" in section("Architecture") and "docs/architecture.svg" in section("Architecture")
    svg = ROOT / "docs" / "architecture.svg"
    assert svg.is_file(), "docs/architecture.svg is missing"
    root = ET.parse(svg).getroot()  # also proves that it is well-formed XML
    assert root.tag.endswith("svg")
    text = " ".join("".join(el.itertext()) for el in root.iter())
    for part in ("Caddy", "Replay server", "API", "Dashboard", "LiteRT classifier", "Gesture detector", "FrameBuffer",
                 "Room", "Zenodo"):
        assert part in text, f"architecture.svg does not mention {part!r}"


def test_the_picture_has_a_text_alternative_for_screen_readers():
    root = ET.parse(ROOT / "docs" / "architecture.svg").getroot()
    names = {el.tag.rsplit("}", 1)[-1] for el in root.iter()}
    assert {"title", "desc"} <= names


def test_the_dataset_credit_has_what_cc_by_4_requires():
    credit = section("Dataset credit and licence")
    for needed in ("Seifi", "Sukianto", "Carbonelli", "Frame-Labeled 60 GHz FMCW Radar Gesture Dataset", "2025",
                   "10.5281/zenodo.15178095", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"):
        assert needed in credit, f"dataset credit does not contain {needed!r}"
    assert re.search(r"\bchanges?\b", credit, re.IGNORECASE), "CC BY 4.0 asks to say whether changes were made"
    assert "not included" in credit, "say that the dataset is not redistributed"


def test_a_quick_start_leads_a_new_reader_through_setup_run_and_the_app():
    quick = section("Quick start")
    for step in ("py -3.12 -m venv .venv", "docker compose up", "ws://10.0.2.2:8080/ws/stream"):
        assert step in quick, f"Quick start does not contain {step!r}"


def test_the_readme_says_how_to_run_every_kind_of_test():
    android = section("Android tests")
    for needed in ("testDebugUnitTest", "installDebugAndroidTest", "am instrument", "make_parity_subset.py --all",
                   "LiveScreenTest", "ClassifierParityTest"):
        assert needed in android, f"'Android tests' does not contain {needed!r}"
    assert "CI" in android, "say that the instrumented tests do not run in CI"
