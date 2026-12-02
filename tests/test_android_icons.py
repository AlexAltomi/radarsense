"""The icons of the Android app: one stroke weight everywhere, an outline and a selected form per tab, and an
adaptive launcher icon with a monochrome layer. Checks the vector files; nothing here needs Android."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "android" / "app" / "src" / "main" / "res"
ANDROID = "{http://schemas.android.com/apk/res/android}"
TABS = ["connect", "live", "actions", "history", "settings"]
STROKE = "1.75"


def _vector(name: str) -> ET.Element:
    path = RES / "drawable" / f"{name}.xml"
    assert path.exists(), f"missing {path}"
    return ET.parse(path).getroot()


def _paths(root: ET.Element):
    return [p for p in root.iter("path")]


def _attr(el: ET.Element, name: str):
    return el.get(ANDROID + name)


def test_every_tab_has_an_outline_and_a_selected_icon():
    for tab in TABS:
        _vector(f"ic_nav_{tab}")
        _vector(f"ic_nav_{tab}_selected")


def test_all_tab_icons_are_24dp_and_share_one_stroke_weight_and_style():
    for tab in TABS:
        for suffix in ("", "_selected"):
            root = _vector(f"ic_nav_{tab}{suffix}")
            assert _attr(root, "viewportWidth") == "24" and _attr(root, "viewportHeight") == "24"
            stroked = [p for p in _paths(root) if _attr(p, "strokeColor")]
            assert stroked, f"{tab}{suffix} has no stroke"
            for p in stroked:
                assert _attr(p, "strokeWidth") == STROKE, f"{tab}{suffix}: stroke weight differs"
                assert _attr(p, "strokeLineCap") == "round"
                assert _attr(p, "strokeLineJoin") == "round"


def test_the_outline_has_no_fill_and_the_selected_form_adds_one():
    for tab in TABS:
        outline = _paths(_vector(f"ic_nav_{tab}"))
        selected = _paths(_vector(f"ic_nav_{tab}_selected"))
        assert not any(_attr(p, "fillColor") for p in outline), f"{tab}: the outline must not be filled"
        assert any(_attr(p, "fillColor") for p in selected), f"{tab}: the selected form needs a fill"


def test_the_selected_form_keeps_the_same_strokes_as_the_outline():
    for tab in TABS:
        def strokes(name):
            return [_attr(p, "pathData") for p in _paths(_vector(name)) if _attr(p, "strokeColor")]
        assert strokes(f"ic_nav_{tab}") == strokes(f"ic_nav_{tab}_selected"), f"{tab}: shapes jump on selection"


def test_the_launcher_icon_is_adaptive_with_its_own_monochrome_layer():
    root = ET.parse(RES / "mipmap-anydpi" / "ic_launcher.xml").getroot()
    layers = {el.tag: _attr(el, "drawable") for el in root}
    assert layers["background"] == "@drawable/ic_launcher_background"
    assert layers["foreground"] == "@drawable/ic_launcher_foreground"
    assert layers["monochrome"] == "@drawable/ic_launcher_monochrome", "monochrome must not reuse the colour layer"
    assert (RES / "drawable" / "ic_launcher_monochrome.xml").exists()


def test_the_launcher_foreground_stays_inside_the_safe_zone():
    # Adaptive icons are masked; only the central 66 x 66 of the 108 x 108 canvas is always visible.
    text = (RES / "drawable" / "ic_launcher_foreground.xml").read_text(encoding="utf-8")
    for match in re.finditer(r'android:strokeWidth="([\d.]+)"\s+android:pathData="M([\d.]+),([\d.]+)a([\d.]+),', text):
        stroke, _x, _y, r = (float(g) for g in match.groups())
        assert r + stroke / 2 <= 33.0 + 1e-6, f"ring of radius {r} leaves the safe zone"
