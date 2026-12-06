"""Plain-text WebSocket traffic is allowed only to addresses that never leave the device or the PC: the emulator's alias
for the PC (10.0.2.2) and the phone's own loopback, which `adb reverse` uses on a real phone. Nothing else, and never
a blanket permission."""
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "android" / "app" / "src" / "main"
CONFIG = ROOT / "res" / "xml" / "network_security_config.xml"
ALLOWED = {"10.0.2.2", "127.0.0.1", "localhost"}


def _cleartext_domains() -> set[str]:
    root = ET.parse(CONFIG).getroot()
    domains = set()
    for block in root.findall("domain-config"):
        if block.get("cleartextTrafficPermitted") == "true":
            domains.update((d.text or "").strip() for d in block.findall("domain"))
    return domains


def test_a_real_phone_can_reach_the_server_over_adb_reverse():
    assert {"127.0.0.1", "localhost"} <= _cleartext_domains()


def test_the_emulator_alias_for_the_pc_still_works():
    assert "10.0.2.2" in _cleartext_domains()


def test_no_other_address_gets_plain_text_and_there_is_no_blanket_permission():
    assert _cleartext_domains() <= ALLOWED
    root = ET.parse(CONFIG).getroot()
    assert root.find("base-config") is None or root.find("base-config").get("cleartextTrafficPermitted") != "true"
