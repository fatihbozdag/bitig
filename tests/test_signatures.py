"""Tests for the Case signature plugin point (spec §7 step 7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bitig.cases import Case, hash_file
from bitig.signatures import (
    DEFAULT_SIGNATURE_PLUGIN,
    SIGNATURE_PLUGINS,
    HmacSignaturePlugin,
    NullSignaturePlugin,
    SignaturePlugin,
    get_signature_plugin,
    verify_hmac_signature,
)
from tests._signable import make_signable


def _signable_case(
    tmp_path: Path, *, id: str, title: str = "t", examiner: str = "x", recipe: str = "exploration"
) -> Case:
    """Create a case in a signable state (registered evidence and a recorded run)."""
    case = Case.create(tmp_path / "cases", id=id, title=title, examiner=examiner, recipe=recipe)
    return make_signable(case)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_contains_null_and_hmac():
    assert set(SIGNATURE_PLUGINS) == {"null", "hmac"}


def test_default_plugin_is_null_instance():
    assert isinstance(DEFAULT_SIGNATURE_PLUGIN, NullSignaturePlugin)
    assert DEFAULT_SIGNATURE_PLUGIN.id == "null"


def test_get_signature_plugin_none_returns_default():
    assert get_signature_plugin(None) is DEFAULT_SIGNATURE_PLUGIN
    assert get_signature_plugin("") is DEFAULT_SIGNATURE_PLUGIN


def test_get_signature_plugin_unknown_raises():
    with pytest.raises(KeyError, match="Unknown signature plugin"):
        get_signature_plugin("not_a_plugin")


def test_get_signature_plugin_resolves_null():
    plugin = get_signature_plugin("null")
    assert plugin.id == "null"
    assert isinstance(plugin, NullSignaturePlugin)


def test_get_signature_plugin_resolves_hmac(monkeypatch):
    monkeypatch.setenv("BITIG_SIGNATURE_KEY", "test-key-1234")
    plugin = get_signature_plugin("hmac")
    assert plugin.id == "hmac"
    assert isinstance(plugin, HmacSignaturePlugin)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_null_plugin_satisfies_protocol():
    assert isinstance(NullSignaturePlugin(), SignaturePlugin)


def test_hmac_plugin_satisfies_protocol():
    assert isinstance(HmacSignaturePlugin(key="x"), SignaturePlugin)


# ---------------------------------------------------------------------------
# NullSignaturePlugin behaviour
# ---------------------------------------------------------------------------


def test_null_plugin_passes_payload_through(tmp_path: Path):
    case = _signable_case(tmp_path, id="n")
    payload = case.mark_signed(signature_plugin=NullSignaturePlugin())
    assert payload["signature_plugin_id"] == "null"
    assert "signature" not in payload


def test_mark_signed_without_plugin_writes_null_id(tmp_path: Path):
    case = _signable_case(tmp_path, id="d")
    payload = case.mark_signed()
    assert payload["signature_plugin_id"] == "null"


# ---------------------------------------------------------------------------
# HmacSignaturePlugin behaviour
# ---------------------------------------------------------------------------


def test_hmac_plugin_requires_key():
    with pytest.raises(ValueError, match="requires a key"):
        HmacSignaturePlugin()


def test_hmac_plugin_reads_env_key(monkeypatch):
    monkeypatch.setenv("BITIG_SIGNATURE_KEY", "abc123")
    plugin = HmacSignaturePlugin()
    assert plugin._key == b"abc123"


def test_hmac_plugin_signs_payload(tmp_path: Path):
    case = _signable_case(tmp_path, id="h")
    plugin = HmacSignaturePlugin(key="secret-key")

    payload = case.mark_signed(signature_plugin=plugin)

    assert payload["signature_plugin_id"] == "hmac"
    assert "signature" in payload
    sig = payload["signature"]
    assert sig["algorithm"] == "HMAC-SHA256"
    assert len(sig["value"]) == 64  # SHA-256 hex digest length
    assert len(sig["key_fingerprint"]) == 16

    # The on-disk signed.json matches the returned payload exactly.
    on_disk = json.loads((case.report_dir / "signed.json").read_text(encoding="utf-8"))
    assert on_disk == payload


def test_hmac_signature_verifies_with_same_key(tmp_path: Path):
    case = _signable_case(tmp_path, id="v")
    payload = case.mark_signed(signature_plugin=HmacSignaturePlugin(key="my-key"))
    assert verify_hmac_signature(payload, key="my-key") is True


def test_hmac_signature_fails_with_different_key(tmp_path: Path):
    case = _signable_case(tmp_path, id="vd")
    payload = case.mark_signed(signature_plugin=HmacSignaturePlugin(key="real-key"))
    assert verify_hmac_signature(payload, key="wrong-key") is False


def test_hmac_signature_fails_when_case_state_tampered(tmp_path: Path):
    case = _signable_case(tmp_path, id="vt")
    payload = case.mark_signed(signature_plugin=HmacSignaturePlugin(key="k"))

    tampered = dict(payload)
    tampered["case_state_hash"] = "deadbeef" * 8
    assert verify_hmac_signature(tampered, key="k") is False


def test_verify_returns_false_on_missing_signature():
    assert verify_hmac_signature({"case_state_hash": "x"}, key="any") is False


# ---------------------------------------------------------------------------
# Case.record persists the plugin id across reload
# ---------------------------------------------------------------------------


def test_signature_plugin_id_round_trips(tmp_path: Path):
    case = _signable_case(tmp_path, id="rt")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="k"))

    reloaded = Case.load(case.root)
    assert reloaded.record.signature_plugin_id == "hmac"
    assert reloaded.record.signed is True


# ---------------------------------------------------------------------------
# verify_seal integration with the HMAC plugin (audit P1.1)
# ---------------------------------------------------------------------------


def test_verify_seal_hmac_valid_with_correct_key(tmp_path: Path):
    case = _signable_case(tmp_path, id="hv")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="court-key"))

    result = Case.load(case.root).verify_seal(signature_key="court-key")
    assert result.ok
    assert any(c.name == "signature" and c.ok for c in result.checks)


def test_verify_seal_hmac_fails_with_wrong_key(tmp_path: Path):
    case = _signable_case(tmp_path, id="hw")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="real-key"))

    result = Case.load(case.root).verify_seal(signature_key="wrong-key")
    assert not result.ok
    sig = next(c for c in result.checks if c.name == "signature")
    assert not sig.ok and "INVALID" in sig.detail


def test_verify_seal_hmac_unverified_without_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="hn")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="k"))

    result = Case.load(case.root).verify_seal()  # no key supplied
    assert not result.ok  # cannot claim verified without checking the signature
    sig = next(c for c in result.checks if c.name == "signature")
    assert not sig.ok and "no key" in sig.detail.lower()


def _forge_signed_report(case: Case, *, payload_edits: dict, drop_signature: bool = True) -> None:
    """Swap the sealed report, re-hash it and optionally strip the signature."""
    signed_html = case.report_dir / "signed.html"
    signed_html.write_text("<html>FORGED</html>", encoding="utf-8")
    signed_json = case.report_dir / "signed.json"
    payload = json.loads(signed_json.read_text(encoding="utf-8"))
    payload["report_html_hash"] = hash_file(signed_html)
    if drop_signature:
        payload.pop("signature", None)
    payload.update(payload_edits)
    signed_json.write_text(json.dumps(payload), encoding="utf-8")


def test_verify_seal_fails_when_hmac_signature_stripped(tmp_path: Path, monkeypatch):
    """Deleting the signature block must not downgrade an HMAC seal to 'hashes only'."""
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="strip")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="k"))
    _forge_signed_report(case, payload_edits={})

    result = Case.load(case.root).verify_seal(signature_key="k")
    assert not result.ok
    assert not next(c for c in result.checks if c.name == "signature").ok
    # Without the key it must not pass either.
    assert not Case.load(case.root).verify_seal().ok


def test_verify_seal_fails_when_signed_json_downgraded_to_null(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="down")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="k"))
    _forge_signed_report(case, payload_edits={"signature_plugin_id": "null"})

    for key in ("k", None):
        result = Case.load(case.root).verify_seal(signature_key=key)
        assert not result.ok
        assert not next(c for c in result.checks if c.name == "signature").ok


def test_verify_seal_with_key_requires_signature_even_if_record_says_null(
    tmp_path: Path, monkeypatch
):
    """case.json is as editable as signed.json: a verifier holding the key demands HMAC."""
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="both")
    case.mark_signed(signature_plugin=HmacSignaturePlugin(key="k"))
    _forge_signed_report(case, payload_edits={"signature_plugin_id": "null"})
    case_json = case.root / "case.json"
    record = json.loads(case_json.read_text(encoding="utf-8"))
    record["signature_plugin_id"] = "null"
    case_json.write_text(json.dumps(record), encoding="utf-8")

    result = Case.load(case.root).verify_seal(signature_key="k")
    assert not result.ok
    sig = next(c for c in result.checks if c.name == "signature")
    assert not sig.ok and "key" in sig.detail.lower()


def test_verify_seal_null_case_still_passes_without_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="nul")
    case.mark_signed()
    assert Case.load(case.root).verify_seal().ok


# ---------------------------------------------------------------------------
# Custom plugin — verify the extension surface
# ---------------------------------------------------------------------------


class _AuditTrailPlugin:
    """Demonstrates the extension surface: stamps a custom audit field."""

    id: str = "audit-trail-test"

    def sign(self, payload, *, case):
        out = dict(payload)
        out["audit_trail"] = {"case_id": case.record.id, "examiner": case.record.examiner}
        return out


def test_custom_plugin_can_augment_payload(tmp_path: Path):
    case = _signable_case(tmp_path, id="aud", examiner="Inspector Lestrade")
    payload = case.mark_signed(signature_plugin=_AuditTrailPlugin())

    assert payload["signature_plugin_id"] == "audit-trail-test"
    assert payload["audit_trail"]["case_id"] == "aud"
    assert payload["audit_trail"]["examiner"] == "Inspector Lestrade"


def test_hmac_covers_the_signer_and_case_json_must_match(tmp_path: Path, monkeypatch):
    """signed_by was outside the HMAC and never cross-checked (audit 2026-09-26 P2)."""
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="who")
    case.mark_signed(signed_by="Alice", signature_plugin=HmacSignaturePlugin(key="k"))
    assert Case.load(case.root).verify_seal(signature_key="k").tamper_evident

    signed_json = case.report_dir / "signed.json"
    payload = json.loads(signed_json.read_text(encoding="utf-8"))
    assert payload["signature"]["scheme"] == 2
    payload["signed_by"] = "Mallory"
    signed_json.write_text(json.dumps(payload), encoding="utf-8")
    result = Case.load(case.root).verify_seal(signature_key="k")
    failed = {c.name for c in result.checks if not c.ok}
    assert {"signature", "signer"} <= failed  # HMAC breaks; case.json still says Alice


def test_legacy_scheme1_hmac_still_verifies():
    import hashlib
    import hmac as hmac_mod

    payload = {"case_state_hash": "a", "report_html_hash": "b", "signed_at": "t"}
    value = hmac_mod.new(b"k", b"a\nb\nt", hashlib.sha256).hexdigest()
    payload["signature"] = {"algorithm": "HMAC-SHA256", "value": value}
    assert verify_hmac_signature(payload, key="k")


def test_null_seal_is_not_tamper_evident(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = _signable_case(tmp_path, id="nul2")
    case.mark_signed()
    result = Case.load(case.root).verify_seal()
    assert result.ok and not result.tamper_evident
