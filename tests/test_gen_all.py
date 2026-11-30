"""Verify that the published method signatures match the checked-in schemas."""

from pathlib import Path
from shutil import copytree

import pytest

from scripts.gen_all import ROOT
from scripts.gen_signature import gen_signature


@pytest.mark.parametrize("protocol_version", [1, 2])
def test_generated_signatures_are_in_sync(tmp_path: Path, protocol_version: int) -> None:
    source = ROOT / "src" / "acp"
    if protocol_version == 2:
        source = source / "experimental" / "v2"
    generated = copytree(source, tmp_path / source.name)

    gen_signature(generated, protocol_version=protocol_version)

    for output in generated.rglob("*.py"):
        relative_path = output.relative_to(generated)
        assert output.read_bytes() == (source / relative_path).read_bytes(), relative_path
