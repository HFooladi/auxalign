"""The data manifest must describe the datasets the loaders actually read.

`.gitignore` named `auxalign fetch-data` from the first commit and the command did not exist, so the
documented way to obtain the raw data was a dead reference for months — invisible here, because the
loaders read the sibling repos directly and work fine on this host. The manifest is the fix, and it
can rot the same way: an endpoint added without a manifest entry, or a path renamed in one place.

The checksum check reads the real files and is marked `slow`; the consistency checks do not.
"""

from __future__ import annotations

import pytest

from auxalign.data import loaders
from auxalign.data.manifest import RAW_FILES, check


def test_every_resolved_path_is_in_the_manifest():
    """No loader may read a file the manifest does not describe.

    Scans the loader source for `_resolve("...")` literals rather than trusting a hand-kept list —
    the point is to catch the file somebody adds without touching the manifest.
    """
    import re
    from pathlib import Path

    src = Path(loaders.__file__).read_text()
    resolved = set(re.findall(r'_resolve\(\s*"([^"]+)"', src))
    # `_read_tdc_tab(rel)` resolves its argument, so pick those call sites up too.
    resolved |= set(re.findall(r'_read_tdc_tab\(\s*"([^"]+)"', src))
    known = {rf.path for rf in RAW_FILES.values()}
    assert resolved, "found no _resolve literals — the scan broke, not the manifest"
    assert resolved <= known, f"read by loaders but absent from the manifest: {resolved - known}"


def test_manifest_entries_are_well_formed():
    for key, rf in RAW_FILES.items():
        assert len(rf.sha256) == 64 and rf.sha256.islower(), key
        assert rf.lines > 0, key
        assert rf.source and rf.howto, key
        # A URL is optional (TDC ships through a package), but when present it must be fetchable
        # as written, because `fetch-data --download` passes it straight to urlretrieve.
        if rf.url is not None:
            assert rf.url.startswith("https://"), key


@pytest.mark.slow
def test_recorded_checksums_match_the_files_on_disk():
    """The paper's provenance claim, as a test.

    A dataset revised upstream means a reader is not running these experiments however close the
    numbers look, so this failing is informative rather than annoying.
    """
    rows = check(loaders._WORKSPACE)
    bad = [detail for status, _rf, detail in rows if status != "ok"]
    assert not bad, "manifest does not match the files on disk:\n  " + "\n  ".join(bad)
