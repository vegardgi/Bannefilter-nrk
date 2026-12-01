import pytest

from hls_util import build_hls


@pytest.fixture(scope="session")
def hls(tmp_path_factory):
    """Liten, ekte HLS-strøm (7 biter à 2 s, to varianter) – lages én gang per testkjøring."""
    return build_hls(tmp_path_factory.mktemp("hls"))
