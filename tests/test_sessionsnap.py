import pytest
import desktop.sessionsnap as mod

CASES = [
    ("scs_incremental_log", (1,)),
    ("scs_version_vector", (1,)),
    ("scs_cancel_marker", (1,)),
    ("scs_tab_namespace", (1,)),
    ("scs_async_flush", (1,)),
    ("scs_integrity_check", (1,)),
    ("load_sessionsnap", (1,)),
    ("build_sessionsnap", (1,)),
    ("render_sessionsnap", (1,)),
    ("validate_sessionsnap", (1,)),
    ("metrics_sessionsnap", (1,)),
    ("audit_sessionsnap", (1,)),
    ("fallback_sessionsnap", (1,)),
    ("determinism_sessionsnap", (1,)),
    ("replay_sessionsnap", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
