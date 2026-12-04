"""nan_check (ERGO_NAN_CHECK): off by default and read once at import. On, the first non-finite site of a forward pass
is reported with its layer, site, ranks, rows and tokens, and with whether its inputs were finite; remap's bookkeeping
is validated against the kernel's contract. Pure torch on CPU, tiny tensors (no vLLM)."""
import logging
import os
import re
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from vllm_ergo_xpu import nan_check  # noqa: E402
from vllm_ergo_xpu.nan_check import Checker, Routes, validate_remap  # noqa: E402

NAN = float("nan")
LOG = logging.getLogger("test.nan_check")


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO, logger=LOG.name)
    return caplog


def errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]


def warnings_(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def checker(**kw):
    kw.setdefault("replay", False)
    return Checker(pp_rank=1, tp_rank=2, log=LOG, **kw)


# ---- switches --------------------------------------------------------------------------------------------------
def switches(**env):
    code = "from vllm_ergo_xpu import nan_check as n; print(n.ENABLED, n.REPLAY, n.DUMP_DIR)"
    base = {k: v for k, v in os.environ.items() if not k.startswith("ERGO_NAN")}
    r = subprocess.run([sys.executable, "-c", code], env={**base, **env}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_off_by_default_and_the_side_switches_need_the_main_one():
    assert switches() == ["False", "False", "None"]
    assert switches(ERGO_NAN_REPLAY="1", ERGO_NAN_DUMP="/tmp/x") == ["False", "False", "None"]
    assert switches(ERGO_NAN_CHECK="1") == ["True", "False", "None"]
    assert switches(ERGO_NAN_CHECK="1", ERGO_NAN_REPLAY="1", ERGO_NAN_DUMP="/tmp/x") == ["True", "True", "/tmp/x"]


def test_the_switch_is_read_once_at_import(monkeypatch):
    before = nan_check.ENABLED
    monkeypatch.setenv("ERGO_NAN_CHECK", "0" if before else "1")
    assert nan_check.ENABLED is before


# ---- finiteness checks -----------------------------------------------------------------------------------------
def test_finite_outputs_pass_silently(log):
    c = checker()
    c.begin_pass(torch.arange(4))
    assert c.check(3, "attn.qkv", {"qkv": torch.randn(4, 6)}, inputs={"x": torch.randn(4, 6)})
    assert not log.records


def test_an_injected_nan_is_reported_with_its_layer_site_ranks_rows_and_tokens(log):
    c = checker()
    c.begin_pass(torch.tensor([10, 11, 12, 13]))
    q, k = torch.randn(4, 8), torch.randn(4, 4)
    q[2, 5] = NAN
    assert not c.check(7, "attn.qk_norm_rope", {"q": q, "k": k}, inputs={"qkv": torch.randn(4, 16)})
    lines = errors(log)
    assert all(line.startswith("ERGO_NAN #1 ") for line in lines)
    text = "\n".join(lines)
    assert "first non-finite value of forward pass 1 (4 tokens, positions 10..13)" in lines[0]
    assert "layer=7 site=attn.qk_norm_rope pp=1 tp=2" in lines[0]
    assert "q (4, 8) float32: 1 non-finite (1 nan, 0 inf) in 1 of 4 rows, first rows [2]" in text
    assert "row 2 has 1 in cols 5..5" in text and "k (4, 4) float32: finite" in text
    assert "tokens [2] at positions [12]" in text
    assert "input qkv (4, 16) float32: finite" in text
    assert "NaN first appears at attn.qk_norm_rope: its inputs are finite" in text


def test_a_non_finite_input_points_upstream(log):
    c = checker()
    c.begin_pass()
    x = torch.randn(3, 4)
    x[1] = float("inf")
    out = torch.randn(3, 4)
    out[1] = NAN
    assert not c.check(2, "residual_norm.attn", {"residual": out}, inputs={"attn_out": x, "residual_in": torch.ones(3, 4)})
    text = "\n".join(errors(log))
    assert "input attn_out (3, 4) float32: 4 non-finite (0 nan, 4 inf)" in text
    assert "came from upstream of residual_norm.attn: input attn_out is already non-finite" in text
    assert "first appears" not in text


def test_once_per_layer_and_site_then_one_line_repeats(log):
    c = checker()
    bad = torch.tensor([[1.0, NAN]])
    for _ in range(3):
        c.begin_pass()
        c.check(5, "moe.gemm2", {"gemm2_out": bad}, rows="other")
    c.begin_pass()
    c.check(6, "moe.gemm2", {"gemm2_out": bad}, rows="other")
    firsts = [m for m in errors(log) if "first non-finite value" in m]
    assert [m.split(": ", 1)[1] for m in firsts] == ["layer=5 site=moe.gemm2 pp=1 tp=2", "layer=6 site=moe.gemm2 pp=1 tp=2"]
    repeats = warnings_(log)
    assert len(repeats) == 2 and all("repeat non-finite: layer=5 site=moe.gemm2 pp=1 tp=2" in m for m in repeats)
    assert repeats[0].startswith("ERGO_NAN #2 ") and "forward pass 2" in repeats[0]


def test_repeats_are_capped_per_kind(log, monkeypatch):
    """A kernel that is nondeterministic by design repeats at every pass; it must not use up the NaN repeats."""
    monkeypatch.setattr(nan_check, "MAX_REPEATS", 2)
    c = checker(replay=True)
    out = torch.ones(1, 2)
    for _ in range(4):
        c.begin_pass()
        c.check(1, "attn.qkv", {"qkv": out}, replay=lambda: out + 1)
    for _ in range(4):
        c.begin_pass()
        c.check(1, "attn.core", {"o": torch.tensor([[NAN]])})
    repeats = [m for m in warnings_(log) if re.match(r"ERGO_NAN #\d+ repeat ", m)]
    assert [m.split(" repeat ")[1].split(":")[0] for m in repeats] == ["nondeterministic", "nondeterministic",
                                                                         "non-finite", "non-finite"]
    assert repeats[1].endswith("(further nondeterministic repeats are tallied)")
    tallies = [m.split("tally ")[1].split(":")[0] for m in warnings_(log) if m.startswith("ERGO_NAN tally ")]
    assert tallies == ["nondeterministic", "non-finite"]   # each kind's 4th failure, past its own cap


def test_failures_past_the_repeat_cap_are_tallied_with_their_passes_and_times(log, monkeypatch):
    """Copilot (PR #25): past the repeat cap the checks still saw failures but logged nothing, so nan_probe could
    call a NaN response 'not seen by the checks'. Capped failures are tallied: a WARNING line with their count,
    forward passes and exact time range, at most every TALLY_S per kind, and flushed at the next pass after that."""
    monkeypatch.setattr(nan_check, "MAX_REPEATS", 1)
    monkeypatch.setattr(nan_check, "TALLY_S", 60.0)
    now = [1000.0]
    c = checker()
    c.clock = lambda: now[0]
    for _ in range(4):                    # a report, a repeat, then two tallied failures
        now[0] += 1.0
        c.begin_pass()
        c.check(1, "attn.core", {"o": torch.tensor([[NAN]])})
    tallies = [m for m in warnings_(log) if " tally " in m]
    assert warnings_(log)[0].endswith("(further non-finite repeats are tallied)")
    assert tallies == ["ERGO_NAN tally non-finite: 1 more events in forward passes 3..3 at 1003.000..1003.000 "
                       "(epoch s; repeat lines are capped at 1 per worker)"]   # the first one at once
    now[0] += 61.0
    c.begin_pass()                        # no failure: the pending tally is flushed all the same
    tallies = [m for m in warnings_(log) if " tally " in m]
    assert tallies[1] == ("ERGO_NAN tally non-finite: 1 more events in forward passes 4..4 at 1004.000..1004.000 "
                          "(epoch s; repeat lines are capped at 1 per worker)")


def test_checks_stop_for_the_rest_of_the_pass_after_the_first_failure(log, monkeypatch):
    c = checker()
    c.begin_pass()
    assert not c.check(1, "attn.core", {"o": torch.tensor([[NAN]])})

    def boom(*a, **k):
        raise AssertionError("checked after the pass's first failure")

    monkeypatch.setattr(torch, "isfinite", boom)
    assert c.check(1, "attn.wo", {"out": torch.tensor([[NAN]])})   # skipped: downstream of the reported NaN
    monkeypatch.undo()
    c.begin_pass()
    assert not c.check(1, "attn.wo", {"out": torch.tensor([[NAN]])})


def test_a_report_says_the_rest_of_its_pass_goes_unchecked_in_every_row(log):
    """Copilot (PR #25): a NaN in one request's rows stops the checks for the whole pass, so another request's later,
    independent fault in it, logits included, is never checked. The report says so."""
    c = checker()
    c.begin_pass()
    assert not c.check(3, "attn.core", {"o": torch.tensor([[1.0], [NAN]])})
    assert c.check(9, "logits", {"logits": torch.tensor([[NAN], [1.0]])})   # row 0's own fault: not checked
    assert [m for m in errors(log) if "checks stop" in m] == [
        "ERGO_NAN #1 checks stop here for the rest of forward pass 1 in every row, as at each repeat or tallied "
        "failure: a later fault in the pass's other rows (another request's, logits included) is not seen"]


def test_a_failed_report_is_logged_not_raised(log, monkeypatch):
    c = checker()
    c.begin_pass()
    monkeypatch.setattr(nan_check, "summarize", lambda t: 1 / 0)
    assert not c.check(1, "attn.core", {"o": torch.tensor([[NAN]])})
    assert any("report failed at layer=1 site=attn.core" in m and "ZeroDivisionError" in m for m in errors(log))


# ---- replays ---------------------------------------------------------------------------------------------------
def test_a_failure_reruns_the_stage_and_says_whether_it_reproduces(log):
    bad = torch.tensor([[1.0, NAN], [2.0, 3.0]])
    c = checker()
    c.begin_pass()
    c.check(4, "moe.gemm1", {"gemm1_out": bad}, rows="other", replay=lambda: torch.ones(2, 2))
    c.begin_pass()
    c.check(5, "moe.gemm1", {"gemm1_out": bad}, rows="other", replay=lambda: bad.clone())
    text = "\n".join(errors(log))
    assert "replay of moe.gemm1 on the same inputs: gemm1_out is finite, so the non-finite values did not reproduce" in text
    assert "gemm1_out has 1 non-finite, at the same elements (deterministic from these inputs)" in text


def test_a_report_scans_state_before_the_stage_is_rerun(log):
    """`extra` describes state (the KV cache) as the failing step left it: it runs before any replay."""
    state = {"bad": 1}

    def rerun():
        state["bad"] = 0
        return torch.ones(1, 2)

    c = checker()
    c.begin_pass()
    c.check(1, "attn.core", {"o": torch.tensor([[NAN, 1.0]])}, replay=rerun,
            extra=lambda: [f"state bad={state['bad']}"])
    assert "state bad=1" in "\n".join(errors(log))


def test_replay_mode_compares_every_stage_bit_for_bit(log):
    out = torch.randn(4, 3)
    runs = iter([out.clone(), out.clone()])
    c = checker(replay=True)
    c.begin_pass()
    assert c.check(9, "attn.qkv", {"qkv": out}, replay=lambda: (next(runs), None))   # a tuple, like a vLLM linear
    assert not log.records

    odd = out.clone()
    odd[2, 1] += 1.0
    runs = iter([odd, odd.clone()])   # the rerun differs, and a third run agrees with it
    assert c.check(9, "attn.qkv", {"qkv": out}, replay=lambda: next(runs))   # finite: the pass goes on
    lines = errors(log)
    assert "nondeterministic kernel output in forward pass 1: layer=9 site=attn.qkv pp=1 tp=2" in lines[0]
    assert "qkv (4, 3): 1 rows differ, first rows [2], max |diff| 1 where both are finite" in lines[1]
    assert lines[-1].endswith("a third run matches the rerun (the forward pass used the odd one)")


def test_checks_inside_a_replay_leave_the_forward_pass_alone(log):
    """Copilot (PR #25): the torch path's gather replay re-enters _norm_gather and its moe.expert_norm check. A NaN only
    in the replay was logged as the pass's first non-finite value and set skip, which hid the later forward sites."""
    c = checker(replay=True)
    c.begin_pass()
    out = torch.ones(2, 2)

    def rerun():
        c.check(5, "moe.expert_norm", {"normed": torch.tensor([[NAN]])})   # non-finite only in the replay
        return out.clone()

    assert c.check(5, "moe.expert_norm_gather", {"routed": out}, replay=rerun)
    assert not c.skip and not errors(log)
    assert not c.check(6, "attn.core", {"o": torch.tensor([[NAN]])})   # the forward pass is still checked
    assert "layer=6 site=attn.core" in errors(log)[0]


def test_replay_buffers_are_cut_to_the_rows_checked():
    """A permuted buffer is checked on its written prefix; its rerun returns the whole buffer."""
    c = checker(replay=True)
    c.begin_pass()
    full = torch.randn(6, 2)
    rerun = torch.cat([full[:4], torch.full((2, 2), NAN)])   # garbage past the written rows
    assert c.check(1, "moe.gemm1", {"gemm1_out": full[:4]}, rows="permuted", replay=lambda: rerun)


def test_dump_writes_a_small_summary(tmp_path, log):
    c = checker(dump_dir=str(tmp_path))
    c.begin_pass(torch.arange(3))
    bad = torch.randn(3, 4)
    bad[1, 2] = NAN
    c.check(2, "attn.core", {"o": bad}, inputs={"q": torch.randn(3, 4)})
    (path,) = tmp_path.glob("nan_0001_pp1_tp2_L2_attn.core_pid*.pt")
    d = torch.load(path)
    assert (d["layer"], d["site"], d["rows"], d["tokens"]) == (2, "attn.core", [1], [1])
    assert d["outputs"]["o"]["bad_rows"].shape == (1, 4) and d["outputs"]["o"]["summary"]["count"] == 1
    assert d["inputs"]["q"]["tensor"].shape == (3, 4) and d["positions"].tolist() == [0, 1, 2]
    assert any(f"dumped to {path}" in m for m in errors(log))


def test_a_failed_dump_keeps_the_report(tmp_path, log):
    """Copilot (PR #25): an unwritable dump directory raised before the report was logged, leaving only 'report
    failed' while the site counted as reported. The report is logged with the dump's failure in it."""
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    c = checker(dump_dir=str(blocker))
    c.begin_pass()
    assert not c.check(2, "attn.core", {"o": torch.tensor([[NAN]])})
    text = "\n".join(errors(log))
    assert "ERGO_NAN #1 first non-finite value of forward pass 1: layer=2 site=attn.core pp=1 tp=2" in text
    assert "ERGO_NAN #1 dump failed: FileExistsError" in text and "report failed" not in text


def test_kv_cache_report_counts_non_finite_values_in_chunks():
    class Attn:
        kv_cache = torch.zeros(2, 5, 3, 4)

    assert nan_check.kv_cache_report(Attn()) == ["KV cache (2, 5, 3, 4) torch.float32: 0 non-finite values "
                                                 "(the kernel read a finite cache)"]
    Attn.kv_cache[1, 4, 2, 3] = NAN
    Attn.kv_cache[0, 0, 0, 0] = float("-inf")
    assert nan_check.kv_cache_report(Attn())[0].endswith(": 2 non-finite values")
    assert nan_check.count_nonfinite(Attn.kv_cache.transpose(0, 3), chunk=7) == 2   # non-contiguous, small chunks
    assert nan_check.kv_cache_report(object()) == ["KV cache: not bound to this layer"]


# ---- remap's contract ------------------------------------------------------------------------------------------
E, NL, K, T, H = 16, 4, 3, 6, 8   # 16 experts, this rank owns 4..7; top-3; 6 tokens


def expert_map(first=4):
    m = torch.full((E,), -1, dtype=torch.int32)
    m[first:first + NL] = torch.arange(NL, dtype=torch.int32)
    return m


def routes_ids(seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).int()
    ids[0] = torch.tensor([4, 5, 9])     # two local routes
    ids[1] = torch.tensor([0, 1, 2])     # none local
    ids[2] = torch.tensor([7, 6, 4])     # all local
    return ids


def ref_remap(x, ids, emap, shuffle_seed=None):
    """remap_hidden_states' contract (vllm_xpu_kernels csrc/moe/remap_hidden_states.cpp, the _use_ref path): local
    routes fill rows [0, total) grouped by local expert in order, -1 for the others, garbage (NaN) past total.
    `shuffle_seed` permutes rows inside each expert's segment, as the kernel's atomics may."""
    local_e = emap[ids.long()].long()
    rpe = torch.bincount(local_e[local_e >= 0], minlength=NL)
    start = rpe.cumsum(0) - rpe
    order = [list(range(int(s), int(s + n))) for s, n in zip(start, rpe)]
    if shuffle_seed is not None:
        g = torch.Generator().manual_seed(shuffle_seed)
        order = [[o[i] for i in torch.randperm(len(o), generator=g).tolist()] for o in order]
    used = [0] * NL
    u2p = torch.full(ids.shape, -1, dtype=torch.int32)
    remapped = torch.full((ids.numel(), x.shape[1]), NAN, dtype=x.dtype)
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            e = int(local_e[t, k])
            if e >= 0:
                r = order[e][used[e]]
                used[e] += 1
                u2p[t, k] = r
                remapped[r] = x[t]
    return remapped, rpe.int(), u2p


def errs(stats):
    return {k: v for k, v in stats.items() if k in nan_check.REMAP_ERRORS and v}


@pytest.mark.parametrize("shuffle", [None, 1, 2])
def test_a_correct_remap_validates_in_any_order_within_an_expert(shuffle):
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    _, rpe, u2p = ref_remap(x, ids, emap, shuffle)
    s = validate_remap(ids, emap, rpe, u2p)
    local = int((emap[ids.long()] >= 0).sum())
    assert errs(s) == {} and s["total"] == s["local"] == local and s["routes"] == T * K


def test_a_duplicate_row_is_caught():
    """A remap race: two routes on one row, so another row is never written."""
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    _, rpe, u2p = ref_remap(x, ids, emap)
    u2p[2, 1] = u2p[2, 0]   # token 2's routes to local experts 3 and 2: different segments, so also wrong_segment
    assert errs(validate_remap(ids, emap, rpe, u2p)) == {"duplicates": 1, "unhit": 1, "wrong_segment": 1}
    _, rpe, u2p = ref_remap(x, ids, emap)
    seg = (rpe.long().cumsum(0) - rpe.long())[0]    # expert 0's segment holds tokens 0 and 2
    r0, r2 = (u2p == seg).nonzero().tolist()[0], (u2p == seg + 1).nonzero().tolist()[0]
    u2p[r2[0], r2[1]] = u2p[r0[0], r0[1]]           # a duplicate inside one segment
    assert errs(validate_remap(ids, emap, rpe, u2p)) == {"duplicates": 1, "unhit": 1}


def test_out_of_range_non_local_wrong_segment_and_miscounted_rows_are_caught():
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    _, rpe, u2p = ref_remap(x, ids, emap)
    total = int(rpe.sum())
    bad = u2p.clone()
    bad[0, 0] = total                    # past the written rows
    assert errs(validate_remap(ids, emap, rpe, bad)) == {"out_of_range": 1, "unhit": 1}
    bad = u2p.clone()
    bad[1, 0] = 0                        # a route to another rank's expert
    assert errs(validate_remap(ids, emap, rpe, bad)) == {"nonlocal_not_minus1": 1}
    bad = u2p.clone()
    bad[0, 0], bad[2, 0] = u2p[2, 0], u2p[0, 0]   # (0,0) -> local 0, (2,0) -> local 3: swapped segments
    assert errs(validate_remap(ids, emap, rpe, bad)) == {"wrong_segment": 2}
    miscount = rpe.clone()
    miscount[1] += 1
    assert errs(validate_remap(ids, emap, miscount, u2p))["count_mismatch"] == 1
    bad_ids = ids.clone()
    bad_ids[3, 0] = E                    # outside the expert map
    assert errs(validate_remap(bad_ids, emap, rpe, u2p))["bad_ids"] == 1


def test_counts_past_the_route_capacity_are_reported_not_raised():
    """Copilot (PR #25): one route, rows_per_expert [3] and row 2 passed `u < total` but indexed past the 2-slot hits
    buffer, and the IndexError killed the worker. Rows and totals are bounded by the T*K rows that exist."""
    one = torch.tensor([[0]], dtype=torch.int32)
    s = validate_remap(one, torch.tensor([0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32),
                       torch.tensor([[2]], dtype=torch.int32))
    assert (s["routes"], s["local"], s["total"], s["sum"]) == (1, 1, 1, 3)   # total: the rows that can exist
    assert errs(s) == {"bad_counts": 1, "count_mismatch": 1, "out_of_range": 1, "unhit": 1}


def test_negative_counts_are_reported():
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    _, rpe, u2p = ref_remap(x, ids, emap)
    rpe[1] = -2
    s = validate_remap(ids, emap, rpe, u2p)
    assert s["bad_counts"] == 1 and s["count_mismatch"] == 1 and s["total"] == max(int(rpe.sum()), 0)


def test_a_map_entry_past_rows_per_expert_is_reported_not_raised():
    """An expert map naming local expert NL+3 of NL indexed the per-expert counts out of bounds, and raised."""
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    _, rpe, u2p = ref_remap(x, ids, emap)
    emap[5] = NL + 3
    s = validate_remap(ids, emap, rpe, u2p)
    assert s["bad_ids"] == int((ids == 5).sum()) >= 1


def test_check_remap_reports_a_failed_validation_instead_of_raising(log, monkeypatch):
    def boom(*a):
        raise RuntimeError("device-side assert")

    monkeypatch.setattr(nan_check, "validate_remap", boom)
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    remapped, rpe, u2p = ref_remap(x, ids, emap)
    routes = Routes(ids, torch.rand(T, K), emap, rpe, u2p)
    c = checker()
    c.begin_pass()
    assert c.check_remap(4, routes, x, remapped) == 0 == routes.total   # nothing is trusted: no permuted checks
    (line,) = [m for m in errors(log) if "remap validation failed" in m]
    assert "layer=4 site=moe.remap pp=1 tp=2" in line and "RuntimeError: device-side assert" in line


def test_check_remap_reports_counts_past_the_capacity_then_stops_the_pass(log):
    """Copilot (PR #25): clamping total protected the checks' slices only; the grouped GEMMs still got the count 3
    for 1 allocated row, and the gather the row 2. Invalid bookkeeping is reported, then raises before them."""
    one = torch.tensor([[0]], dtype=torch.int32)
    routes = Routes(one, torch.ones(1, 1), torch.tensor([0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32),
                    torch.tensor([[2]], dtype=torch.int32))
    c = checker()
    c.begin_pass()
    with pytest.raises(RuntimeError, match=r"remap bookkeeping invalid at layer=4 site=moe.remap pp=1 tp=2 in "
                                           r"forward pass 1: .*'bad_counts': 1.*stopped before the grouped GEMMs"):
        c.check_remap(4, routes, torch.ones(1, H), torch.ones(1, H))
    assert routes.total == 1
    text = "\n".join(errors(log))
    assert "remap bookkeeping invalid" in text and "sum(rows_per_expert) 3 for 1 rows" in text
    assert "'bad_counts': 1" in text and "route (token 0, k 0): expert 0, local expert 0, row 2" in text


def test_check_remap_reports_a_duplicate_row_with_its_routes(log):
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    remapped, rpe, u2p = ref_remap(x, ids, emap)
    u2p[2, 1] = u2p[2, 0]
    routes = Routes(ids, torch.rand(T, K), emap, rpe, u2p)
    c = checker()
    c.begin_pass()
    with pytest.raises(RuntimeError, match="remap bookkeeping invalid"):
        c.check_remap(11, routes, x, remapped)
    assert routes.total == int(rpe.sum())
    text = "\n".join(errors(log))
    assert "remap bookkeeping invalid in forward pass 1: layer=11 site=moe.remap pp=1 tp=2" in text
    assert "'duplicates': 1" in text and f"rows hit by more than one route: [{int(u2p[2, 0])}]" in text
    assert "route (token 2, k 1): expert 6, local expert 2" in text


def test_check_remap_ignores_garbage_past_the_written_rows(log):
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    remapped, rpe, u2p = ref_remap(x, ids, emap, shuffle_seed=3)
    assert torch.isnan(remapped[int(rpe.sum()):]).all()   # garbage by design
    c = checker()
    c.begin_pass()
    c.check_remap(1, Routes(ids, torch.rand(T, K), emap, rpe, u2p), x, remapped)
    assert not log.records


def test_check_remap_catches_a_row_holding_another_tokens_state(log):
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    remapped, rpe, u2p = ref_remap(x, ids, emap)
    remapped[int(u2p[2, 2])] = x[3]
    c = checker()
    c.begin_pass()
    c.check_remap(1, Routes(ids, torch.rand(T, K), emap, rpe, u2p), x, remapped)
    text = "\n".join(errors(log))
    assert "remapped rows differ from their tokens' hidden states" in text and "1 of" in text
    assert f"(2, 2) -> {int(u2p[2, 2])}" in text


def test_a_nan_in_a_permuted_row_is_traced_to_its_token_and_routes(log):
    ids, emap, x = routes_ids(), expert_map(), torch.randn(T, H)
    remapped, rpe, u2p = ref_remap(x, ids, emap)
    w = torch.rand(T, K)
    routes = Routes(ids, w, emap, rpe, u2p)
    c = checker()
    c.begin_pass(torch.tensor([5, 6, 7, 8, 9, 10]))
    total = c.check_remap(12, routes, x, remapped)
    gemm2 = torch.randn(remapped.shape[0], H)
    row = int(u2p[2, 1])
    gemm2[row, 3:5] = NAN
    gemm2[total:] = NAN   # unwritten rows: not checked
    assert not c.check(12, "moe.gemm2", {"gemm2_out": gemm2[:total]}, inputs={"act": torch.randn(total, 4)},
                       routes=routes, rows="permuted")
    text = "\n".join(errors(log))
    seg = (rpe.long().cumsum(0) - rpe.long()).tolist()
    assert f"gemm2_out ({total}, {H}) float32: 2 non-finite (2 nan, 0 inf) in 1 of {total} rows, first rows [{row}]" in text
    assert f"permuted row {row}: routes (token, k) [(2, 1)], local expert 2 (rows {seg[2]}..{seg[2] + int(rpe[2]) - 1})" in text
    assert "tokens [2] at positions [7]" in text
    assert f"token 2: topk_ids [7, 6, 4] topk_weights {[round(v, 4) for v in w[2].tolist()]}" in text
    assert f"local experts [3, 2, 0], unperm_to_perm {u2p[2].tolist()}" in text
    assert f"rows_per_expert: sum {total}, min {int(rpe.min())}, max {int(rpe.max())}" in text
    assert "NaN first appears at moe.gemm2: its inputs are finite" in text


def test_routes_with_out_of_range_or_repeated_experts_are_invalid(log):
    c = checker()
    c.begin_pass()
    ids = routes_ids()
    w = torch.rand(T, K)
    assert c.check_routes(3, torch.randn(T, E), w, ids, E)
    ids[4] = torch.tensor([2, 2, 3])
    ids[5, 0] = E
    assert not c.check_routes(3, torch.randn(T, E), w, ids, E)
    text = "\n".join(errors(log))
    assert "invalid topk_ids in range in forward pass 1: layer=3 site=moe.route pp=1 tp=2: 1 of 6 rows, first rows [5]" in text
    assert "invalid topk_ids distinct in forward pass 1: layer=3 site=moe.route pp=1 tp=2: 1 of 6 rows, first rows [4]" in text
    assert "token 4: topk_ids [2, 2, 3]" in text
