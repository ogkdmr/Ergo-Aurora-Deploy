"""Runtime NaN localization in Ergo's forward pass (ERGO_NAN_CHECK=1, issue #20).

Off by default, and then free: the switches are read once, at import, and every call site in model.py and moe.py
sits behind `if nan_check.ENABLED:`, so the forward pass runs the same kernels in the same order as without this
module.

On, every stage boundary of every layer is checked with torch.isfinite. Each check syncs with the device, so serve
eagerly (no decode graphs). The first non-finite site of a forward pass is logged at ERROR, once per (layer, site):
the ranks, the shape, the count, the first rows and the tokens they belong to; at MoE sites also those tokens'
routes and remap's bookkeeping. Then the site's inputs are checked, so the report says whether the values first go
non-finite there or came in from upstream. Every non-finite failure stops the checks for the rest of its pass, in
every row: everything downstream is non-finite as well, but a later, independent fault in another request's rows then
goes unseen, as the report says. A later failure at a reported (layer, site) is one WARNING line, up to MAX_REPEATS
per kind; past that, failures are tallied: a WARNING line with their count, forward passes and time range (the first
and the last one's times: those between are not logged), at most every TALLY_S seconds. Every line starts with
`ERGO_NAN`, for grep.

Only rows a kernel writes are checked. vllm_xpu_kernels' remap_hidden_states (csrc/moe/remap_hidden_states.cpp, and
the `_use_ref` path of XpuFusedMoe) writes rows [0, total) of the permuted buffer, total = sum(rows_per_expert),
the number of local routes. They are grouped by local expert in expert order: expert e owns
[start_e, start_e + rows_per_expert[e]), start = the exclusive cumsum. Inside a segment the order comes from atomics.
unpermuted_row_to_permuted_row holds a local route's row and -1 for a route to another rank's expert. The grouped
GEMMs write the same rows; rows [total, T*K) are torch.empty garbage by design. `validate_remap` checks that
bookkeeping: each local route has its own row inside its expert's segment, every row in [0, total) is hit exactly
once, and rows_per_expert counts the routes. A duplicate row is what a remap race would leave. Bookkeeping that
fails is reported, then stops the forward pass with a RuntimeError, before the grouped GEMMs and the gather use it.

ERGO_NAN_REPLAY=1 also reruns each local (collective-free) kernel on the same inputs and compares the two outputs bit
for bit. A mismatch means a kernel read memory it does not own or raced; that corrupts finite values too.
ERGO_NAN_DUMP=<dir> saves a small .pt summary of each reported site there.
"""
import math
import os
import time
from dataclasses import dataclass

import torch

from . import logger

ENABLED = os.environ.get("ERGO_NAN_CHECK", "0") == "1"
REPLAY = ENABLED and os.environ.get("ERGO_NAN_REPLAY", "0") == "1"
DUMP_DIR = (os.environ.get("ERGO_NAN_DUMP") or None) if ENABLED else None
SHOW = 8            # rows, tokens and routes listed per report
MAX_REPEATS = 200   # one-line repeat warnings per process and kind; later failures are tallied
TALLY_S = 10.0      # seconds between tally lines of a kind
# validate_remap's error counts; all zero for a correct remap.
REMAP_ERRORS = ("bad_ids", "bad_counts", "count_mismatch", "nonlocal_not_minus1", "out_of_range", "duplicates",
                "unhit", "wrong_segment")


@dataclass
class Routes:
    """One MoE layer's routing, for reports: [T, K] global expert ids and weights, the EP map (global -> local expert,
    or -1) and remap's outputs. `total` (rows remap wrote) is set by Checker.check_remap."""
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    expert_map: torch.Tensor | None = None
    rows_per_expert: torch.Tensor | None = None
    unperm_to_perm: torch.Tensor | None = None
    total: int | None = None


def _bits(t: torch.Tensor) -> torch.Tensor:
    if not t.is_floating_point():
        return t
    return t.contiguous().view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def same_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """0-dim bool tensor: a and b are bit-identical (NaN payloads included)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return torch.zeros((), dtype=torch.bool, device=a.device)
    return (_bits(a) == _bits(b)).all()


def summarize(t: torch.Tensor) -> dict:
    """Host summary of t's non-finite values: count, NaN share, the rows (dim 0) they are in, and the columns of the
    first such row (a tile-shaped hole shows as a column range)."""
    bad = ~torch.isfinite(t)
    s = {"shape": tuple(t.shape), "dtype": str(t.dtype).removeprefix("torch."), "count": int(bad.sum())}
    if not s["count"]:
        return s
    flat = bad.reshape(t.shape[0], -1) if t.dim() > 1 else bad.reshape(-1, 1)
    per_row = flat.sum(1)
    rows = per_row.nonzero().flatten()
    first = int(rows[0])
    cols = flat[first].nonzero().flatten()
    s.update(nan=int(torch.isnan(t).sum()), nrows=rows.numel(), rows=rows[:SHOW].tolist(), first=first,
             first_bad=int(per_row[first]), cols=(int(cols[0]), int(cols[-1])), ncols=int(flat.any(0).sum()))
    return s


def describe(name: str, s: dict) -> str:
    if not s["count"]:
        return f"{name} {s['shape']} {s['dtype']}: finite"
    return (f"{name} {s['shape']} {s['dtype']}: {s['count']} non-finite ({s['nan']} nan, {s['count'] - s['nan']} inf) "
            f"in {s['nrows']} of {s['shape'][0]} rows, first rows {s['rows']}; row {s['first']} has {s['first_bad']} "
            f"in cols {s['cols'][0]}..{s['cols'][1]}; {s['ncols']} distinct cols")


def count_nonfinite(t: torch.Tensor, chunk: int = 1 << 24) -> int:
    """Non-finite elements of a large tensor, `chunk` elements at a time (bounded temporaries)."""
    if not t.numel():
        return 0
    if t.is_contiguous():
        flat = t.view(-1)
        return sum(int((~torch.isfinite(flat[i:i + chunk])).sum()) for i in range(0, flat.numel(), chunk))
    return sum(count_nonfinite(s, chunk) for s in t)


def kv_cache_report(attn) -> list[str]:
    """For an attention site's report: non-finite values in the layer's KV cache tensor (all of it, not only this
    batch's blocks; vLLM allocates it zeroed, so any is a non-finite K or V written earlier)."""
    kv = getattr(attn, "kv_cache", None)
    if not isinstance(kv, torch.Tensor) or not kv.numel():
        return ["KV cache: not bound to this layer"]
    try:
        n = count_nonfinite(kv)
    except Exception as e:  # e.g. an FP8 cache dtype without isfinite on this device
        return [f"KV cache {tuple(kv.shape)} {kv.dtype}: not scanned ({type(e).__name__}: {e})"]
    return [f"KV cache {tuple(kv.shape)} {kv.dtype}: {n} non-finite values"
            + (" (the kernel read a finite cache)" if not n else "")]


# ---- remap's contract --------------------------------------------------------------------------------------------
def _remap_masks(topk_ids, expert_map, rows_per_expert, unperm_to_perm):
    """Device tensors for validate_remap and its report; no host sync. Each index is bounded before it is used: the
    counts and rows under test may be garbage, and they must be reported, not crash the worker."""
    dev = topk_ids.device
    ids = topk_ids.long()
    rpe = rows_per_expert.long()
    if expert_map is None:   # no EP: the ids are local ids
        bad_ids = (ids < 0) | (ids >= rpe.numel())
        local_e = torch.where(bad_ids, -1, ids)
    else:
        n_glob = expert_map.numel()
        bad_ids = (ids < 0) | (ids >= n_glob)
        local_e = torch.where(bad_ids, -1, expert_map.long()[ids.clamp(0, n_glob - 1)])
        bad_ids |= (local_e < -1) | (local_e >= rpe.numel())   # a map entry past rows_per_expert
        local_e = torch.where(bad_ids, -1, local_e)
    local = local_e >= 0
    e = local_e.clamp(min=0)
    expected = torch.zeros(rpe.numel(), dtype=torch.long, device=dev).scatter_add_(0, e.flatten(), local.flatten().long())
    u = unperm_to_perm.long()
    cap = u.numel()   # T*K: the permuted rows that exist
    raw = rpe.sum()
    total = raw.clamp(0, cap)   # the rows remap can have written
    bad_counts = (rpe < 0).sum() + (raw > cap).long()
    in_range = (u >= 0) & (u < total)
    hits = torch.zeros(cap + 1, dtype=torch.long, device=dev).scatter_add_(   # slot cap collects the uncounted
        0, torch.where(local & in_range, u, cap).flatten(), torch.ones(cap, dtype=torch.long, device=dev))[:cap]
    written = torch.arange(cap, device=dev) < total
    start = rpe.cumsum(0) - rpe
    lo = start[e]
    wrong = local & in_range & ((u < lo) | (u >= lo + rpe[e]))
    return dict(ids=ids, rpe=rpe, bad_ids=bad_ids, local_e=local_e, local=local, expected=expected, total=total,
                raw=raw, bad_counts=bad_counts, u=u, in_range=in_range, hits=hits, written=written, start=start,
                wrong=wrong)


def validate_remap(topk_ids, expert_map, rows_per_expert, unperm_to_perm) -> dict:
    """remap_hidden_states' bookkeeping against its contract (module docstring), as host ints with one sync:
    `routes` (T*K, the permuted rows that exist), `local` (routes to this rank's experts), `sum` (of rows_per_expert)
    and `total` (that sum bounded by the rows that exist: the rows remap can have written), and the counts in
    REMAP_ERRORS: ids outside the expert map (or mapped past rows_per_expert), rows_per_expert entries below 0 (plus
    one if they add up past the rows that exist), experts whose row count is wrong, non-local routes not mapped to
    -1, local routes mapped outside [0, total), extra routes on an already-used row, rows in [0, total) that no
    route maps to, and local routes mapped outside their expert's segment."""
    m = _remap_masks(topk_ids, expert_map, rows_per_expert, unperm_to_perm)
    local, written, hits, u = m["local"], m["written"], m["hits"], m["u"]
    values = torch.stack([
        local.sum(), m["total"], m["raw"], m["bad_ids"].sum(), m["bad_counts"], (m["rpe"] != m["expected"]).sum(),
        (~local & ~m["bad_ids"] & (u != -1)).sum(), (local & ~m["in_range"]).sum(),
        ((hits - 1).clamp(min=0) * written).sum(), ((hits == 0) & written).sum(), m["wrong"].sum()]).tolist()
    return {"routes": topk_ids.numel(), **dict(zip(("local", "total", "sum") + REMAP_ERRORS, values))}


def remap_mismatches(routes: Routes, hidden_states: torch.Tensor, remapped: torch.Tensor) -> tuple[int, list[int]]:
    """Local routes whose permuted row is not a bit-exact copy of their token's hidden state: (count, the first of
    them as flat t*K + k indices). Needs routes.total."""
    u = routes.unperm_to_perm.long().flatten()
    k = routes.unperm_to_perm.shape[1]
    idx = ((u >= 0) & (u < routes.total)).nonzero().flatten()
    if not idx.numel():
        return 0, []
    differs = (_bits(remapped[u[idx]]) != _bits(hidden_states[idx // k])).any(-1)
    n = int(differs.sum())
    return n, (idx[differs][:SHOW].tolist() if n else [])


class Checker:
    """The checks of one process (one PP x TP rank)."""

    def __init__(self, pp_rank=0, tp_rank=0, replay=None, dump_dir=None, log=logger):
        self.pp, self.tp, self.dump_dir, self.log = pp_rank, tp_rank, dump_dir, log
        self.replay_all = REPLAY if replay is None else replay
        self.passes = 0           # forward passes begun
        self.reports = 0          # report ids (#n), one per event
        self.reported = set()     # (layer, site, kind) with a full report
        self.repeats = {}         # kind -> repeat lines logged
        self.skip = False         # this pass has reported its first non-finite site
        self.replaying = False    # a replay is running: checks it reaches are the replay's, not the forward pass's
        self.positions = None
        self.tallies = {}         # kind -> failures past the repeat cap not yet in a tally line
        self.clock = time.time

    def begin_pass(self, positions=None):
        self.passes += 1
        self.skip = False
        self.positions = positions
        if self.tallies:
            self._flush_tallies()

    # ---- the checks ------------------------------------------------------------------------------------------
    def check(self, layer, site, outputs, *, inputs=None, routes=None, rows="tokens", valid=None, replay=None,
              extra=None, note=None) -> bool:
        """Check a stage's outputs ({name: tensor}, sliced to the rows its kernel wrote): finite, the per-row `valid`
        masks ({name: bool [rows]}) all true and, in replay mode, bit-identical to `replay()`. `rows` says what dim 0
        indexes: "tokens", "permuted" (remap's rows, mapped to tokens through `routes`) or "other". Only after a
        failure: `inputs` are checked, `extra` returns more report lines (a scan of state the stage wrote, taken
        before any rerun), `replay` reruns the stage and `note` qualifies a NaN that first appears here. A replay must
        be a pure, local kernel: never a collective (a rerun on one rank hangs the others) and never one that writes
        persistent state such as the KV cache (a rerun would overwrite the write under test). It may return a dict,
        a tensor or a tuple (see _replay). True if the outputs are finite and valid."""
        if self.skip or self.replaying:
            return True
        outputs = {k: v for k, v in outputs.items() if v is not None}
        valid = valid or {}
        flags = [torch.isfinite(t).all() for t in outputs.values()] + [v.all() for v in valid.values()]
        again = self._replay(layer, site, replay, outputs) if self.replay_all else None
        if again is not None:
            flags += [same_bits(t, again[k]) for k, t in outputs.items() if k in again]
        ok = torch.stack(flags).tolist() if flags else []
        n_out, n_valid = len(outputs), len(valid)
        finite, is_valid = all(ok[:n_out]), all(ok[n_out:n_out + n_valid])
        if finite and is_valid and all(ok[n_out + n_valid:]):
            return True
        try:
            if not finite:
                self.skip = True
                self._report_nonfinite(layer, site, outputs, inputs or {}, routes, rows, replay, again, extra, note)
            elif not is_valid:
                self._report_invalid(layer, site, valid, routes, rows)
            else:
                self._report_mismatch(layer, site, outputs, again, routes, rows, replay)
        except Exception as e:  # a report must never take the server down
            self.log.error("ERGO_NAN #%d report failed at %s: %s: %s", self.reports, self._where(layer, site),
                           type(e).__name__, e)
        return finite and is_valid

    def check_remap(self, layer, routes: Routes, hidden_states, remapped) -> int:
        """moe.remap: remap's bookkeeping (validate_remap), each local route's row against its token's hidden state,
        and the rows it wrote. Returns the number of rows written, also set as routes.total: 0 if the validation
        itself failed (then nothing about this layer's permuted rows is trusted, and they are not checked). Invalid
        bookkeeping is reported, then raises RuntimeError: the grouped GEMMs and the gather would index with it."""
        if self.skip or self.replaying:
            return remapped.shape[0]
        try:
            stats = validate_remap(routes.topk_ids, routes.expert_map, routes.rows_per_expert, routes.unperm_to_perm)
        except Exception as e:   # the validator must never take the worker down: report it instead
            routes.total = 0
            n = self._first(layer, "moe.remap", "validator", f"{type(e).__name__}: {e}")
            if n is not None:
                self._emit(n, [f"remap validation failed in forward pass {self.passes}: "
                               f"{self._where(layer, 'moe.remap')}: {type(e).__name__}: {e}; this layer's permuted "
                               "rows are not checked"])
            return 0
        routes.total = stats["total"]
        errors = {k: stats[k] for k in REMAP_ERRORS if stats[k]}
        try:
            if errors:
                self._report_remap(layer, routes, stats, errors)
            else:
                n, examples = remap_mismatches(routes, hidden_states, remapped)
                if n:
                    self._report_copies(layer, routes, stats, n, examples)
        except Exception as e:
            self.log.error("ERGO_NAN #%d report failed at %s: %s: %s", self.reports, self._where(layer, "moe.remap"),
                           type(e).__name__, e)
        if errors:   # an XPU kernel handed these counts and rows may read and write past its buffers
            raise RuntimeError(f"ERGO_NAN: remap bookkeeping invalid at {self._where(layer, 'moe.remap')} in forward "
                               f"pass {self.passes}: {errors}; stopped before the grouped GEMMs and the gather")
        self.check(layer, "moe.remap", {"remapped": remapped[:routes.total]}, inputs={"hidden_states": hidden_states},
                   routes=routes, rows="permuted")
        return routes.total

    def check_routes(self, layer, logits, weights, ids, num_experts, replay=None) -> bool:
        """moe.route: finite weights; ids inside [0, num_experts) and distinct per token (top-k picks distinct
        experts; NaN logits can break that). `replay` returns (weights, ids) again."""
        if self.skip or self.replaying:
            return True
        s = ids.sort(-1).values
        valid = {"topk_ids in range": ((ids >= 0) & (ids < num_experts)).all(-1),
                 "topk_ids distinct": (s[:, 1:] != s[:, :-1]).all(-1)}
        return self.check(layer, "moe.route", {"topk_weights": weights, "topk_ids": ids}, inputs={"logits": logits},
                          routes=Routes(ids, weights), valid=valid, replay=replay)

    def _replay(self, layer, site, replay, outputs):
        """replay()'s result as {name: tensor} matching `outputs`: a dict as is, a tensor for the single output, a
        tuple matched in order (extra items dropped); a buffer longer than its output is cut to the output's rows
        (permuted buffers are checked on their written prefix). While it runs, checks are off: a replay may rerun code
        with checks of its own (the torch path's gather reruns _norm_gather), and what they see is the replay's."""
        if replay is None:
            return None
        self.replaying = True
        try:
            got = replay()
        except Exception as e:
            self.log.error("ERGO_NAN replay failed at %s: %s: %s", self._where(layer, site), type(e).__name__, e)
            return None
        finally:
            self.replaying = False
        if isinstance(got, torch.Tensor):
            got = {next(iter(outputs)): got}
        elif not isinstance(got, dict):
            got = dict(zip(outputs, got))
        return {k: v[:outputs[k].shape[0]] if v.dim() and v.shape[0] > outputs[k].shape[0] else v
                for k, v in got.items() if k in outputs and v is not None}

    # ---- reports ---------------------------------------------------------------------------------------------
    def _where(self, layer, site):
        return f"layer={layer} site={site} pp={self.pp} tp={self.tp}"

    def _first(self, layer, site, kind, repeat_line) -> int | None:
        """A new report id if (layer, site, kind) has had no full report yet; otherwise log the one-line repeat, or
        past MAX_REPEATS of this kind add the failure to a tally, and return None."""
        self.reports += 1
        if (layer, site, kind) not in self.reported:
            self.reported.add((layer, site, kind))
            return self.reports
        n = self.repeats[kind] = self.repeats.get(kind, 0) + 1
        if n <= MAX_REPEATS:
            self.log.warning("ERGO_NAN #%d repeat %s: %s, forward pass %d: %s%s", self.reports, kind,
                             self._where(layer, site), self.passes, repeat_line,
                             f" (further {kind} repeats are tallied)" if n == MAX_REPEATS else "")
            return None
        now = self.clock()
        t = self.tallies.setdefault(kind, {"n": 0, "logged": -math.inf})
        if not t["n"]:
            t["t0"], t["p0"] = now, self.passes
        t["n"], t["t1"], t["p1"] = t["n"] + 1, now, self.passes
        self._flush_tallies()
        return None

    def _flush_tallies(self):
        """Log each kind's pending tally once TALLY_S has passed since its last one: at the failure that starts it
        (the first one right away) or at a later pass's start, so the last failures of a burst are logged too."""
        now = self.clock()
        for kind, t in self.tallies.items():
            if t["n"] and now - t["logged"] >= TALLY_S:
                self.log.warning("ERGO_NAN tally %s: %d more events in forward passes %d..%d at %.3f..%.3f (epoch s; "
                                 "repeat lines are capped at %d per worker)", kind, t["n"], t["p0"], t["p1"], t["t0"],
                                 t["t1"], MAX_REPEATS)
                t["n"], t["logged"] = 0, now

    def _emit(self, n, lines):
        for line in lines:
            self.log.error("ERGO_NAN #%d %s", n, line)

    def _pass_line(self):
        p = self.positions
        if p is None or not p.numel():
            return f"forward pass {self.passes}"
        return f"forward pass {self.passes} ({p.numel()} tokens, positions {int(p.min())}..{int(p.max())})"

    def _tokens(self, routes, rows, kind):
        """(tokens, lines) for a site's first bad rows: the rows themselves, or for permuted rows the routes that
        own them and the expert segment they sit in."""
        if kind == "tokens":
            return list(rows), []
        if kind != "permuted" or routes is None or routes.unperm_to_perm is None:
            return [], []
        u = routes.unperm_to_perm.flatten()
        k = routes.unperm_to_perm.shape[1]
        segs = []
        if routes.rows_per_expert is not None:
            rpe = routes.rows_per_expert.long()
            segs = list(zip((rpe.cumsum(0) - rpe).tolist(), rpe.tolist()))
        tokens, lines = [], []
        for r in rows:
            owners = (u == r).nonzero().flatten().tolist()
            e = next((i for i, (lo, n) in enumerate(segs) if lo <= r < lo + n), None)
            seg = f", local expert {e} (rows {segs[e][0]}..{sum(segs[e]) - 1})" if e is not None else ""
            lines.append(f"permuted row {r}: routes (token, k) {[(o // k, o % k) for o in owners]}{seg}")
            tokens += [o // k for o in owners if o // k not in tokens]
        return tokens, lines

    def _token_lines(self, tokens, routes):
        lines = []
        p = self.positions
        if tokens and p is not None and p.dim() == 1 and max(tokens) < p.numel():
            lines.append(f"tokens {tokens[:SHOW]} at positions {p[tokens[:SHOW]].tolist()}")
        if routes is None:
            return lines
        for t in [t for t in tokens if t < routes.topk_ids.shape[0]][:4]:
            ids = routes.topk_ids[t].tolist()
            line = f"token {t}: topk_ids {ids} topk_weights {[round(x, 4) for x in routes.topk_weights[t].tolist()]}"
            if routes.expert_map is not None:
                emap = routes.expert_map
                line += f", local experts {[int(emap[i]) if 0 <= i < emap.numel() else None for i in ids]}"
            if routes.unperm_to_perm is not None:
                line += f", unperm_to_perm {routes.unperm_to_perm[t].tolist()}"
            lines.append(line)
        if routes.rows_per_expert is not None:
            rpe = routes.rows_per_expert
            lines.append(f"rows_per_expert: sum {int(rpe.sum())}, min {int(rpe.min())}, max {int(rpe.max())}, "
                         f"{int((rpe > 0).sum())} of {rpe.numel()} local experts have rows")
        return lines

    def _report_nonfinite(self, layer, site, outputs, inputs, routes, kind, replay, again, extra, note):
        summaries = {k: summarize(t) for k, t in outputs.items()}
        bad = {k: s for k, s in summaries.items() if s["count"]}
        name, first = next(iter(bad.items()))
        n = self._first(layer, site, "non-finite",
                        f"{name} {first['count']} non-finite in {first['nrows']} rows, first rows {first['rows']}")
        if n is None:
            return
        tokens, row_lines = self._tokens(routes, first["rows"], kind)
        lines = [f"first non-finite value of {self._pass_line()}: {self._where(layer, site)}"]
        lines += [describe(k, s) for k, s in summaries.items()] + row_lines + self._token_lines(tokens, routes)
        ins = {k: summarize(t) for k, t in inputs.items() if t is not None}
        lines += [f"input {describe(k, s)}" for k, s in ins.items()]
        upstream = [k for k, s in ins.items() if s["count"]]
        if upstream:
            lines.append(f"came from upstream of {site}: input {', '.join(upstream)} is already non-finite")
        else:
            lines.append(f"NaN first appears at {site}: " + ("its inputs are finite" if ins else "no inputs checked")
                         + (f" ({note})" if note else ""))
        lines.append(f"checks stop here for the rest of forward pass {self.passes} in every row, as at each repeat or "
                     "tallied failure: a later fault in the pass's other rows (another request's, logits included) "
                     "is not seen")
        if extra is not None:   # state as the failing step left it: before any rerun
            lines += extra()
        if replay is not None:
            again = again if again is not None else self._replay(layer, site, replay, outputs)
            for k in [k for k in bad if again is not None and k in again]:
                s2 = summarize(again[k])
                if not s2["count"]:
                    lines.append(f"replay of {site} on the same inputs: {k} is finite, so the non-finite values did "
                                 "not reproduce (nondeterministic kernel)")
                else:
                    same = bool(((~torch.isfinite(outputs[k])) == (~torch.isfinite(again[k]))).all())
                    lines.append(f"replay of {site} on the same inputs: {k} has {s2['count']} non-finite, "
                                 + ("at the same elements (deterministic from these inputs)" if same else
                                    "at other elements (nondeterministic kernel)"))
        try:   # optional: a full or unwritable dump directory must not cost the report
            lines += self._dump(n, layer, site, outputs, inputs, routes, first["rows"], tokens)
        except Exception as e:
            lines.append(f"dump failed: {type(e).__name__}: {e}")
        self._emit(n, lines)

    def _report_invalid(self, layer, site, valid, routes, kind):
        for name, mask in valid.items():
            rows = (~mask).nonzero().flatten()
            if not rows.numel():
                continue
            n = self._first(layer, site, f"invalid {name}", f"{rows.numel()} rows, first {rows[:SHOW].tolist()}")
            if n is None:
                continue
            tokens, row_lines = self._tokens(routes, rows[:SHOW].tolist(), kind)
            self._emit(n, [f"invalid {name} in {self._pass_line()}: {self._where(layer, site)}: {rows.numel()} of "
                           f"{mask.numel()} rows, first rows {rows[:SHOW].tolist()}"]
                       + row_lines + self._token_lines(tokens, routes))

    def _report_mismatch(self, layer, site, outputs, again, routes, kind, replay):
        diffs = {}
        for k, t in outputs.items():
            if k in again and not bool(same_bits(t, again[k])):
                d = _bits(t) != _bits(again[k])
                diffs[k] = d.reshape(t.shape[0], -1).any(1).nonzero().flatten()
        name, rows = next(iter(diffs.items()))
        n = self._first(layer, site, "nondeterministic",
                        f"{name} differs in {rows.numel()} rows, first rows {rows[:SHOW].tolist()}")
        if n is None:
            return
        lines = [f"nondeterministic kernel output in {self._pass_line()}: {self._where(layer, site)}: a rerun on the "
                 "same inputs is not bit-identical"]
        for k, r in diffs.items():
            a, b = outputs[k].float(), again[k].float()
            both = torch.isfinite(a) & torch.isfinite(b)
            dmax = float((a - b).abs().where(both, torch.zeros_like(a)).max())
            lines.append(f"{k} {tuple(outputs[k].shape)}: {r.numel()} rows differ, first rows {r[:SHOW].tolist()}, "
                         f"max |diff| {dmax:.4g} where both are finite")
        tokens, row_lines = self._tokens(routes, rows[:SHOW].tolist(), kind)
        lines += row_lines + self._token_lines(tokens, routes)
        third = self._replay(layer, site, replay, outputs)
        if third is not None:
            first_ok = all(bool(same_bits(outputs[k], third[k])) for k in diffs)
            second_ok = all(bool(same_bits(again[k], third[k])) for k in diffs)
            lines.append("a third run matches " + ("the first (the rerun was the odd one)" if first_ok else
                                                   "the rerun (the forward pass used the odd one)" if second_ok else
                                                   "neither run"))
        self._emit(n, lines)

    def _report_remap(self, layer, routes, stats, errors):
        n = self._first(layer, "moe.remap", "bookkeeping", f"{errors}")
        if n is None:
            return
        m = _remap_masks(routes.topk_ids, routes.expert_map, routes.rows_per_expert, routes.unperm_to_perm)
        k = routes.topk_ids.shape[1]
        lines = [f"remap bookkeeping invalid in {self._pass_line()}: {self._where(layer, 'moe.remap')}: "
                 f"{stats['routes']} routes, {stats['local']} local, sum(rows_per_expert) {stats['sum']} for "
                 f"{stats['routes']} rows; {errors}"]
        bad = m["bad_ids"] | (~m["local"] & (m["u"] != -1)) | (m["local"] & ~m["in_range"]) | m["wrong"]
        dup_rows = ((m["hits"] > 1) & m["written"]).nonzero().flatten()
        if dup_rows.numel():
            bad |= (m["u"].unsqueeze(-1) == dup_rows[:SHOW]).any(-1) & m["local"]
            lines.append(f"rows hit by more than one route: {dup_rows[:SHOW].tolist()}")
        unhit = ((m["hits"] == 0) & m["written"]).nonzero().flatten()
        if unhit.numel():
            lines.append(f"rows in [0, {stats['total']}) that no route maps to: {unhit[:SHOW].tolist()}")
        miscount = (m["rpe"] != m["expected"]).nonzero().flatten()[:SHOW]
        if miscount.numel():
            lines.append(f"rows_per_expert of local experts {miscount.tolist()}: {m['rpe'][miscount].tolist()}, "
                         f"routes to them: {m['expected'][miscount].tolist()}")
        for r in bad.flatten().nonzero().flatten()[:SHOW].tolist():
            le = int(m["local_e"].flatten()[r])
            seg = f", its segment {int(m['start'][le])}..{int(m['start'][le] + m['rpe'][le]) - 1}" if le >= 0 else ""
            lines.append(f"route (token {r // k}, k {r % k}): expert {int(m['ids'].flatten()[r])}, local expert {le}, "
                         f"row {int(m['u'].flatten()[r])}{seg}")
        self._emit(n, lines)

    def _report_copies(self, layer, routes, stats, count, examples):
        n = self._first(layer, "moe.remap", "copy", f"{count} local routes' rows differ from their token's state")
        if n is None:
            return
        k = routes.topk_ids.shape[1]
        u = routes.unperm_to_perm.flatten()
        self._emit(n, [f"remapped rows differ from their tokens' hidden states in {self._pass_line()}: "
                       f"{self._where(layer, 'moe.remap')}: {count} of {stats['local']} local routes",
                       "routes (token, k) -> row: " + ", ".join(f"({r // k}, {r % k}) -> {int(u[r])}"
                                                                for r in examples)])

    def _dump(self, n, layer, site, outputs, inputs, routes, rows, tokens) -> list[str]:
        """ERGO_NAN_DUMP: the outputs' first bad rows, every tensor's summary, small inputs whole, the routes and
        positions, as one small .pt file."""
        if not self.dump_dir:
            return []
        os.makedirs(self.dump_dir, exist_ok=True)
        path = os.path.join(self.dump_dir, f"nan_{n:04d}_pp{self.pp}_tp{self.tp}_L{layer}_{site}_pid{os.getpid()}.pt")
        data = {"layer": layer, "site": site, "pp": self.pp, "tp": self.tp, "pass": self.passes, "rows": rows,
                "tokens": tokens,
                "outputs": {k: {"summary": summarize(t), "bad_rows": t[torch.tensor(rows, device=t.device)].cpu()}
                            for k, t in outputs.items()},
                "inputs": {k: {"summary": summarize(t), "tensor": t.cpu() if t.numel() <= 1 << 20 else None}
                           for k, t in inputs.items() if t is not None},
                "positions": self.positions.cpu() if self.positions is not None else None}
        if routes is not None:
            data["routes"] = {k: getattr(routes, k).cpu() for k in ("topk_ids", "topk_weights", "expert_map",
                                                                     "rows_per_expert", "unperm_to_perm")
                              if getattr(routes, k) is not None}
        torch.save(data, path)
        return [f"dumped to {path}"]


_checker = Checker(dump_dir=DUMP_DIR)


def configure(pp_rank: int, tp_rank: int) -> None:
    """Name this process's ranks in the reports, and log once that the checks are on."""
    _checker.pp, _checker.tp = pp_rank, tp_rank
    logger.warning("ERGO_NAN checks on (pp=%d tp=%d, replay %s, dump %s): every stage of every layer is checked, "
                   "with a host sync each; serve eagerly", pp_rank, tp_rank, "on" if _checker.replay_all else "off",
                   _checker.dump_dir or "off")


def begin_pass(positions=None) -> None:
    _checker.begin_pass(positions)


def check(layer, site, outputs, **kw) -> bool:
    return _checker.check(layer, site, outputs, **kw)


def check_remap(layer, routes, hidden_states, remapped) -> int:
    return _checker.check_remap(layer, routes, hidden_states, remapped)


def check_routes(layer, logits, weights, ids, num_experts, replay=None) -> bool:
    return _checker.check_routes(layer, logits, weights, ids, num_experts, replay=replay)
