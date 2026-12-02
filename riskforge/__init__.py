from collections import defaultdict
from dataclasses import dataclass
import math

HORIZONS = (10, 20, 40, 60, 120)
_ALLOWED_HORIZONS = frozenset(HORIZONS)


@dataclass(frozen=True)
class Tape:
    horizons: tuple[int, ...]
    reduced: frozenset[int]
    current: tuple[tuple[float, ...], ...]
    stressed: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Trade:
    trade_id: str
    desk: str
    delta: tuple[tuple[int, float], ...] = ()
    gamma: tuple[tuple[int, int, float], ...] = ()


@dataclass(frozen=True)
class Report:
    current_full: float
    current_reduced: float
    stressed_reduced: float
    stressed_metric: float
    desk_contributions: dict[str, float]


def _validate_confidence(confidence):
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Confidence must be a finite number in [0, 1)")
    if not math.isfinite(confidence) or not (0.0 <= confidence < 1.0):
        raise ValueError("Confidence must be in [0, 1)")


def _validate_tape(tape):
    if not isinstance(tape, Tape):
        raise ValueError("Expected a Tape instance")
    horizons = tuple(tape.horizons)
    if not horizons:
        raise ValueError("Tape horizons must be nonempty")
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, int) or h not in _ALLOWED_HORIZONS:
            raise ValueError(f"Unsupported horizon: {h}")
    width = len(horizons)

    reduced = frozenset(tape.reduced)
    if not reduced:
        raise ValueError("Reduced factor set must be nonempty")
    for idx in reduced:
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < width):
            raise ValueError(f"Invalid reduced factor index: {idx}")

    def check_window(window, label):
        rows = tuple(tuple(row) for row in window)
        if not rows:
            raise ValueError(f"{label} window must be nonempty")
        for row in rows:
            if len(row) != width:
                raise ValueError(f"{label} window row width mismatch")
            for val in row:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ValueError(f"{label} window contains nonfinite value")
        return rows

    current = check_window(tape.current, "Current")
    stressed = check_window(tape.stressed, "Stressed")
    return horizons, reduced, current, stressed


def _validate_trade(trade, width):
    if not isinstance(trade, Trade):
        raise ValueError("Expected a Trade instance")
    if not isinstance(trade.trade_id, str) or not trade.trade_id.strip():
        raise ValueError("trade_id must be a nonempty string")
    if not isinstance(trade.desk, str) or not trade.desk.strip():
        raise ValueError("desk must be a nonempty string")

    delta_agg = defaultdict(float)
    for item in trade.delta:
        if len(item) != 2:
            raise ValueError("Invalid delta entry")
        i, coeff = item
        if isinstance(i, bool) or not isinstance(i, int) or not (0 <= i < width):
            raise ValueError(f"Invalid delta factor index: {i}")
        if isinstance(coeff, bool) or not isinstance(coeff, (int, float)) or not math.isfinite(coeff):
            raise ValueError("Delta coefficient must be finite")
        delta_agg[i] += float(coeff)

    gamma_agg = defaultdict(float)
    for item in trade.gamma:
        if len(item) != 3:
            raise ValueError("Invalid gamma entry")
        i, j, coeff = item
        if (isinstance(i, bool) or not isinstance(i, int)
                or isinstance(j, bool) or not isinstance(j, int)):
            raise ValueError("Gamma indices must be integers")
        if not (0 <= i < width and 0 <= j < width) or i > j:
            raise ValueError(f"Invalid or reversed gamma pair: ({i}, {j})")
        if isinstance(coeff, bool) or not isinstance(coeff, (int, float)) or not math.isfinite(coeff):
            raise ValueError("Gamma coefficient must be finite")
        gamma_agg[(i, j)] += float(coeff)

    clean_delta = tuple(sorted((i, c) for i, c in delta_agg.items() if c != 0.0))
    clean_gamma = tuple(sorted((pair[0], pair[1], c) for pair, c in gamma_agg.items() if c != 0.0))
    return clean_delta, clean_gamma


def _tail_weights(losses, confidence):
    """Compute signed ES and unit-mass tail weights handling ties across the boundary."""
    n = len(losses)
    if n == 0:
        raise ValueError("Losses must be nonempty")
    k = (1.0 - confidence) * n
    if k <= 0.0:
        raise ValueError("Tail mass must be positive")

    order = sorted(range(n), key=lambda idx: losses[idx], reverse=True)
    weights = [0.0] * n
    remaining = k
    pos = 0
    while pos < n and remaining > 1e-15:
        val = losses[order[pos]]
        end = pos + 1
        while end < n and losses[order[end]] == val:
            end += 1
        group_size = end - pos
        if remaining >= group_size - 1e-15:
            take = 1.0
            remaining -= group_size
        else:
            take = remaining / group_size
            remaining = 0.0
        for idx in order[pos:end]:
            weights[idx] = take
        pos = end

    es = math.fsum(w * l for w, l in zip(weights, losses)) / k
    return es, weights, k


def expected_shortfall(losses, confidence=0.975):
    """Return signed historical ES."""
    _validate_confidence(confidence)
    loss_tuple = tuple(float(x) for x in losses)
    if not loss_tuple or any(not math.isfinite(x) for x in loss_tuple):
        raise ValueError("Losses must be nonempty and finite")
    es, _, _ = _tail_weights(loss_tuple, confidence)
    return es


def _horizon_masks(horizons, reduced):
    masks = {}
    for h in HORIZONS:
        full_set = frozenset(i for i, fh in enumerate(horizons) if fh >= h)
        red_set = full_set & reduced
        masks[h] = (full_set, red_set)
    return masks


def _window_basis(window, width):
    """Precompute scenario factor vectors and upper-triangular cross-products."""
    n = len(window)
    x = [[row[i] for row in window] for i in range(width)]
    xx = {}
    for i in range(width):
        xi = x[i]
        for j in range(i, width):
            xj = x[j]
            xx[(i, j)] = [xi[s] * xj[s] for s in range(n)]
    return n, x, xx


def _compute_report_from_desk_losses(
    n_cur, n_str, active_desks,
    cur_full_desk, cur_red_desk, str_red_desk,
    confidence
):
    if not active_desks:
        return Report(0.0, 0.0, 0.0, 0.0, {})

    desks_sorted = sorted(active_desks)

    def agg_window(n_scen, desk_map):
        es_by_h = {}
        sq_terms = []
        prev_h = 0
        for h in HORIZONS:
            d_losses = desk_map[h]
            port_losses = [
                math.fsum(d_losses[d][s] for d in desks_sorted)
                for s in range(n_scen)
            ]
            es_h, _, _ = _tail_weights(port_losses, confidence)
            es_by_h[h] = es_h
            pos_es = max(es_h, 0.0)
            sq_terms.append(((h - prev_h) / 10.0) * (pos_es * pos_es))
            prev_h = h
        liq_es = math.sqrt(math.fsum(sq_terms))
        return liq_es, es_by_h

    cf, cf_es_by_h = agg_window(n_cur, cur_full_desk)
    cr, _ = agg_window(n_cur, cur_red_desk)
    sr, _ = agg_window(n_str, str_red_desk)

    if cr <= 1e-12:
        if sr <= 1e-12:
            multiplier = 1.0
        else:
            raise ValueError("Stressed reduced risk is positive while current reduced risk is zero")
    else:
        multiplier = max(1.0, sr / cr)

    stressed_metric = cf * multiplier

    if cf <= 0.0:
        contributions = {d: 0.0 for d in desks_sorted}
    else:
        raw_contrib = {d: [] for d in desks_sorted}
        prev_h = 0
        for h in HORIZONS:
            weight_h = (h - prev_h) / 10.0
            prev_h = h
            es_h = cf_es_by_h[h]
            if es_h <= 0.0:
                continue
            d_losses = cur_full_desk[h]
            port_losses = [
                math.fsum(d_losses[d][s] for d in desks_sorted)
                for s in range(n_cur)
            ]
            _, weights, k = _tail_weights(port_losses, confidence)
            scale = multiplier * weight_h * es_h / cf
            for d in desks_sorted:
                dl = d_losses[d]
                desk_tail_mean = math.fsum(w * l for w, l in zip(weights, dl)) / k
                raw_contrib[d].append(scale * desk_tail_mean)
        contributions = {d: math.fsum(raw_contrib[d]) for d in desks_sorted}

    return Report(
        current_full=cf,
        current_reduced=cr,
        stressed_reduced=sr,
        stressed_metric=stressed_metric,
        desk_contributions=contributions,
    )


def batch_report(tape, trades, confidence=0.975):
    """Revalue the complete book from source inputs."""
    _validate_confidence(confidence)
    horizons, reduced, current, stressed = _validate_tape(tape)
    width = len(horizons)
    masks = _horizon_masks(horizons, reduced)

    seen_ids = set()
    active_desks = set()
    desk_delta = defaultdict(lambda: defaultdict(float))
    desk_gamma = defaultdict(lambda: defaultdict(float))

    for trade in trades:
        clean_delta, clean_gamma = _validate_trade(trade, width)
        if trade.trade_id in seen_ids:
            raise ValueError(f"Duplicate trade_id: {trade.trade_id}")
        seen_ids.add(trade.trade_id)
        active_desks.add(trade.desk)
        dd = desk_delta[trade.desk]
        dg = desk_gamma[trade.desk]
        for i, c in clean_delta:
            dd[i] += c
        for i, j, c in clean_gamma:
            dg[(i, j)] += c

    if not active_desks:
        return Report(0.0, 0.0, 0.0, 0.0, {})

    n_cur, cur_x, cur_xx = _window_basis(current, width)
    n_str, str_x, str_xx = _window_basis(stressed, width)

    def eval_window(n_scen, x_vec, xx_vec, use_reduced):
        result = {}
        for h in HORIZONS:
            mask = masks[h][1 if use_reduced else 0]
            result[h] = {}
            for d in active_desks:
                if not mask:
                    result[h][d] = [0.0] * n_scen
                    continue
                dd = desk_delta[d]
                dg = desk_gamma[d]
                active_d = [(i, c) for i, c in dd.items() if i in mask and c != 0.0]
                active_g = [((i, j), c) for (i, j), c in dg.items() if i in mask and j in mask and c != 0.0]
                if not active_d and not active_g:
                    result[h][d] = [0.0] * n_scen
                    continue
                losses = [0.0] * n_scen
                for i, c in active_d:
                    xi = x_vec[i]
                    for s in range(n_scen):
                        losses[s] -= c * xi[s]
                for pair, c in active_g:
                    xx_ij = xx_vec[pair]
                    for s in range(n_scen):
                        losses[s] -= c * xx_ij[s]
                result[h][d] = losses
        return result

    cur_full_desk = eval_window(n_cur, cur_x, cur_xx, False)
    cur_red_desk = eval_window(n_cur, cur_x, cur_xx, True)
    str_red_desk = eval_window(n_str, str_x, str_xx, True)

    return _compute_report_from_desk_losses(
        n_cur, n_str, active_desks,
        cur_full_desk, cur_red_desk, str_red_desk,
        confidence,
    )


class Engine:
    """Incremental market-risk engine supporting atomic book amendments."""

    def __init__(self, tape, confidence=0.975):
        _validate_confidence(confidence)
        horizons, reduced, current, stressed = _validate_tape(tape)
        self._confidence = float(confidence)
        self._width = len(horizons)
        self._masks = _horizon_masks(horizons, reduced)
        self._n_cur, self._cur_x, self._cur_xx = _window_basis(current, self._width)
        self._n_str, self._str_x, self._str_xx = _window_basis(stressed, self._width)

        # Published state
        self._trades = {}  # trade_id -> (desk, clean_delta, clean_gamma)
        self._desk_trade_counts = defaultdict(int)
        self._desk_delta = defaultdict(lambda: defaultdict(float))
        self._desk_gamma = defaultdict(lambda: defaultdict(float))

        # Cached desk loss vectors per horizon: h -> desk -> list[float]
        self._cur_full_desk = {h: {} for h in HORIZONS}
        self._cur_red_desk = {h: {} for h in HORIZONS}
        self._str_red_desk = {h: {} for h in HORIZONS}

        self._cached_report = Report(0.0, 0.0, 0.0, 0.0, {})
        self._dirty_desks = set()

    def _recompute_desk_losses(self, desk):
        dd = self._desk_delta[desk]
        dg = self._desk_gamma[desk]
        for h in HORIZONS:
            full_mask, red_mask = self._masks[h]

            # Current Full
            if not full_mask:
                self._cur_full_desk[h][desk] = [0.0] * self._n_cur
            else:
                losses = [0.0] * self._n_cur
                for i, c in dd.items():
                    if c != 0.0 and i in full_mask:
                        xi = self._cur_x[i]
                        for s in range(self._n_cur):
                            losses[s] -= c * xi[s]
                for pair, c in dg.items():
                    if c != 0.0 and pair[0] in full_mask and pair[1] in full_mask:
                        xx_ij = self._cur_xx[pair]
                        for s in range(self._n_cur):
                            losses[s] -= c * xx_ij[s]
                self._cur_full_desk[h][desk] = losses

            # Current Reduced & Stressed Reduced
            if not red_mask:
                self._cur_red_desk[h][desk] = [0.0] * self._n_cur
                self._str_red_desk[h][desk] = [0.0] * self._n_str
            else:
                c_losses = [0.0] * self._n_cur
                s_losses = [0.0] * self._n_str
                for i, c in dd.items():
                    if c != 0.0 and i in red_mask:
                        c_xi = self._cur_x[i]
                        for s in range(self._n_cur):
                            c_losses[s] -= c * c_xi[s]
                        s_xi = self._str_x[i]
                        for s in range(self._n_str):
                            s_losses[s] -= c * s_xi[s]
                for pair, c in dg.items():
                    if c != 0.0 and pair[0] in red_mask and pair[1] in red_mask:
                        c_xx = self._cur_xx[pair]
                        for s in range(self._n_cur):
                            c_losses[s] -= c * c_xx[s]
                        s_xx = self._str_xx[pair]
                        for s in range(self._n_str):
                            s_losses[s] -= c * s_xx[s]
                self._cur_red_desk[h][desk] = c_losses
                self._str_red_desk[h][desk] = s_losses

    def apply(self, upserts=(), removes=()):
        """Validate and publish a single atomic amendment batch."""
        upsert_list = list(upserts)
        remove_list = list(removes)

        upsert_ids = set()
        parsed_upserts = []
        for trade in upsert_list:
            clean_delta, clean_gamma = _validate_trade(trade, self._width)
            if trade.trade_id in upsert_ids:
                raise ValueError(f"Duplicate trade_id in upserts: {trade.trade_id}")
            upsert_ids.add(trade.trade_id)
            parsed_upserts.append((trade.trade_id, trade.desk, clean_delta, clean_gamma))

        remove_ids = set()
        for tid in remove_list:
            if not isinstance(tid, str) or not tid.strip():
                raise ValueError("Removal trade_id must be a nonempty string")
            if tid in remove_ids:
                raise ValueError(f"Duplicate trade_id in removes: {tid}")
            if tid in upsert_ids:
                raise ValueError(f"trade_id present in both upserts and removes: {tid}")
            if tid not in self._trades:
                raise ValueError(f"Unknown trade_id in removes: {tid}")
            remove_ids.add(tid)

        if not parsed_upserts and not remove_ids:
            return

        # All validations passed; mutate state atomically
        touched_desks = set()

        def subtract_trade(tid):
            old_desk, old_delta, old_gamma = self._trades.pop(tid)
            touched_desks.add(old_desk)
            self._desk_trade_counts[old_desk] -= 1
            dd = self._desk_delta[old_desk]
            dg = self._desk_gamma[old_desk]
            for i, c in old_delta:
                dd[i] -= c
                if dd[i] == 0.0:
                    del dd[i]
            for i, j, c in old_gamma:
                dg[(i, j)] -= c
                if dg[(i, j)] == 0.0:
                    del dg[(i, j)]

        for tid in remove_ids:
            subtract_trade(tid)

        for tid, desk, clean_delta, clean_gamma in parsed_upserts:
            if tid in self._trades:
                subtract_trade(tid)
            self._trades[tid] = (desk, clean_delta, clean_gamma)
            touched_desks.add(desk)
            self._desk_trade_counts[desk] += 1
            dd = self._desk_delta[desk]
            dg = self._desk_gamma[desk]
            for i, c in clean_delta:
                dd[i] += c
            for i, j, c in clean_gamma:
                dg[(i, j)] += c

        for desk in touched_desks:
            if self._desk_trade_counts[desk] == 0:
                del self._desk_trade_counts[desk]
                self._desk_delta.pop(desk, None)
                self._desk_gamma.pop(desk, None)
                for h in HORIZONS:
                    self._cur_full_desk[h].pop(desk, None)
                    self._cur_red_desk[h].pop(desk, None)
                    self._str_red_desk[h].pop(desk, None)
                self._dirty_desks.discard(desk)
            else:
                self._dirty_desks.add(desk)

        self._cached_report = None

    def report(self):
        """Return a detached risk snapshot."""
        if self._dirty_desks:
            for desk in self._dirty_desks:
                if self._desk_trade_counts.get(desk, 0) > 0:
                    self._recompute_desk_losses(desk)
            self._dirty_desks.clear()

        if self._cached_report is None:
            active_desks = set(self._desk_trade_counts.keys())
            self._cached_report = _compute_report_from_desk_losses(
                self._n_cur, self._n_str, active_desks,
                self._cur_full_desk, self._cur_red_desk, self._str_red_desk,
                self._confidence,
            )

        rep = self._cached_report
        return Report(
            current_full=rep.current_full,
            current_reduced=rep.current_reduced,
            stressed_reduced=rep.stressed_reduced,
            stressed_metric=rep.stressed_metric,
            desk_contributions=dict(rep.desk_contributions),
        )
