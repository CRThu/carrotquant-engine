"""
Numba O(M) 单趟 FIFO 现货多头成交配对内核 (cq.engine.metrics.fifo)
"""

from typing import Tuple
from numba import njit
import numpy as np


@njit(nogil=True, cache=True)
def fifo_trade_stats_jit(
    trade_steps: np.ndarray,
    sym_idx: np.ndarray,
    side: np.ndarray,
    shares: np.ndarray,
    price: np.ndarray,
    fee: np.ndarray,
    n_symbols: int,
) -> Tuple[
    int,
    int,
    int,
    int,
    float,
    float,
    int,
    int,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    O(M) 单趟 Numba FIFO 现货多头成交配对内核（零动态内存分配）。

    每次平仓 leg 核销一个或多个开仓批次，产出 1 条 round-trip 记录（严格满足
    `rt_*.size == n_closed`），同时双边扣减按股数分摊的开平仓手续费。
    """
    m = sym_idx.size
    if m == 0 or n_symbols <= 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        return (
            0,
            0,
            0,
            0,
            0.0,
            0.0,
            0,
            0,
            0.0,
            empty_i32,
            empty_i64,
            empty_i64,
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
            empty_f64,
        )

    head = np.full(n_symbols, -1, dtype=np.int64)
    tail = np.full(n_symbols, -1, dtype=np.int64)
    next_slot = np.empty(m, dtype=np.int64)
    lot_step = np.empty(m, dtype=np.int64)
    lot_rem = np.empty(m, dtype=np.float64)
    lot_price = np.empty(m, dtype=np.float64)
    lot_fee_ps = np.empty(m, dtype=np.float64)
    alloc_ptr = 0

    rt_sym = np.empty(m, dtype=np.int32)
    rt_entry_step = np.empty(m, dtype=np.int64)
    rt_exit_step = np.empty(m, dtype=np.int64)
    rt_shares = np.empty(m, dtype=np.float64)
    rt_entry_price = np.empty(m, dtype=np.float64)
    rt_exit_price = np.empty(m, dtype=np.float64)
    rt_fee = np.empty(m, dtype=np.float64)
    rt_pnl = np.empty(m, dtype=np.float64)
    rt_ret = np.empty(m, dtype=np.float64)

    n_closed = 0
    n_wins = 0
    n_losses = 0
    n_breakeven = 0
    gross_profit = 0.0
    gross_loss = 0.0
    cur_consec_wins = 0
    max_consec_wins = 0
    cur_consec_losses = 0
    max_consec_losses = 0
    total_realized_pnl = 0.0

    for k in range(m):
        s = sym_idx[k]
        if s < 0 or s >= n_symbols:
            continue
        sh = shares[k]
        px = price[k]
        fe = fee[k]
        if sh <= 0.0 or not np.isfinite(sh):
            continue

        if side[k] == 1:
            slot = alloc_ptr
            alloc_ptr += 1
            lot_step[slot] = trade_steps[k]
            lot_rem[slot] = sh
            lot_price[slot] = px
            lot_fee_ps[slot] = fe / sh
            next_slot[slot] = -1
            if tail[s] == -1:
                head[s] = slot
                tail[s] = slot
            else:
                next_slot[tail[s]] = slot
                tail[s] = slot
        elif side[k] == -1:
            rem_sell = sh
            exit_fee_ps = fe / sh
            leg_pnl = 0.0
            matched_shares = 0.0
            weighted_step_sum = 0.0
            weighted_entry_notional = 0.0
            entry_fee_alloc = 0.0
            exit_fee_alloc = 0.0

            while rem_sell > 1e-12 and head[s] != -1:
                h = head[s]
                avail = lot_rem[h]
                matched = rem_sell if rem_sell < avail else avail
                matched_shares += matched
                weighted_step_sum += matched * float(lot_step[h])
                weighted_entry_notional += matched * lot_price[h]
                entry_fee_alloc += matched * lot_fee_ps[h]
                exit_fee_alloc += matched * exit_fee_ps
                leg_pnl += matched * (px - lot_price[h] - lot_fee_ps[h] - exit_fee_ps)
                rem_sell -= matched
                avail -= matched
                if avail <= 1e-12:
                    head[s] = next_slot[h]
                    if head[s] == -1:
                        tail[s] = -1
                else:
                    lot_rem[h] = avail

            if matched_shares > 0.0:
                avg_entry_step = int(np.rint(weighted_step_sum / matched_shares))
                avg_entry_price = weighted_entry_notional / matched_shares
                entry_cost = weighted_entry_notional + entry_fee_alloc
                ret_pct = leg_pnl / entry_cost if entry_cost > 1e-12 else 0.0

                rt_sym[n_closed] = s
                rt_entry_step[n_closed] = avg_entry_step
                rt_exit_step[n_closed] = trade_steps[k]
                rt_shares[n_closed] = matched_shares
                rt_entry_price[n_closed] = avg_entry_price
                rt_exit_price[n_closed] = px
                rt_fee[n_closed] = entry_fee_alloc + exit_fee_alloc
                rt_pnl[n_closed] = leg_pnl
                rt_ret[n_closed] = ret_pct
                n_closed += 1

                total_realized_pnl += leg_pnl
                if leg_pnl > 0.0:
                    n_wins += 1
                    gross_profit += leg_pnl
                    cur_consec_wins += 1
                    if cur_consec_wins > max_consec_wins:
                        max_consec_wins = cur_consec_wins
                    cur_consec_losses = 0
                elif leg_pnl < 0.0:
                    n_losses += 1
                    gross_loss += -leg_pnl
                    cur_consec_losses += 1
                    if cur_consec_losses > max_consec_losses:
                        max_consec_losses = cur_consec_losses
                    cur_consec_wins = 0
                else:
                    n_breakeven += 1
                    cur_consec_wins = 0
                    cur_consec_losses = 0

    return (
        n_closed,
        n_wins,
        n_losses,
        n_breakeven,
        gross_profit,
        gross_loss,
        max_consec_wins,
        max_consec_losses,
        total_realized_pnl,
        rt_sym[:n_closed],
        rt_entry_step[:n_closed],
        rt_exit_step[:n_closed],
        rt_shares[:n_closed],
        rt_entry_price[:n_closed],
        rt_exit_price[:n_closed],
        rt_fee[:n_closed],
        rt_pnl[:n_closed],
        rt_ret[:n_closed],
    )
