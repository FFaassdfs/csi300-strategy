# -*- coding: utf-8 -*-
"""
置信度提前出场实验 (2026-12-08) — 只读 trading_history.duckdb, 不写库
问题: 持仓品种置信度衰减(分数<阈值连续K日)就提前卖出, 是否优于现行"信号消失才卖"?
背景: E2 已验证置信度分桶与未来收益无单调关系(§11.3 #9, 仅用于买入节奏);
      本实验验证"置信度出场"作为额外出场条件的效果 (用户提议, 数据说话)
变体: 阈值(40/45/50/55) × 连续天数(1/2) — 置信出场=额外出场(提前于信号消失), T+1开盘执行
口径: R0轮动 + 2日确认 + 波动刹车 | 单边10bp | 与现行基准唯一差异=置信出场
用法: python validate_conf_exit.py
"""
import os
import sys
import datetime as _dt

import numpy as np
import pandas as pd
import duckdb

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
import validate_tier1 as T
import validate_friction as V
from config import ASSETS, ORDER
from signal_core import compute_confidence

COST = 0.001


def simulate_confexit(inds, i0, i1, cost=COST, brake=True, conf_exit=None):
    """R0 引擎 (与 validate_friction 同口径) + 可选置信度出场: 持仓品种置信度<threshold
    连续K日 → 提前离场 (信号消失出场不变, 置信出场是额外条件)"""
    A = {cd: {k: inds[cd][k].tolist() for k in ('open', 'close', 'ma', 'vol', 'adx', 'signal')}
         for cd in ORDER}
    O = {cd: A[cd]['open'] for cd in ORDER}
    C = {cd: A[cd]['close'] for cd in ORDER}
    MA = {cd: A[cd]['ma'] for cd in ORDER}
    VOL = {cd: A[cd]['vol'] for cd in ORDER}
    ADX = {cd: A[cd]['adx'] for cd in ORDER}
    SIG = {cd: A[cd]['signal'] for cd in ORDER}

    n = i1 - i0
    equity = np.ones(n + 1)
    eq = 1.0
    w_cur = {cd: 0.0 for cd in ORDER}
    w_tgt = {cd: 0.0 for cd in ORDER}
    held = None
    low_cnt = 0          # 持仓品种置信度<阈值的连续天数
    trades = 0
    conf_exits = 0       # 置信出场次数统计

    for k in range(n):
        t = i0 + k
        if k > 0:
            exec_w = dict(w_tgt)
            for cd in ORDER:
                wo, wn = w_cur[cd], w_tgt[cd]
                if abs(wo - wn) < 1e-9:
                    continue
                trades += 1
                eq *= (1 - cost * abs(wo - wn))
            day_ret = 0.0
            for cd in ORDER:
                wo, wn = w_cur[cd], exec_w[cd]
                keep = min(wo, wn); sell = max(0.0, wo - wn); buy = max(0.0, wn - wo)
                if keep > 1e-9:
                    day_ret += keep * (C[cd][t] / C[cd][t - 1] - 1)
                if sell > 1e-9:
                    day_ret += sell * (O[cd][t] / C[cd][t - 1] - 1)
                if buy > 1e-9:
                    day_ret += buy * (C[cd][t] / O[cd][t] - 1)
            cash_w = 1.0 - sum(exec_w.values())
            if cash_w > 1e-9:
                day_ret += cash_w * T.BOND_DAILY
            eq *= (1 + day_ret)
            w_cur = exec_w
            equity[k + 1] = eq
            held = next((cd for cd in ORDER if w_cur[cd] > 1e-9), None)
            if held is None:
                low_cnt = 0

        # ---- 收盘决策 ----
        cands = [cd for cd in ORDER if t > 0 and SIG[cd][t] == 1 and SIG[cd][t - 1] == 1]
        nw = {cd: 0.0 for cd in ORDER}
        pick = max(cands, key=lambda cd: ADX[cd][t]) if cands else None
        if held is not None:
            vt, at = ASSETS[held]['vol_th'], ASSETS[held]['adx_th']
            sig_ok = (C[held][t] >= MA[held][t]) and (VOL[held][t] < vt or ADX[held][t] > at)
            if not sig_ok:
                pick = None
                low_cnt = 0
            elif conf_exit is not None:
                th, K = conf_exit
                info = ASSETS[held]
                score, _, _ = compute_confidence(C[held][t], MA[held][t], ADX[held][t], VOL[held][t], info)
                if score < th:
                    low_cnt += 1
                    if low_cnt >= K:
                        pick = None      # 置信度衰减 → 提前离场
                        conf_exits += 1
                else:
                    low_cnt = 0
        if pick is not None:
            nw[pick] = V.BRAKE_W if (brake and VOL[pick][t] > V.BRAKE_TH) else 1.0
        w_tgt = nw
    return equity, trades, conf_exits


def main():
    conn = duckdb.connect(V.HISTORY_DB, read_only=True)
    inds, dates = V.load_aligned(conn)
    conn.close()
    i0 = int(np.searchsorted(pd.DatetimeIndex(dates).values, np.datetime64(V.START)))
    i1 = len(dates)

    print('=' * 104)
    print('  置信度提前出场实验 — 软条件(分数衰减) vs 硬条件(信号消失, 现行)')
    print('=' * 104)
    print(f"期间: {dates[i0].date()} ~ {dates[i1-1].date()} ({i1-i0} 个交易日) | 单边10bp | 2日确认+波动刹车")
    print('置信出场定义: 持仓品种置信分 < 阈值 连续K日 → 次日开盘卖出 (信号消失出场不变)\n')

    eq0, tr0, _ = simulate_confexit(inds, i0, i1, conf_exit=None)
    p0 = T.perf(eq0, i1 - i0)
    print(f"基准(现行, 信号消失才卖): {T.fmt_perf(p0)}  调仓{tr0}次\n")

    rows = []
    for th in (55, 50, 45, 40):
        for K in (1, 2):
            eq, tr, ce = simulate_confexit(inds, i0, i1, conf_exit=(th, K))
            p = T.perf(eq, i1 - i0)
            rows.append((th, K, p, tr, ce))
            print(f"阈值<{th} 连续{K}日: {T.fmt_perf(p)}  调仓{tr}次  其中置信出场{ce}次")

    d_pp = [(r[0], r[1], (r[2][0] - p0[0]) * 100) for r in rows]
    best = max(d_pp, key=lambda x: x[2])
    print(f"\n最接近基准的变体: 阈值{best[0]}/K={best[1]} 差 {best[2]:+.1f}pp | "
          f"全部变体年化差范围 [{min(x[2] for x in d_pp):+.1f}, {max(x[2] for x in d_pp):+.1f}]pp")

    out = os.path.join(PROJECT_ROOT, 'reports',
                       f"conf_exit_validation_{_dt.datetime.now().strftime('%Y%m%d')}.md")
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# 置信度提前出场实验 (validate_conf_exit.py)\n\n')
        f.write(f'- 基准(现行): {T.fmt_perf(p0)} / {tr0}笔\n')
        for th, K, p, tr, ce in rows:
            f.write(f'- 阈值<{th} 连续{K}日: {T.fmt_perf(p)} / {tr}笔 (置信出场{ce}次)\n')
    print(f'\n已保存: {out}')


if __name__ == '__main__':
    main()
