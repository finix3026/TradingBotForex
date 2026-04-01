"""
Parameter sweep utility to find good combinations of MAX_SL_PIPS and VOLATILITY_FILTER_MULTIPLIER.
Saves CSV results and a simple heatmap for total P&L.
"""
import csv
import os
import itertools
import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime

from config import BACKTEST_START_DATE, BACKTEST_END_DATE, VOLATILITY_FILTER_MULTIPLIER, MAX_SL_PIPS
from data.data_fetcher import fetch_historical_data
from backtesting.backtest_engine import BacktestEngine


def run_sweep(sl_values, vol_multipliers, out_csv='param_sweep_results.csv', use_ml=False):
    df = fetch_historical_data(BACKTEST_START_DATE, BACKTEST_END_DATE)
    if df is None or df.empty:
        raise RuntimeError('No historical data available for sweep')

    # Engineer features required by backtest (RSI etc.)
    from features.feature_engineer import feature_engineer
    df_feat = feature_engineer.engineer_features(df.copy())
    if df_feat is None or df_feat.empty:
        raise RuntimeError('Feature engineering failed for sweep data')
    df = df_feat

    results = []
    for sl, vm in itertools.product(sl_values, vol_multipliers):
        # apply temporary config
        import config
        config.MAX_SL_PIPS = sl
        config.VOLATILITY_FILTER_MULTIPLIER = vm

        engine = BacktestEngine(initial_balance=10000)
        perf = engine.run_backtest(df, model=None, use_ml_predictions=use_ml)
        if perf is None:
            perf = {}
        results.append({
            'max_sl_pips': sl,
            'volatility_multiplier': vm,
            'total_trades': perf.get('total_trades', 0),
            'total_pnl': perf.get('total_pnl', 0.0),
            'win_rate': perf.get('win_rate', 0.0),
            'final_balance': perf.get('final_balance', engine.balance)
        })
        print(f"Sweep: SL={sl}, VM={vm} => trades={results[-1]['total_trades']}, pnl={results[-1]['total_pnl']}")

    df_res = pd.DataFrame(results)
    df_res.to_csv(out_csv, index=False)
    print(f"Saved sweep results to {out_csv}")

    # Plot heatmap for total_pnl
    pivot = df_res.pivot(index='max_sl_pips', columns='volatility_multiplier', values='total_pnl')
    plt.figure(figsize=(8,6))
    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn')
    plt.title('Parameter Sweep: Total P&L')
    plt.tight_layout()
    out_fig = os.path.splitext(out_csv)[0] + '_heatmap.png'
    plt.savefig(out_fig)
    print(f"Saved heatmap to {out_fig}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sl', nargs='+', type=float, default=[25, 50, 100], help='List of MAX_SL_PIPS to try')
    parser.add_argument('--vm', nargs='+', type=float, default=[1.5, 2.0, 3.0], help='List of volatility multipliers')
    parser.add_argument('--out', type=str, default='param_sweep_results.csv')
    parser.add_argument('--ml', action='store_true', help='Use ML predictions (slower)')
    args = parser.parse_args()
    run_sweep(args.sl, args.vm, out_csv=args.out, use_ml=args.ml)
