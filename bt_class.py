import MetaTrader5 as mt5
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
from typing import Dict, Any, Tuple, List
from datetime import datetime

## ================================ CONSTANTS & Strategy Parameters ================================================ ##
## ================================================ ##
# Constants
SYMBOL = 'XAUUSD'
TIMEFRAME = mt5.TIMEFRAME_M5
VOLUME = 10.00
MAGIC = 234000
DEVIATION = 20


# Strategy parameters
# H = 8 # 20
# ALPHA = 8.0 ## 35
# X_0 = 25 ## 55
# ATR_LENGTH = 86
# NEAR_FACTOR = 0.8
# FAR_FACTOR = 7.0
TAKE_PROFIT_PERCENT = 0.0085
STOP_LOSS_PERCENT = 0.0035
TRAIL_STOP_ON = True
STOP_TICK_PCT = 0.02
OFFSET_TICK_PCT = 0.01



## ================================ BACK_TEST CLASS ================================================ ##
## ================================================ ##


class Back_Test:
    def __init__(self, 
                 data: pl.DataFrame, 
                 initial_balance: int, 
                 fee_pct: float, 
                 latency_factor: float, 
                 stop_loss: float, 
                 take_profit: float,
                 H: int = 20,
                 ALPHA: float = 35.0,
                 X_0: int = 55,
                 ATR_LENGTH: int = 86,
                 NEAR_FACTOR: float = 0.8,
                 FAR_FACTOR: float = 7.0
                ):
        self.data = data
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.positions = []
        self.trades = []
        self.H = H
        self.ALPHA = ALPHA
        self.x_0 = X_0
        self.ATR_LENGTH = ATR_LENGTH
        self.NEAR_FACTOR = NEAR_FACTOR
        self.FAR_FACTOR = FAR_FACTOR

        
        # Create column index mapping for Polars DataFrame
        self.colIdx = {}
        required_columns = [
            'open', 'high', 'low', 'close', 'tick_volume', 'spread',
            'Date_Time'
        ]
        
        # Create column index mapping
        for i, col in enumerate(self.data.columns):
            self.colIdx[col] = i
            
        # Verify all required columns are present
        missing_columns = [col for col in required_columns if col not in self.colIdx]
        if missing_columns:
            print(f"Warning: The following required columns are missing: {missing_columns}")
        
        self.fee = fee_pct
        self.latency_factor = latency_factor
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        
    def run_backtest(self):
        for i in tqdm(range(len(self.data))):
            self.check_exit_conditions(i)
            self.update_trailing_stop(i)
            self.check_entry_conditions(i)

    def check_entry_conditions(self, i):
        current = self.data.row(i)
        if i == 0:
            previous = current
        else:
            previous = self.data.row(i-1)
        
        # ==================== HAMMER & STAR PATTERN ==================== #
        hammer_long = (
            current[self.colIdx['close']] > current[self.colIdx['open']] and
            current[self.colIdx['low']] <= current[self.colIdx['lower_avg']] and
            current[self.colIdx['tick_volume']] < 3800 and
            current[self.colIdx['low']] < previous[self.colIdx['low']] and
            current[self.colIdx['high']] < current[self.colIdx['lower_near']] and
            abs(current[self.colIdx['close']] - current[self.colIdx['open']]) <= 8 and
            abs(current[self.colIdx['close']] - current[self.colIdx['open']]) >= 1 and
            current[self.colIdx['low']] - current[self.colIdx['high']] <= current[self.colIdx['lower_avg']]
        )

        star_short = (
            current[self.colIdx['high']] > current[self.colIdx['upper_avg']] and
            current[self.colIdx['tick_volume']] < 3800 and
            current[self.colIdx['high']] > previous[self.colIdx['high']] and
            current[self.colIdx['low'] ]> current[self.colIdx['upper_near']] and
            abs(current[self.colIdx['close']] - current[self.colIdx['open']]) <= 8 and
            abs(current[self.colIdx['close']] - current[self.colIdx['open']]) >= 1 and
            current[self.colIdx['height_avg_bar']] > 10.5 and
            current[self.colIdx['high']] - current[self.colIdx['low'] ]>= current[self.colIdx['upper_avg']]
        )

        # ==================== OUTSIDE CANDLES PATTERN ==================== #
        outside_candles_short = (
            current[self.colIdx['high']] > current[self.colIdx['upper_avg']] and
            current[self.colIdx['open']] > current[self.colIdx['upper_avg']] and
            current[self.colIdx['close']] < current[self.colIdx['upper_avg']] and
            current[self.colIdx['close']] > current[self.colIdx['upper_near']] and
            previous[self.colIdx['tick_volume']] < 3500 and
            not (current[self.colIdx['close']] < current[self.colIdx['open']] and current[self.colIdx['open']] - current[self.colIdx['low']] > current[self.colIdx['high']] - current[self.colIdx['close']]) and
            (current[self.colIdx['close']] - current[self.colIdx['open']]) > -35 and
            current[self.colIdx['obv_distance']] < 81.5
        )

        outside_candles_long = (
            current[self.colIdx['close']] > current[self.colIdx['open']] and
            current[self.colIdx['low']] < current[self.colIdx['lower_avg']] and
            current[self.colIdx['close']] > current[self.colIdx['lower_avg']] and
            current[self.colIdx['open']] < current[self.colIdx['lower_avg']] and
            previous[self.colIdx['tick_volume']] < 3400
        )


        # ==================== BANDS PATTERN ==================== #
        bands_long = (
            previous[self.colIdx['close']] < previous[self.colIdx['open']] and
            previous[self.colIdx['close']] < previous[self.colIdx['lower_avg']] and
            previous[self.colIdx['open']] * 1.0002 > previous[self.colIdx['lower_avg']] and
            current[self.colIdx['close']] > current[self.colIdx['open']] and
            current[self.colIdx['open']] < current[self.colIdx['lower_avg']] and
            current[self.colIdx['close']] * 1.0006 > current[self.colIdx['lower_avg']] and
            current[self.colIdx['close']] < current[self.colIdx['upper_avg']] and
            (current[self.colIdx['open']] - current[self.colIdx['low']]) > (current[self.colIdx['high']] - current[self.colIdx['close']])
        )
        
        bands_short = (
            previous[self.colIdx['close']] > previous[self.colIdx['open']] and
            previous[self.colIdx['close']] > previous[self.colIdx['upper_avg']] and
            previous[self.colIdx['open']] * 1.0002 < previous[self.colIdx['upper_avg']] and
            current[self.colIdx['close']] < current[self.colIdx['open']] and
            current[self.colIdx['open']] > current[self.colIdx['upper_avg']] and
            current[self.colIdx['close']] * 1.0006 < current[self.colIdx['upper_avg']] and
            current[self.colIdx['close']] > current[self.colIdx['lower_avg']] and
            (current[self.colIdx['close']] - current[self.colIdx['open']]) > -45 and
            current[self.colIdx['obv_distance']] < 91.5
        )
        
        # ==================== INSIDE CANDLES PATTERN ==================== #
        inside_candles_long = (
            current[self.colIdx['low']] > current[self.colIdx['lower_avg']] and
            current[self.colIdx['close']] < current[self.colIdx['lower_near']] and
            (current[self.colIdx['open']] - current[self.colIdx['low']]) > (current[self.colIdx['high']] - current[self.colIdx['close']]) and
            current[self.colIdx['close']] > current[self.colIdx['open']] and
            current[self.colIdx['high']] < current[self.colIdx['lower_near']] and
            (current[self.colIdx['close']] - current[self.colIdx['open']]) > -45 and
            current[self.colIdx['tick_volume']] > 300 and
            current[self.colIdx['obv_distance']] > -45
        )
        inside_candles_short = (
            current[self.colIdx['high']] <= current[self.colIdx['upper_avg']] and
            current[self.colIdx['tick_volume']] > 300 and
            current[self.colIdx['close']] > current[self.colIdx['lower_near']]
        )


        
        # Executions Directions ##
        
        if hammer_long and not self.positions:      ## Trades
            self.open_position("buy", i)
        
        if star_short and not self.positions:
            self.open_position("sell", i)
        
        if outside_candles_long and not self.positions:     ## Trades
            self.open_position("buy", i)
        
        if outside_candles_short and not self.positions: ## Trades
            self.open_position("sell", i)
        

        if inside_candles_long and not self.positions:  ## Trades
            self.open_position("buy", i)
        
        if inside_candles_short and not self.positions:
            self.open_position("sell", i)
        
        
        if bands_short and not self.positions:
            self.open_position("sell", i)

        elif bands_long and not self.positions:   ## Trades
            self.open_position("buy", i)
    
    
    def check_exit_conditions(self, i):
        if not self.positions:
            return

        current = self.data.row(i)
        position = self.positions[0]

        if position['type'] == 'buy':
            if current[self.colIdx['low']] <= position['sl'] or current[self.colIdx['high']] >= position['tp']:
                self.close_position(i)
        else:  # sell
            if current[self.colIdx['high']] >= position['sl'] or current[self.colIdx['low']] <= position['tp']:
                self.close_position(i)
        
        ## Implement trailing stop logic  ##
    
    def update_trailing_stop(self, i):
        
        
        if not self.positions:
            return
        
        current = self.data.row(i)
        current_price = current[self.colIdx["close"]]
        position = self.positions[0]
        
        
        if position["type"] == "buy":
            trail_stop = position["entry_price"] * (1 + STOP_TICK_PCT)
            trail_offset = current_price * (1 - OFFSET_TICK_PCT)
            
            if current_price > trail_stop and (position.get("trail_stop") is None or current_price > position["trail_stop"]):
                new_sl = max(trail_offset, position["sl"])
                if new_sl > position["sl"]:
                    position["sl"] = new_sl
                    position["trail_stop"] = trail_stop
                    
        else:  # sell
            trail_stop = position["entry_price"] * (1 - STOP_TICK_PCT)
            trail_offset = current_price * (1 + OFFSET_TICK_PCT)
            
            if current_price < trail_stop and (position.get("trail_stop") is None or current_price < position["trail_stop"]):
                new_sl = min(trail_offset, position["sl"])
                if new_sl < position["sl"]:
                    position["sl"] = new_sl
                    position["trail_stop"] = trail_stop
        
        
        
    ## ----------------- OPEN POSITIONS ----------------- ##
    ## ----------------- ## 
    def open_position(self, trade_type, i):
        current = self.data.row(i)
        atr = current[self.colIdx['ktr']]
        sl_distance = self.stop_loss * atr
        tp_distance = self.take_profit * sl_distance

        
        spread = self.get_spread(i)
        latency_adj = spread * self.latency_factor
        
        if trade_type == 'buy':
            entry_price = current[self.colIdx['close']] + latency_adj
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:  # sell
            entry_price = current[self.colIdx['close']] - latency_adj
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance

        fee = entry_price * VOLUME * self.fee
        self.balance -= fee
        
        
        position = {
            'type': trade_type,
            'entry_price': entry_price,
            'entry_time': self.data['Date_Time'][i],
            'sl': sl,
            'tp': tp,
            'volume': VOLUME,
            'trail_stop': None,
            "entry_fee": fee  
        }
        self.positions.append(position)
        
    ## ----------------- Calculate Latency based on Spread ----------------- ##
    ## ----------------- ## 
    def get_spread(self, i):
        return self.data.row(i)[self.colIdx['spread']]
    
    
    ## ----------------- CLOSE POSITIONS ----------------- ##
    ## ----------------- ## 
    def close_position(self, i):
        current = self.data.row(i)
        position = self.positions.pop()
        
        if position['type'] == 'buy':
            exit_price = min(current[self.colIdx['open']], position['tp'])
            profit = (exit_price - position['entry_price']) * position['volume']
        else:  # sell
            exit_price = max(current[self.colIdx['open']], position['tp'])
            profit = (position['entry_price'] - exit_price) * position['volume']

        exit_fee = exit_price * position["volume"] * self.fee
        total_profit = profit - position["entry_fee"] - exit_fee
        
        self.balance += total_profit

        trade = {
            'entry_time': position['entry_time'],
            'exit_time': self.data['Date_Time'][i],
            'type': position['type'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'profit': total_profit,
            'volume': position['volume'],
            "fees": position["entry_fee"] + exit_fee
        }
        self.trades.append(trade)

    ## ------------------------ RESULTS ----------------- ##
    ## ---------------------------------------------------------------------------------------------------------------------------- ##
    
    def get_results(self):
        trades_df = pl.DataFrame(self.trades)
        trades_df = trades_df.with_columns(pl.col('profit').cum_sum().alias('cumulative_profit'))
        trades_df = trades_df.with_columns((pl.col('cumulative_profit').cum_max() - pl.col('cumulative_profit')).alias('drawdown'))
        
        ## Calculate Market Returns
        market_returns = self.data.with_columns([
            pl.col("close").pct_change().alias("market_return"),
            pl.col("Date_Time").cast(pl.Datetime("us")).alias("Date_Time_us")
        ]).select(['Date_Time_us', 'market_return'])
        
        total_trades = len(trades_df)
        profitable_trades = trades_df.filter(pl.col('profit') > 0).height
        loss_making_trades = trades_df.filter(pl.col('profit') < 0).height
        win_rate = trades_df.filter(pl.col('profit') > 0).height / len(trades_df) * 100 if len(trades_df) > 0 else 0
        total_profit_pct = (trades_df["profit"].sum() / self.initial_balance) * 100 if self.initial_balance != 0 else 0
        max_drawdown = (trades_df['drawdown'].max() / self.initial_balance)
        avg_profit = trades_df.filter(pl.col('profit') > 0)['profit'].mean()
        avg_loss = trades_df.filter(pl.col('profit') < 0)['profit'].mean()
        rr_ratio = abs(avg_profit / avg_loss) if avg_loss != 0 else float('inf')
        expectancy = (avg_profit * (profitable_trades / total_trades)) + (avg_loss * (loss_making_trades / total_trades))
        avg_trade_duration = ((trades_df['exit_time'] - trades_df['entry_time']).mean()).total_seconds() / 60
        profit_factor = abs(trades_df.filter(pl.col('profit') > 0)['profit'].sum() / trades_df.filter(pl.col('profit') < 0)['profit'].sum()) if trades_df.filter(pl.col('profit') < 0)['profit'].sum() != 0 else float('inf')
        avg_drawdown = self.average_drawdown()
        avg_duration, max_duration, duration_distribution = self.drawdown_statistics()

        benchmark_rets = self.data.select(pl.col("close").pct_change().sum()).item()
        skewness, kurtosis = self.calculate_skewness_kurtosis()
        var = self.calculate_VAR(0.95)
        c_var = self.calculate_CVAR(0.95)
        omega = self.calculate_omega_ratio()
        sharpe_ratio = self.calculate_sharpe_ratio(trades_df)
        sortino_ratio = self.calculate_sortino_ratio(trades_df)
        calmar_ratio = self.calculate_calmar_ratio(trades_df)
        sterling_ratio = self.calculate_sterling_ratio(trades_df)
        treynor_ratio, beta, alpha = self.calculate_treynor_ratio(trades_df, market_returns)
        max_cons_wins, max_cons_loss = self.calculate_maxConWins_MaxConLoss(trades_df)
        
        results = {
            'total_trades': f"{total_trades}",
            'profitable_trades': f"{profitable_trades}",
            'losing_trades': f"{loss_making_trades}",
            'win_rate': f"{win_rate:.3f}%",
            'total_returns': f"{total_profit_pct:.2f}%",
            "Max_Cons_Wins": f"{max_cons_wins}",
            "Max_Cons_Loss": f"{max_cons_loss}",
            "---------------------------------": "",
            'max_drawdown': f"{max_drawdown:.3f}%",
            "Average_Drawdown": f"{avg_drawdown:.4%}",
            "Average_DD_Duration": f"{avg_duration:.3f} min",
            "Max_DD_Duration": f"{max_duration:.3f} min",
            "=================================": "",
            'sharpe_ratio': f"{sharpe_ratio:.3f}",
            'sortino_ratio': f"{sortino_ratio:.4f}",
            "Calmar_Ratio": f"{calmar_ratio:.4f}",
            "Sterling Ratio": f"{sterling_ratio:.4f}",
            "Treynor Ratio": f"{treynor_ratio:.4f}",
            'risk_reward_ratio': f"{rr_ratio:.2f}",
            "+++++++++++++++++++++++++++++++++": "",
            "Alpha": f"{alpha:.4f}",
            "Beta": f"{beta:.4f}",
            "+++++++++++++++++++++++++++++++++": "",
            'average_profit': f"{avg_profit:.2f}",
            'average_loss': f"{avg_loss:.2f}",
            'profit_factor': f"{profit_factor:.2f}",
            'expectancy': f"{expectancy:.2f}",
            'average_trade_duration': f"{avg_trade_duration:.2f}",
            "benchmark_Returns": f"{benchmark_rets:.2%}",
            "*********************************": "",
            "Skewness": f"{skewness:.2f}",
            "Kurtosis": f"{kurtosis:.2f}",
            "VaR": f"{var:.2%}",
            "CVaR": f"{c_var:.2%}",
            "Omega Ratio": f"{omega:.4f}",
        }
        return results

    ## ------------------------ METRIC FUNCTIONs ----------------- ##
    ## ---------------------------------------------------------------------------------------------------------------------------- ##
    def calculate_benchmark_return(self) -> pl.DataFrame:
        return self.data.select([
            pl.col("Date_Time"),
            pl.col("close").pct_change().alias("benchmark_rets")
        ]).filter(
            pl.col("benchmark_rets").is_not_null()
        )
        
    def calculate_maxConWins_MaxConLoss(self, trades_df: pl.DataFrame) -> tuple:
        """
        Calculate the maximum consecutive wins and maximum consecutive losses
        
        :param trades_df: The DataFrame containing the trades results
        :return: Tuple of (max_consecutive_wins, max_consecutive_losses)
        
        """
        trades_df = trades_df.with_columns([
            (pl.col("profit") > 0).cast(pl.Int8).alias("is_win")
        ])
        
        # Calculate the difference between consecutive wins
        trades_diffs = trades_df["is_win"].diff()
        
        change_point = trades_diffs.is_not_null() & (trades_diffs != 0)
        run_length = change_point.cum_sum()
        
        streaks = trades_df.with_columns([
            run_length.alias("run_group")]) \
                .group_by("run_group") \
                .agg([
                    pl.len().alias("streak_length"),
                    pl.first("is_win").alias("is_win_streak")
                ])
        
        max_win_streak = streaks.filter(pl.col("is_win_streak") == 1)["streak_length"].max()
        max_loss_streak = streaks.filter(pl.col("is_win_streak") == 0)["streak_length"].max()
        
        return max_win_streak, max_loss_streak
    ## -------------------------------------------------- STATS -------------------------------------------------------- ##

    def calculate_skewness_kurtosis(self) -> Tuple[float, float]:
        returns = self.calculate_benchmark_return()
        skewness = returns.select(pl.col("benchmark_rets").skew()).item()
        kurtosis = returns.select(pl.col("benchmark_rets").kurtosis()).item()
        return skewness, kurtosis
    
    def calculate_VAR(self, confidence_Lvl: float = 0.95) -> float:
        returns = self.calculate_benchmark_return()
        return returns.select(pl.col("benchmark_rets")).quantile(1 - confidence_Lvl).item()
    
    def calculate_CVAR(self, confidence_Lvl: float = 0.95) -> float:
        returns = self.calculate_benchmark_return()
        var = self.calculate_VAR(confidence_Lvl)
        return returns.filter(pl.col("benchmark_rets") <= var).select(pl.mean("benchmark_rets")).item()
    
    def calculate_omega_ratio(self, threshold: float = 0.0) -> float:
        returns = self.calculate_benchmark_return()
        gains = returns.filter(pl.col("benchmark_rets") > threshold)["benchmark_rets"]
        losses = abs(returns.filter(pl.col("benchmark_rets") <= threshold)["benchmark_rets"])
        return gains.sum() / losses.sum() #if losses != 0 else 0
        
    ## ----------------------------------------------- RATIOS ----------------------------------------------------------------------------- ##
    
    def calculate_sharpe_ratio(self, trades_df, risk_free_rate = 0):
        returns = trades_df['profit'] / self.initial_balance
        excess_returns = returns - risk_free_rate / 252  
        return (excess_returns.mean() / excess_returns.std()) * (252 ** 0.5) if excess_returns.std() != 0 else 0

    def calculate_sortino_ratio(self, trades_df, risk_free_rate = 0, target_return = 0):
        returns = trades_df['profit'] / self.initial_balance
        downside_returns = returns.filter(returns < target_return)
        excess_returns = returns - risk_free_rate / 252
        return (excess_returns.mean() / downside_returns.std()) * (252 ** 0.5) if downside_returns.std() != 0 else 0

    def calculate_calmar_ratio(self, trades_df, period = 252):
        max_drawdown = trades_df["drawdown"].max()
        total_returns = trades_df["profit"].sum() / self.initial_balance
        days = (trades_df["exit_time"].max() - trades_df["entry_time"].min()).days
        annual_return = (1 + total_returns) ** (period / days) - 1
        return annual_return / abs(max_drawdown) if max_drawdown != 0 else float('inf')
    
    def calculate_sterling_ratio(self, trades_df, period = 252, N = 5):
        drawdowns = trades_df["drawdown"].to_numpy()
        worst_drawdowns = np.sort(drawdowns[drawdowns != 0])[:N]
        avg_worst_drawdowns = np.mean(worst_drawdowns) if len(worst_drawdowns) > 0 else 0
        total_return = trades_df["profit"].sum() / self.initial_balance
        days = (trades_df["exit_time"].max() - trades_df["entry_time"].min()).days
        annual_return = (1 + total_return) ** (period / days) - 1
        return annual_return / abs(avg_worst_drawdowns) if avg_worst_drawdowns != 0 else float('inf')
    
    def calculate_treynor_ratio(self, trades_df, market_returns, risk_free_rate = 0, period = 252):
        aligned_data = trades_df.select(["exit_time", "profit"]).join(
            market_returns,
            left_on = "exit_time",
            right_on = "Date_Time_us",
            how = "inner"
        )
        
        if aligned_data.height == 0:
            return 0
        
        strategy_returns = aligned_data['profit'] / self.initial_balance
        market_returns = aligned_data['market_return']

        excess_strat_rets = strategy_returns - risk_free_rate / period
        excess_market_rets = market_returns - risk_free_rate / period
        beta = self.calculate_beta(strategy_returns, market_returns)
        alpha = excess_strat_rets.mean() - (beta * excess_market_rets.mean())
        
        try:
            annual_excess_rets = excess_strat_rets.mean() * period
            treynor_ratio = annual_excess_rets / beta if beta != 0 else float("inf")
            
            if abs(treynor_ratio) > 1e100:
                return float("inf") if treynor_ratio > 0 else float("-inf")
            
            return treynor_ratio, beta, alpha * period
        
        except Exception as e:
            print(f"Error calculating Treynor Ratio: {e}")
            return 0
    
    def calculate_beta(self, strategy_returns, market_returns):
        if len(strategy_returns) != len(market_returns):
            raise ValueError("Strategy returns and market returns must have the same length")

        df = pl.DataFrame({
            'strategy': strategy_returns,
            'market': market_returns
        })
        
        cov_matrix = df.select([
            pl.cov('strategy', 'market').alias('covariance'),
            pl.var('market').alias('market_variance')
        ])
        
        covariance = cov_matrix['covariance'][0]
        market_variance = cov_matrix['market_variance'][0]
        
        return covariance / market_variance if market_variance != 0 else 0
    
    # ----------------------------------------------- DRAWDOWNS ----------------------------------------------------------------------------- ##
        
    def calculate_drawdowns(self) -> pl.DataFrame:
        """Calculate drawdowns and their durations."""
        equity_curve = self.data.with_columns([
            (pl.col('close') * self.initial_balance).alias('equity')
        ])
        
        equity_curve = equity_curve.with_columns([
            pl.col('equity').cum_max().alias('peak'),
            ((pl.col('equity') - pl.col('equity').cum_max()) / pl.col('equity').cum_max()).alias('drawdown')
        ])

        # Calculate drawdown durations
        is_in_drawdown = equity_curve['drawdown'] < 0
        drawdown_start = is_in_drawdown & (is_in_drawdown.shift(1) == False)
        drawdown_end = (~is_in_drawdown) & (is_in_drawdown.shift(1) == True)

        starts = equity_curve.filter(drawdown_start)['Date_Time']
        ends = equity_curve.filter(drawdown_end)['Date_Time']

        if len(starts) > len(ends):
            ends = ends.append(equity_curve['Date_Time'].tail(1))

        durations = (ends - starts).dt.total_days()

        drawdowns_df = pl.DataFrame({
            'start': starts,
            'end': ends,
            'duration': durations,
            'drawdown': equity_curve.filter(drawdown_start)['drawdown']
        })

        return drawdowns_df
        
    def average_drawdown(self) -> float:
        """Calculate the average drawdown."""
        drawdowns = self.calculate_drawdowns()
        return drawdowns['drawdown'].mean()

    def drawdown_statistics(self) -> Tuple[float, float, List[float]]:
        """Calculate drawdown duration statistics."""
        drawdowns = self.calculate_drawdowns()
        avg_duration = drawdowns['duration'].mean()
        max_duration = drawdowns['duration'].max()
        duration_distribution = drawdowns['duration'].to_list()
        return avg_duration, max_duration, duration_distribution
    
    
    
    ## ------------------------ PLOTTING DATA ----------------- ##
    ## ---------------------------------------------------------------------------------------------------------------------------- ##
    def plot_results(self):
        trades_df = pl.DataFrame(self.trades)
        trades_df = trades_df.with_columns(pl.col('profit').cum_sum().alias('cumulative_profit'))
        
        plt.figure(figsize = (9, 3))
        plt.plot(trades_df['exit_time'], trades_df['cumulative_profit'])
        plt.title('Equity Curve')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Profit')
        plt.grid(True)
        plt.show()

        plt.figure(figsize = (6, 3))
        sns.histplot(trades_df['profit'].to_numpy(), kde=True)
        plt.title('Distribution of Trade Profits')
        plt.xlabel('Profit')
        plt.ylabel('Frequency')
        plt.show()
        
    def underwater_plot(self):
        """Generate an underwater plot."""
        equity_curve = self.data.with_columns([
            (pl.col('close') * self.initial_balance).alias('equity')
        ])
        
        equity_curve = equity_curve.with_columns([
            pl.col('equity').cum_max().alias('peak'),
            ((pl.col('equity') - pl.col('equity').cum_max()) / pl.col('equity').cum_max()).alias('drawdown')
        ])

        
        plt.figure(figsize=(6, 3))
        plt.plot(equity_curve['Date_Time'], equity_curve['drawdown'])
        plt.fill_between(equity_curve['Date_Time'], equity_curve['drawdown'], 0, color='red', alpha=0.3)
        plt.title('Underwater Plot')
        plt.xlabel('Date')
        plt.ylabel('Drawdown')
        plt.grid(True)
        plt.show()
    
