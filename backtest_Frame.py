import time

from venv import logger
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional
import os
from functools import reduce

# ------------------------------------------------------------------------------ #

def tickers_path(paths: list[str]):
    idx_tickers = []
    fx_tickers = []
    comm_tickers = []
    all_tickers = []
    
    for path in paths:
        # Ensure path ends with a slash
        path = path.rstrip("/") + "/"
        for arch in os.listdir(path):
            full_path = os.path.join(path, arch)
            all_tickers.append(arch)
            
            
            # Group by sector
            if "FX" in path:
                fx_tickers.append(arch)
            elif "Index" in path:
                idx_tickers.append(arch)
            else:
                comm_tickers.append(arch)
        
    return fx_tickers, idx_tickers, comm_tickers, all_tickers

# ------------------------------------------------------------------------------ #

def split_trading_data(data: pl.DataFrame, train_pct: float = 0.6, validation_pct: float = 0.2):
    
    if "DateOpen" in data.columns:
        data = data.with_columns([
            pl.col("DateOpen").str.strptime(pl.Datetime).alias("Date_Time")
        ])
    
    # Get unique years
    years = data["Date_Time"].dt.year().unique().sort()
    n_years = len(years)
    
    # Calculate year splits
    train_years = int(n_years * train_pct)
    validation_years = int(n_years * validation_pct)
    
    # Get the cutoff years
    train_cutoff = years[train_years]
    validation_cutoff = years[train_years + validation_years]
    
    # Split the data
    train_data = data.filter(pl.col("Date_Time").dt.year() < train_cutoff)
    validation_data = data.filter(
        (pl.col("Date_Time").dt.year() >= train_cutoff) & 
        (pl.col("Date_Time").dt.year() < validation_cutoff)
    )
    test_data = data.filter(pl.col("Date_Time").dt.year() >= validation_cutoff)
    
    # print(f"Train period: {train_data['Date_Time'].min()} to {train_data['Date_Time'].max()}")
    # print(f"Validation period: {validation_data['Date_Time'].min()} to {validation_data['Date_Time'].max()}")
    # print(f"Test period: {test_data['Date_Time'].min()} to {test_data['Date_Time'].max()}")
    
    return train_data, validation_data, test_data 

# ------------------------------------------------------------------------------ #

def create_market_data(tickers: List[str]) -> pl.DataFrame:
    
    dfs_list = []
    
    for ticker_file in tickers:
        # Extract ticker name from the full path (e.g., "FX/EURUSD.csv" -> "EURUSD")
        ticker_name = os.path.basename(ticker_file).replace(".csv", "")
        
        # Read data
        df = pl.read_csv(
            ticker_file,
            schema_overrides={"DateOpen": pl.Datetime}
        ).rename({"DateOpen": "Date_Time", "Close": f"{ticker_name}_Close"})
        
        dfs_list.append(df.select(["Date_Time", f"{ticker_name}_Close"]))
    
    # Merge and forward-fill Close prices
    merged_df = reduce(
        lambda df1, df2: df1.join(df2, on = "Date_Time", how = "full", coalesce = True),
        dfs_list
    ).sort("Date_Time").fill_null(strategy = "forward")
    
    # Recalculate returns and cumulative returns AFTER alignment
    for ticker_file in tickers:
        ticker_name = os.path.basename(ticker_file).replace(".csv", "")
        merged_df = merged_df.with_columns(
            pl.col(f"{ticker_name}_Close").pct_change().fill_null(0).alias(f"{ticker_name}_Returns")
        ).with_columns(
            (1 + pl.col(f"{ticker_name}_Returns")).cum_prod().alias(f"{ticker_name}_CumRets")
        )
    
    return merged_df

# ------------------------------------------------------------------------------ #

class BaseBackTest:
    def __init__(
        self,
        data: pl.DataFrame,
        initial_balance: float,
        fee_pct: float = 0.001,
        latency_factor: float = 1.0,
        stop_loss: float = 0.02,
        take_profit: float = 0.03,
        required_columns: List[str] = None
    ):
        self.data = data
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.positions = []
        self.trades = []
        self.strategy_positions = {}
        
        # Trading parameters
        self.fee = fee_pct
        self.latency_factor = latency_factor
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        
        self._last_sharpe_update = 0
        self._update_interval = 150 
        
            
        # Create column index mapping
        self.colIdx = {col: i for i, col in enumerate(self.data.columns)}
        
    def prepare_data(self) -> None:
        """
        Prepare data with indicators specific to the strategy.
        To be implemented by child classes.
        """
        raise NotImplementedError("prepare_data method must be implemented by child class")
        
    def check_entry_conditions(self, i: int) -> None:
        """
        Check entry conditions for the strategy.
        To be implemented by child classes.
        """
        raise NotImplementedError("check_entry_conditions method must be implemented by child class")
        
    def check_exit_conditions(self, i: int) -> None:
        """
        Check exit conditions for the strategy.
        To be implemented by child classes.
        """
        raise NotImplementedError("check_exit_conditions method must be implemented by child class")
    
    def update_trailing_stop(self, i: int) -> None:
        """
        Update trailing stop if implemented.
        Can be overridden by child classes.
        """
        pass
        
    def get_position_size(self, i: int) -> float:
        """
        Calculate position size. Can be overridden by child classes.
        """
        return 1.0  # Default to 1.0, override for custom position sizing
        
    def open_position(self, trade_type: str, i: int, asset_name: Optional[str] = None):
        """Open a new trading position with asset-specific price."""
        if len(self.positions) > self.top_n:
            return
            
        current = self.data.row(i)
        position_size = self.get_position_size(i, asset_name=asset_name)
        
        # Get correct price column
        price_col = f"{asset_name}_Close"
        if price_col not in self.colIdx:
            #print(f"Warning: No price column found for {asset_name}")
            return
            
        price = current[self.colIdx[price_col]]
        if not (price > 0 and np.isfinite(price)):
            #print(f"Warning: Invalid price for {asset_name}: {price}")
            return
        
        # Apply latency adjustment to entry price
        spread = current[self.colIdx.get('Spread', 0)] if 'Spread' in self.colIdx else 0
        latency_adj = spread * self.latency_factor
        
        if trade_type == 'buy':
            entry_price = price + latency_adj
            sl = entry_price * (1 - self.stop_loss)
            tp = entry_price * (1 + self.take_profit)
        else:  # sell
            entry_price = price - latency_adj
            sl = entry_price * (1 + self.stop_loss)
            tp = entry_price * (1 - self.take_profit)
        
        # Calculate and deduct fees
        fee = entry_price * position_size * self.fee
        self.balance -= fee
        
        position = {
            'type': trade_type,
            'entry_price': entry_price,
            'entry_time': current[self.colIdx['Date_Time']],
            'sl': sl,
            'tp': tp,
            'size': position_size,
            'entry_fee': fee,
            'asset': asset_name  # Store asset name in position
        }
        
        self.positions.append(position)
        #print(f"Opened {trade_type} position in {asset_name} at {entry_price:.2f}")

    def close_position(self, i: int, asset_name: Optional[str] = None):
        """Close an existing position with proper price lookup."""
        if not self.positions:
            return
        
        current = self.data.row(i)
        
        # Find the position to close
        position_idx = -1
        if asset_name:
            # Find position with matching asset
            for idx, pos in enumerate(self.positions):
                if pos.get('asset') == asset_name:
                    position_idx = idx
                    break
        else:
            # Close last position if no asset specified
            position_idx = -1
        
        if position_idx < 0 or position_idx >= len(self.positions):
            return
        
        position = self.positions.pop(position_idx)
        asset = position.get('asset')
        
        # Get proper exit price
        price_col = f"{asset}_Close" if asset else "Close"
        if price_col not in self.colIdx:
            #print(f"Warning: No price column found for {asset}")
            return
        
        price = current[self.colIdx[price_col]]
        if not (price > 0 and np.isfinite(price)):
            #print(f"Warning: Invalid exit price for {asset}: {price}")
            return
        
        # Calculate exit price and profit
        if position['type'] == 'buy':
            exit_price = min(price, position['tp'])
            profit = (exit_price - position['entry_price']) * position['size']
        else:  # sell
            exit_price = max(price, position['tp'])
            profit = (position['entry_price'] - exit_price) * position['size']
        
        # Calculate and apply fees
        exit_fee = exit_price * position['size'] * self.fee
        total_profit = profit - position['entry_fee'] - exit_fee
        
        self.balance += round(total_profit, 3)  
        
        # Record the trade
        trade = {
            'entry_time': position['entry_time'],
            'exit_time': current[self.colIdx['Date_Time']],
            'type': position['type'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'profit': total_profit,
            'size': position['size'],
            'fees': position['entry_fee'] + exit_fee,
            'asset': asset
        }
        
        self.trades.append(trade)
        #print(f"Closed position in {asset}: Entry={position['entry_price']:.2f}, Exit={exit_price:.2f}, Profit={total_profit:.2f}")
    
    def open_position_n(self, trade_type: str, i: int, stop_loss: Optional[float] = None, take_profit: Optional[float] = None):
        """Open a new position"""
        if len(self.positions) > 5:
            return
            
        current = self.data.row(i)
        position_size = self.get_position_size(i)
        
        # Apply latency adjustment to entry price
        spread = current[self.colIdx.get('Spread', 0)] if 'Spread' in self.colIdx else 0
        latency_adj = spread * self.latency_factor
        
        if trade_type == 'buy':
            entry_price = current[self.colIdx['Close']] + latency_adj
            sl = stop_loss if stop_loss is not None else entry_price * (1 - self.stop_loss)
            tp = take_profit if take_profit is not None else entry_price * (1 + self.take_profit)
        else:  # sell
            entry_price = current[self.colIdx['Close']] - latency_adj
            sl = stop_loss if stop_loss is not None else entry_price * (1 + self.stop_loss)
            tp = take_profit if take_profit is not None else entry_price * (1 - self.take_profit)
            
        # Calculate and deduct fees
        fee = entry_price * position_size * self.fee
        self.balance -= fee
        
        position = {
            'type': trade_type,
            'entry_price': entry_price,
            'entry_time': self.data['Date_Time'][i] if 'Date_Time' in self.data.columns else i,
            'sl': sl,
            'tp': tp,
            'size': position_size,
            'entry_fee': fee
        }
        self.positions.append(position)
       
    def close_position_n(self, i: int):
        """Close an existing position"""
        if not self.positions:
            return
            
        current = self.data.row(i)
        position = self.positions.pop()
        
        # Calculate exit price and profit
        if position['type'] == 'buy':
            exit_price = current[self.colIdx['Open']] if 'tp' not in position else min(current[self.colIdx['Open']], position['tp'])
            profit = (exit_price - position['entry_price']) * position['size']
        else:  # sell
            exit_price = current[self.colIdx['Open']] if 'tp' not in position else max(current[self.colIdx['Open']], position['tp'])
            profit = (position['entry_price'] - exit_price) * position['size']
            
        # Calculate and apply fees
        exit_fee = exit_price * position['size'] * self.fee
        total_profit = profit - position['entry_fee'] - exit_fee
        
        self.balance += total_profit
        
        # Record the trade
        trade = {
            'entry_time': position['entry_time'],
            'exit_time': self.data['Date_Time'][i] if 'Date_Time' in self.data.columns else i,
            'type': position['type'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'profit': total_profit,
            'size': position['size'],
            'fees': position['entry_fee'] + exit_fee
        }
        self.trades.append(trade)
        if len(self.trades) >= self._last_sharpe_update + self._update_interval:
            self.update_sharpe_values()
            self._last_sharpe_update = len(self.trades)
        
    def open_position_strategy(self, type: str, i: int, strategy: str = "default"):
        """Open a position and tag it with the strategy name"""
        current = self.data.row(i)
        current_price = current[self.colIdx["Close"]]
        current_time = current[self.colIdx["Date_Time"]]
        
        # Calculate stop loss and take profit levels
        sl = current_price * (1 - self.stop_loss) if type == "buy" else current_price * (1 + self.stop_loss)
        tp = current_price * (1 + self.take_profit) if type == "buy" else current_price * (1 - self.take_profit)
        
        # Calculate position size
        position_size = self.get_position_size(i) #if hasattr(self, 'get_position_size') else self.position_size
        
        # Create position with strategy tag
        position = {
            "type": type,
            "entry_price": current_price,
            "entry_time": current_time,
            "size": position_size,
            "sl": sl,
            "tp": tp,
            "strategy": strategy  # Tag with strategy name
        }
        
        # Store position in the strategy-specific list
        if strategy not in self.strategy_positions:
            self.strategy_positions[strategy] = []
        self.strategy_positions[strategy].append(position)
        
        # Also add to the combined positions list for tracking
        self.positions.append(position)
        
        # Log trade
        print(f"[{current_time}] OPEN {type.upper()} {strategy} @ {current_price:.6f}, SL: {sl:.6f}, TP: {tp:.6f}, Size: {position_size:.2f}")
        
        # For backward compatibility with single-strategy usage
        if strategy == "default" and hasattr(self, 'open_position'):
            return self.open_position(type, i)
        
        return position
    
    def close_position_strategy(self, i: int, position_index: int, strategy: str = "default"):
     
        """Close a specific position by index and strategy"""
        current = self.data.row(i)
        current_price = current[self.colIdx["Close"]]
        current_time = current[self.colIdx["Date_Time"]]
        
        # Check if strategy exists and has positions
        if strategy not in self.strategy_positions or not self.strategy_positions[strategy]:
            return None
        
        # Check if position index is valid
        if position_index >= len(self.strategy_positions[strategy]):
            return None
        
        position = self.strategy_positions[strategy][position_index]
        
        # Calculate profit/loss
        if position["type"] == "buy":
            profit_pct = (current_price - position["entry_price"]) / position["entry_price"]
        else:
            profit_pct = (position["entry_price"] - current_price) / position["entry_price"]
        
        profit_amount = profit_pct * position["size"]
        
        # Apply trading costs
        costs = position["size"] * self.fee
        net_profit = profit_amount - costs
        
        # Update balance
        self.balance += net_profit
        
        # Record the trade
        trade = {
            "entry_time": position["entry_time"],
            "exit_time": current_time,
            "type": position["type"],
            "entry_price": position["entry_price"],
            "exit_price": current_price,
            "size": position["size"],
            "profit_pct": profit_pct,
            "profit": net_profit,
            "costs": costs,
            "strategy": strategy  # Record which strategy made this trade
        }
        
        self.trades.append(trade)
        
        # Remove the position from the strategy-specific list
        del self.strategy_positions[strategy][position_index]
        
        # Find and remove from combined positions list
        for idx, pos in enumerate(self.positions):
            if pos is position:  # Check by reference
                del self.positions[idx]
                break
        
        # Log trade
        print(f"[{current_time}] CLOSE {position['type'].upper()} {strategy} @ {current_price:.6f}, Profit: {net_profit:.2f} ({profit_pct:.2%})")
        
        return trade
    
            
    def run_backtest(self, multi_strategy=False):
        """Run the backtest with progress monitoring"""
        self.balance = self.initial_balance
        self.positions = []
        self.strategy_positions = {}  # Make sure this is initialized
        self.trades = []
        self.equity_curve = []
        self.simultaneous_bars = 0  # Add this to track simultaneous positions
        
        total_rows = len(self.data)
        last_update = time.time()
        update_interval = 5  # seconds
        
        for i in range(total_rows):
            if time.time() - last_update > update_interval:
                print(f"Processing... {i/total_rows*100:.1f}% complete")
                last_update = time.time()
            
            # Record equity
            current_equity = self.calculate_equity(i)
            self.equity_curve.append(current_equity)
            
            # Check if multiple strategies have positions simultaneously
            if multi_strategy:
                active_strategies = sum(1 for strat, pos_list in self.strategy_positions.items() if pos_list)
                if active_strategies > 1:
                    self.simultaneous_bars += 1
            
            # Check for exits before entries
            if multi_strategy:
                self.check_exit_conditions(i)
            else:
                if hasattr(self, 'check_exit_conditions'):
                    self.check_exit_conditions(i)
            
            # Check for entries
            if hasattr(self, 'check_entry_conditions'):
                self.check_entry_conditions(i)
        
        # Close any remaining positions at the end
        if self.positions:
            last_idx = len(self.data) - 1
            
            if multi_strategy:
                # Close positions by strategy
                for strategy in list(self.strategy_positions.keys()):
                    while self.strategy_positions.get(strategy, []):
                        self.close_position_strategy(last_idx, 0, strategy)
            else:
                # Legacy support for single strategy
                while self.positions:
                    if hasattr(self, 'close_position_n'):
                        self.close_position_n(last_idx)
                    else:
                        self.close_position_strategy(last_idx, 0)
            
    def get_results(self):
        """Get backtest results and performance metrics."""
        trades_df = pl.DataFrame(self.trades)
        if len(trades_df) == 0:
            return {"Error": "No trades found"}
                
        # Calculations for metrics
        total_trades = len(trades_df)
        profitable_trades = trades_df.filter(pl.col('profit') > 0).height
        
        # Handle division by zero
        win_rate = (profitable_trades / total_trades * 100) if total_trades > 0 else 0
        total_profit_pct = (trades_df["profit"].sum() / self.initial_balance * 100) if self.initial_balance != 0 else 0
        
        # Calculation of averages
        profitable_df = trades_df.filter(pl.col('profit') > 0)
        losing_df = trades_df.filter(pl.col('profit') < 0)
        
        avg_profit = profitable_df['profit'].mean() if profitable_df.height > 0 else 0
        avg_loss = losing_df['profit'].mean() if losing_df.height > 0 else 0
        
        # Calculate risk-reward ratio safely
        rr_ratio = abs(avg_profit / avg_loss) if avg_loss != 0 and avg_loss is not None else float('inf')
        
        # Duration calculation
        try:
            avg_trade_duration = ((trades_df['exit_time'] - trades_df['entry_time']).mean()).total_seconds() / 60 / 60
        except:
            avg_trade_duration = 0
            
        # Calculate Rolling Sharpe Ratio
        rolling_sharpe_df = self.calculate_rolling_sharpe()
        
        
        # Profit factor calculation
        total_profit = trades_df.filter(pl.col('profit') > 0)['profit'].sum()
        total_loss = abs(trades_df.filter(pl.col('profit') < 0)['profit'].sum())
        profit_factor = total_profit / total_loss if total_loss != 0 else float('inf')
        
        # Calculate other metrics 
        max_drawdown = self.get_max_drawdown()
        avg_drawdown = self.average_drawdown()
        avg_duration, max_duration, duration_distribution = self.drawdown_statistics()
        
        # Calculate benchmark returns using the benchmark asset if specified
        try:
            if hasattr(self, 'b_mark'):
                # Use specified benchmark
                bench_col = f"{self.b_mark}_Close"
                benchmark_rets = self.data.select(
                    pl.col(bench_col).pct_change().sum()
                ).item()
            else:
                # Fallback to first available Close column
                close_cols = [col for col in self.data.columns if col.endswith('_Close')]
                if close_cols:
                    benchmark_rets = self.data.select(
                        pl.col(close_cols[0]).pct_change().sum()
                    ).item()
                else:
                    benchmark_rets = 0.0
                    
        except Exception as e:
            print(f"Error calculating benchmark returns: {e}")
            benchmark_rets = 0.0
                
        try:
            var = self.calculate_VAR(0.95)
        except:
            var = 0
                
        try:
            c_var = self.calculate_CVAR(0.95)
        except:
            c_var = 0
                
        try:
            sharpe_ratio = self.calculate_sharpe_ratio(trades_df)
        except:
            sharpe_ratio = 0
                
        try:
            max_cons_wins, max_cons_loss = self.calculate_maxConWins_MaxConLoss(trades_df)
        except:
            max_cons_wins, max_cons_loss = 0, 0

        results = {
            'total_trades': f"{total_trades}",
            'win_rate': f"{win_rate:.3f}%",
            'total_returns': f"{total_profit_pct:.2f}%",
            "Max_Cons_Wins": f"{max_cons_wins}",
            "Max_Cons_Loss": f"{max_cons_loss}",
            "---------------------------------": "",
            'max_drawdown': f"{max_drawdown:.3f}%",
            "Average_Drawdown": f"{avg_drawdown:.3%}",
            "Average_DD_Duration": avg_duration,
            "Max_DD_Duration": max_duration,
            "=================================": "",
            'sharpe_ratio': f"{sharpe_ratio:.3f}",
            # 'median_6h_sharpe': f"{rolling_sharpe_df['ann_sharpe'].median():.3f}",
            # 'min_6h_sharpe': f"{rolling_sharpe_df['ann_sharpe'].min():.3f}",
            # 'max_6h_sharpe': f"{rolling_sharpe_df['ann_sharpe'].max():.3f}",
            'risk_reward_ratio': f"{rr_ratio:.2f}",
            "+++++++++++++++++++++++++++++++++": "",
            "+++++++++++++++++++++++++++++++++": "",
            'average_profit': f"{avg_profit:.2f}",
            'average_loss': f"{avg_loss:.2f}",
            'profit_factor': f"{profit_factor:.2f}",
            'average_trade_duration': f"{round(avg_trade_duration, 2):.2f} mins",
            "benchmark_Returns": f"{benchmark_rets:.2%}",
            "*********************************": "",
            "VaR": f"{var:.2%}",
            "CVaR": f"{c_var:.2%}"
        }
        return results

    

    
    ## ------------------------ METRIC FUNCTIONs ----------------- ##
    ## ---------------------------------------------------------------------------------------------------------------------------- ##
    
    def calculate_benchmark_return(self) -> pl.DataFrame:
        return self.data.select([
            pl.col("Date_Time"),
            pl.col("Close").pct_change().alias("benchmark_rets")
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
    
    def calculate_VAR(self, confidence_Lvl: float = 0.95) -> float:
        returns = self.calculate_benchmark_return()
        return returns.select(pl.col("benchmark_rets")).quantile(1 - confidence_Lvl).item()
    
    def calculate_CVAR(self, confidence_Lvl: float = 0.95) -> float:
        returns = self.calculate_benchmark_return()
        var = self.calculate_VAR(confidence_Lvl)
        return returns.filter(pl.col("benchmark_rets") <= var).select(pl.mean("benchmark_rets")).item()
        
    ## ----------------------------------------------- RATIOS ----------------------------------------------------------------------------- ##
    
    def calculate_sharpe_ratio(self, trades_df, risk_free_rate = 0):
        returns = trades_df['profit'] / self.initial_balance
    
        # Calculate average trades per year
        total_minutes = (trades_df['exit_time'].max() - trades_df['exit_time'].min()).total_seconds() / 60
        trades_per_year = len(trades_df) * (252 * 1440 / total_minutes)
        ann_factor = np.sqrt(trades_per_year)
        
        excess_returns = returns - risk_free_rate / trades_per_year
        
        return (excess_returns.mean() / excess_returns.std()) * ann_factor if excess_returns.std() != 0 else 0
        
        # ------------------------------------------------------------------------------------------- #
        # ------------------------------------------------------------------------------------------- #
        
        # returns = trades_df['profit'] / self.initial_balance
    
        # # Get total days in backtest
        # days = (trades_df['exit_time'].max() - trades_df['exit_time'].min()).days
        
        # # Standard annualization factor (sqrt of 252 trading days)
        # ann_factor = np.sqrt(252 / max(days, 1))  # max to avoid division by zero
        
        # excess_returns = returns - risk_free_rate / 252
        
        # return (excess_returns.mean() / excess_returns.std()) * ann_factor if excess_returns.std() != 0 else 0
    
    def calculate_rolling_sharpe(self, window: str = "12h") -> pl.DataFrame:
        """More efficient Sharpe calculation"""
        trades_df = pl.DataFrame(self.trades)
        if trades_df.is_empty():
            return pl.DataFrame()
        
        # Calculate annualization factor once
        hours = float(window[:-1])
        ann_factor = np.sqrt(252 * 24/hours)
        
        # Do all calculations in one chain
        return (trades_df
            .with_columns([
                pl.col("exit_time").cast(pl.Datetime(time_unit="us")),
                (pl.col("profit") / self.initial_balance).alias("returns")
            ])
            .sort("exit_time")
            .group_by_dynamic(
                index_column = "exit_time",
                every = "2h",
                period = window,
                closed = "right"
            )
            .agg([
                pl.col("returns").mean().alias("mean_ret"),
                pl.col("returns").std().alias("std_ret"),
                pl.count("returns").alias("n_trades")
            ])
            .filter(pl.col("n_trades") >= 3)
            .with_columns(
                (pl.col("mean_ret") / pl.col("std_ret").clip(1e-10) * ann_factor).alias("ann_sharpe")
            ))
    
    # ----------------------------------------------- DRAWDOWNS ----------------------------------------------------------------------------- ##
     
    def format_duration(self, minutes: float) -> str:
        """Convert minutes to a readable duration format."""
        days = int(minutes // (24 * 60))
        hours = int((minutes % (24 * 60)) // 60)
        mins = int(minutes % 60)
        
        if days > 0:
            return f"{days}d {hours}h {mins}m"
        elif hours > 0:
            return f"{hours}h {mins}m"
        else:
            return f"{mins}m"
    
    def calculate_drawdowns(self) -> pl.DataFrame:
        """Calculate drawdowns using complete minute-by-minute data."""
        # Start with the complete price dataset
        equity_curve = self.data.clone()
        trades_df = pl.DataFrame(self.trades)
        
        # Aggregate trades by exit_time
        trades_agg = trades_df.group_by("exit_time").agg([
            pl.col("profit").sum().alias("total_profit")
        ])
        
        # Calculate equity curve
        equity_curve = equity_curve.with_columns([
            pl.col("Date_Time").alias("timestamp"),
            pl.lit(self.initial_balance).alias("equity")
        ])
        
        # Add realized P&L from closed trades
        equity_curve = equity_curve.join(
            trades_agg, left_on="timestamp", right_on="exit_time", how="left"
        ).with_columns([
            pl.col("total_profit").fill_null(0.0),
            (pl.col("equity") + pl.col("total_profit").cum_sum()).alias("equity")
        ])
        
        # Calculate running peak and drawdown
        equity_curve = equity_curve.with_columns([
            pl.col("equity").cum_max().alias("peak"),
            ((pl.col("equity") - pl.col("equity").cum_max()) / 
            pl.col("equity").cum_max()).alias("drawdown")
        ])
        
        # Create flags for drawdown state
        equity_curve = equity_curve.with_columns([
            (pl.col("drawdown") < -0.0001).alias("is_drawdown")
        ])
        
        # Get the raw values for easier processing
        timestamps = equity_curve["timestamp"].to_list()
        is_drawdown = equity_curve["is_drawdown"].to_list()
        drawdowns = equity_curve["drawdown"].to_list()
        
        # Find drawdown periods manually
        periods = []
        in_drawdown = False
        current_start = None
        current_min_dd = 0
        
        for i in range(len(timestamps)):
            if is_drawdown[i] and not in_drawdown:
                # Start of new drawdown
                in_drawdown = True
                current_start = timestamps[i]
                current_min_dd = drawdowns[i]
            elif not is_drawdown[i] and in_drawdown:
                # End of drawdown
                duration_mins = (timestamps[i] - current_start).total_seconds() / 60
                
                if duration_mins > 0:
                    periods.append({
                        "start": current_start,
                        "end": timestamps[i],
                        "duration": duration_mins,
                        "drawdown": current_min_dd
                    })

                
                in_drawdown = False
                current_start = None
                current_min_dd = 0
            elif in_drawdown:
                # Update minimum drawdown during period
                current_min_dd = min(current_min_dd, drawdowns[i])
        
        # Handle case where we end in drawdown
        if in_drawdown and current_start is not None:
            duration_mins = (timestamps[-1] - current_start).total_seconds() / 60
            if duration_mins > 0:
                periods.append({
                    "start": current_start,
                    "end": timestamps[-1],
                    "duration": duration_mins,
                    "drawdown": current_min_dd
                })
                
        
        if not periods:
            return pl.DataFrame(schema={
                "start": pl.Datetime,
                "end": pl.Datetime,
                "duration": pl.Float64,
                "drawdown": pl.Float64
            })
        
        return pl.DataFrame(periods)
         
    def get_max_drawdown(self) -> float:
        """Calculate the maximum drawdown across all periods."""
        drawdowns = self.calculate_drawdowns()
        if drawdowns.is_empty():
            return 0.0
        
        
        # Take the minimum (most negative) drawdown
        max_dd = drawdowns["drawdown"].min()
        print(f"Maximum drawdown found: {max_dd:.4%}")
        
        return float(max_dd) if max_dd is not None else 0.0

    def average_drawdown(self) -> float:
        """Calculate the average drawdown across all periods."""
        drawdowns = self.calculate_drawdowns()
        if drawdowns.is_empty():
            return 0.0
        
        
        # Take the mean of the drawdowns
        mean_dd = drawdowns["drawdown"].mean()

        
        return float(mean_dd) if mean_dd is not None else 0.0
        
    def drawdown_statistics(self) -> Tuple[str, str, List[float]]:
        """Calculate drawdown duration statistics."""
        drawdowns = self.calculate_drawdowns()
        
        if drawdowns.is_empty():
            return "0m", "0m", []
        
        # Calculate statistics
        avg_duration = drawdowns["duration"].mean()
        max_duration = drawdowns["duration"].max()
        
        # Format durations as strings
        avg_duration_str = self.format_duration(float(avg_duration))
        max_duration_str = self.format_duration(float(max_duration))
        
        # Get all durations for distribution analysis
        duration_distribution = drawdowns["duration"].to_list()
        
        return avg_duration_str, max_duration_str, duration_distribution
            
        
    ## ------------------------ PLOTTING DATA ----------------- ##
    ## ---------------------------------------------------------------------------------------------------------------------------- ##
    
    def plot_results(self):
        trades_df = pl.DataFrame(self.trades)
        trades_df = trades_df.with_columns([
            (pl.col("profit") / self.initial_balance * 100).cum_sum().alias("cumulative_profit")
        ])
    
        
        plt.figure(figsize = (9, 4))
        plt.plot(trades_df["exit_time"], trades_df['cumulative_profit'], label = "Strategy Returns")
        plt.legend()
        plt.title('Strategy Returns')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Returns')
        plt.grid(True)
        plt.show()

        plt.figure(figsize = (9, 4))
        sns.histplot(trades_df['profit'].to_numpy(), kde=True)
        plt.title('Distribution of Trade Profits')
        plt.xlabel('Profit')
        plt.ylabel('Frequency')
        plt.show()
    
    def plot_bench(self):
        df = pl.DataFrame(self.data)
        benchmark_rets = df.with_columns([
            (pl.col("Close").pct_change() * 100).cum_sum().alias("benchmark_returns")
        ])
        bench_TimeFrame = df.select(pl.col("Date_Time")) 
        
        plt.figure(figsize = (9, 4))
        plt.plot(bench_TimeFrame, benchmark_rets["benchmark_returns"], label = "Benchmark Returns")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
    def plot_rSharpe(self):
        trades_df = pl.DataFrame(self.trades)
        trades_df = trades_df.with_columns([
            (pl.col("profit") / self.initial_balance).alias("returns"),
            pl.col("exit_time").cast(pl.Datetime).alias("exit_time")
        ])

        window_size = 20
        rolling_mean = trades_df.select(
            pl.col("returns").rolling_mean(window_size).alias("rolling_mean")
        )
        rolling_std = trades_df.select(
            pl.col("returns").rolling_std(window_size).alias("rolling_std")
        )
        # Calc annualized Sharpe Ratio
        # Get total days in backtest
        total_minutes = (trades_df['exit_time'].max() - trades_df['exit_time'].min()).total_seconds() / 60
        trades_per_year = len(trades_df) * (252 * 1440 / total_minutes)
        ann_factor = np.sqrt(trades_per_year)
        
        
        rolling_sharpe = pl.DataFrame({
            "exit_time": trades_df["exit_time"],
            "rolling_sharpe": (rolling_mean["rolling_mean"] / rolling_std["rolling_std"]) * (np.sqrt(ann_factor))
        }).filter(
            pl.col("rolling_sharpe").is_not_null()
        )
        mean_sharpe = rolling_sharpe["rolling_sharpe"].mean()
        min_sharpe = rolling_sharpe["rolling_sharpe"].min()
        max_sharpe = rolling_sharpe["rolling_sharpe"].max()
        # Plot
        plt.figure(figsize = (6, 3))
        plt.plot(rolling_sharpe["exit_time"],
                 rolling_sharpe["rolling_sharpe"],
                 label = "Rolling_Sharpe")
        plt.title("Rolling_Sharpe")
        plt.xlabel("Date")
        plt.ylabel("Sharpe_Ratio")
        plt.grid(True)
        
        plt.axhline(y = mean_sharpe, color = "r", linestyle = "--", alpha = 0.5)
        plt.text(rolling_sharpe['exit_time'].head(1), mean_sharpe, f"Avg_Sharpe: {mean_sharpe:.3f}")
               
        plt.axhline(y = max_sharpe, color = "y", linestyle = "--", alpha = 0.5)
        plt.text(rolling_sharpe['exit_time'].head(1), max_sharpe, f"Max_Sharpe: {max_sharpe:.3f}")
                
        plt.axhline(y = min_sharpe, color = "b", linestyle = "--", alpha = 0.5)
        plt.text(rolling_sharpe['exit_time'].head(1), min_sharpe, f"Min_Sharpe: {min_sharpe:.3f}")
        
        plt.legend(loc = "lower right")
        plt.tight_layout()
        plt.show()
    
    def plot_tableReturn(self):
        trades_df = pl.DataFrame(self.trades)
        
        total_minutes = (trades_df['exit_time'].max() - trades_df['exit_time'].min()).total_seconds() / 60
        trades_per_year = len(trades_df) * (252 * 1440 / total_minutes)
        ann_factor = np.sqrt(trades_per_year)
        
    
        # Prepare the trades DataFrame
        trades_df = trades_df.with_columns([
            pl.col("exit_time").cast(pl.Datetime).alias("exit_time"),
            (pl.col("profit") / self.initial_balance * 100).alias("return_pct")
        ])
        
        # Extract Month and Year data
        trades_df = trades_df.with_columns([
            pl.col("exit_time").dt.year().alias("year"),
            pl.col("exit_time").dt.month().alias("month")
        ])
        
        # Calculate monthly returns
        monthly_rets = trades_df.group_by(["year", "month"]).agg([
            pl.col("return_pct").sum().alias("monthly_return"),
            pl.col("profit").count().alias("trades_count")
        ]).sort(["year", "month"])
       
       # Calculate year returns
        yearly_rets = trades_df.group_by("year").agg([
            pl.col("return_pct").sum().alias("yearly_returns"),
            pl.col("profit").count().alias("trades_count"),
            pl.col("profit").filter(pl.col("profit") > 0).count().alias("winning_trades"),
            pl.col("profit").filter(pl.col("profit") < 0).count().alias("losing_trades"),
            pl.col('return_pct').mean().alias('avg_return'),
            pl.col('return_pct').std().alias('return_std')
        ]).sort('year')
        
        # Add winRate to yearly returns
        yearly_rets = yearly_rets.with_columns([
            (pl.col('winning_trades') / pl.col('trades_count') * 100).alias('win_rate'),
            (
                (pl.col('avg_return') / pl.col("return_std")) * np.sqrt(ann_factor)
            ).alias('yearly_sharpe')
                
        ])
        
        
        # Print monthly returns table
        monthly_matrix = monthly_rets.pivot(
            values = "monthly_return",
            index = "year",
            columns = "month"    
        )
        year_totals = monthly_rets.group_by('year').agg(
            pl.col('monthly_return').sum().alias('Total')
        )
        monthly_matrix = monthly_matrix.join(year_totals, on = 'year', how = 'left')
        
        
        # Create a heatmap with monthly returns
        monthly_matrix = monthly_rets.pivot(
            values = "monthly_return",
            index = "year",
            columns = "month"
        ).to_pandas()
        
        plt.figure(figsize = (10, 5))
        sns.heatmap(monthly_matrix,
                    annot = True,
                    robust = True,
                    vmin = -100.0,
                    vmax = 100.0,
                    fmt = ".1f",
                    cmap = "RdYlGn",
                    center = 0,
                    cbar_kws = {"label": "Returns_%"})
        plt.title("Monthly Returns Heatmap (%)")
        plt.xlabel('Month')
        plt.ylabel('Year')
        plt.tight_layout()
        plt.show()
        
        # Plot yearly returns
        # Style configuration
        plt.style.use("bmh")
        
        # Create figure with secondary y-axis
        fig, ax1 = plt.subplots(figsize = (8, 4))
        ax2 = ax1.twinx()
        
        # Convert to pandas for easier plotting
        yearly_data = yearly_rets.to_pandas()
        
        # Colors
        positive_color = '#D4A017'  # Green
        negative_color = '#2c75ff'  # Red
        sharpe_color = '#2980b9'    # Blue
        grid_color = '#ecf0f1'      # Light gray
        text_color = '#2c3e50'      # Dark gray
        
        # Create colors array for bars based on return value
        colors = [positive_color if x >= 0 else negative_color for x in yearly_data['yearly_returns']]
        
        # Plot bars
        bars = ax1.bar(yearly_data['year'], 
                    yearly_data['yearly_returns'],
                    color = colors,
                    alpha = 0.7,
                    width = 0.2)
        
        # Plot Sharpe ratio line
        ax2.plot(yearly_data['year'], 
                yearly_data['yearly_sharpe'],
                color = sharpe_color,
                linewidth = 2,
                marker = 'o',
                label = 'Sharpe Ratio')
        
        # Align zeros by setting equal limits ratios
        y1_min, y1_max = ax1.get_ylim()
        y2_min, y2_max = ax2.get_ylim()
        
        # Ensure both axes include zero
        y1_min = min(y1_min, 0)
        y1_max = max(y1_max, 0)
        y2_min = min(y2_min, 0)
        y2_max = max(y2_max, 0)
        
        # Calculate the larger range ratio
        ratio1 = y1_max / (y1_max - y1_min)
        ratio2 = y2_max / (y2_max - y2_min)
        
        if ratio1 > ratio2:
            # Adjust ax2 limits
            new_y2_min = -y2_max / ratio1 * (1 - ratio1)
            ax2.set_ylim(new_y2_min, y2_max)
        else:
            # Adjust ax1 limits
            new_y1_min = -y1_max / ratio2 * (1 - ratio2) if y1_max > 0 else 0.0
            ax1.set_ylim(new_y1_min, y1_max)
        
        # Add value labels on bars
        for i, v in enumerate(yearly_data['yearly_returns']):
            if v >= 0:
                va = 'bottom'
                y_pos = v + 1
                color = positive_color
            else:
                va = 'top'
                y_pos = v - 1
                color = negative_color
            ax1.text(yearly_data['year'].iloc[i], y_pos,
                    f'{v:.1f}%',
                    ha='center', 
                    va=va,
                    color=color,
                    fontsize=9,
                    fontweight='bold')
        
        # Customize grid
        ax1.yaxis.grid(True, linestyle = '--', alpha = 0.7, color = grid_color)
        ax1.set_axisbelow(True)
        
        # Set labels and title
        ax1.set_xlabel('Year', color = text_color, fontsize = 10)
        ax1.set_ylabel('Annual Return (%)', color = text_color, fontsize = 10)
        ax2.set_ylabel('Sharpe Ratio', color = sharpe_color, fontsize = 10)
        
        plt.title('Yearly Performance Overview', 
                pad = 20,
                color = text_color,
                fontsize = 14,
                fontweight = 'bold')
        
        # Customize ticks
        ax1.tick_params(axis = 'x', rotation = 45, colors = text_color)
        ax1.tick_params(axis = 'y', colors = text_color)
        ax2.tick_params(axis = 'y', colors = sharpe_color)
        
        # Add summary stats
        stats_text = (f"Total Return: {yearly_data['yearly_returns'].sum():.1f}%\n"
                    f"Avg. Annual Return: {yearly_data['yearly_returns'].mean():.1f}%\n"
                    f"Avg. Sharpe: {yearly_data['yearly_sharpe'].mean():.2f}")
        
        plt.figtext(0.15, 0.95, stats_text,
                    fontsize = 9,
                    color = text_color,
                    bbox = dict(facecolor = 'white', 
                            edgecolor = 'none',
                            alpha = 0.7))
        
        # Adjust layout
        plt.tight_layout()
        
        # Add legend for Sharpe ratio
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax2.legend(lines_1 + lines_2, labels_1 + labels_2,
                loc = 'best',
                bbox_to_anchor = (0.73, 1.1))
        
        plt.show()

        # Create a performance metrics table
        metrics_df = pl.DataFrame({
            'Year': yearly_data['year'],
            'Return (%)': yearly_data['yearly_returns'].round(2),
            'Sharpe': yearly_data['yearly_sharpe'].round(2),
            'Win Rate (%)': yearly_data['win_rate'].round(2),
            'Trades': yearly_data['trades_count']
        })
        
        print("\nYearly Performance Metrics:")
        print(metrics_df)

    def underwater_plot(self):
        """Generate an underwater plot."""
        # Extract trades to DataFrame
        trades_df = pl.DataFrame(self.trades)
        trades_df = trades_df.with_columns([
            pl.col("profit").cum_sum().alias("cumulative_profit")
        ])
        # Create equity curve
        equity_curve = trades_df.with_columns([
            (self.initial_balance + pl.col("cumulative_profit")).alias("equity")
        ])
        
        # Calc Drawdown for plots
        equity_curve = equity_curve.with_columns([
            pl.col("equity").cum_max().alias("peak"),
            ((pl.col("equity") - pl.col("equity").cum_max()) / pl.col("equity").cum_max() * 100).alias("drawdown")
        ])
        
        # Generate Underwater plots
        plt.figure(figsize = (6, 3))
        plt.plot(equity_curve['exit_time'], equity_curve['drawdown'])
        plt.fill_between(equity_curve['exit_time'], 
                         equity_curve['drawdown'], 
                         0, 
                         color='red', 
                         alpha=0.3)
        plt.title('Underwater Plot')
        plt.xlabel('Date')
        plt.ylabel('Drawdown %')
        plt.grid(True)
        
        # Add max_drawdown notations
        max_dd = equity_curve["drawdown"].min()
        plt.axhline(y = max_dd, color = "r", linestyle = "--", alpha = 0.5)
        plt.text(equity_curve["exit_time"].head(1), max_dd,
                 f"Max DD: {max_dd:.2f}%",
                 verticalalignment = "bottom")
        plt.tight_layout()
        plt.show()
        
    ## ------------------------ Execution Helper Positions ----------------- ##
    ## ---------------------------------------------------------------------------------------------------------------------------- ##
    
    
    def calculate_equity(self, i):
        """Calculate current equity including unrealized P&L"""
        equity = self.balance
        
        if not self.positions:
            return equity
            
        current = self.data.row(i)
        current_price = current[self.colIdx["Close"]]
        
        # Calculate unrealized P&L for all positions
        for position in self.positions:
            if position["type"] == "buy":
                profit_pct = (current_price - position["entry_price"]) / position["entry_price"]
            else:
                profit_pct = (position["entry_price"] - current_price) / position["entry_price"]
                
            # Apply fees for eventual closing
            position_pnl = profit_pct * position["size"] - (position["size"] * self.fee)
            equity += position_pnl
            
        return equity