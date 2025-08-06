import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import time
import pandas as pd
sys.path.append(os.path.abspath(".."))

# Import Stratgies
from doji_strategy.doji import doji_strat
from ar_algorithm.atr_rsi import atr_rsi_strategy
from pivots_from_Ale.pivots import PivotStrategy
from dojar_algorithm.dojar import dojar_strategy
from hawkes_algorithm.hawkes import HawkesStrategy
# from portfolio_Backtest.portfolio_bt import PortfolioBacktester

from datetime import datetime, timedelta
from backtest.backtest_Frame import split_trading_data, tickers_path
from typing import List, Dict, Any, Tuple, Optional
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


# -------------------------------------------------------------------------------------------- #

# ---------------------------------------------------------------------------------------------------------------- #

class PortfolioBacktester:
    """
    Portfolio backtester that runs all instruments simultaneously.
    Implements dynamic allocation using Hierarchical Risk Parity.
    """
    def __init__(
        self, 
        data_dict, 
        strategy_classes, 
        strategy_params, 
        initial_capital: float = 100_000,
        rebalance_interval_days: int = 30,
        min_sharpe: float = 0.5,
        max_allocation: float = 0.25,
        commission: float = 0.0001,
        **kwargs,
    ):
        self.data_dict = data_dict
        # self.strategy_class = strategy_class
        self.strategy_params = strategy_params
        self.initial_capital = initial_capital
        self.rebalance_interval_days = rebalance_interval_days
        self.min_sharpe = min_sharpe
        self.max_allocation = max_allocation
        self.commission = commission
        
        # Initialize portfolio state
        self.current_capital = initial_capital
        self.equity_curve = []
        self.total_trades = 0
        self.trades_history = {symbol: [] for symbol in data_dict.keys()}
        self.open_positions = {}
        
        # Initialize allocation
        self.allocations = {symbol: 1.0 / len(data_dict) for symbol in data_dict.keys()}
        self.last_rebalance_date = None
        self.allocation_history = []  # Track allocation changes over time
        
        # Prepare unified timeline
        self.timeline = self._create_unified_timeline()
        self.current_idx = 0
        
        # Initialize strategy instances
        self.strategies = {}
        self._initialize_strategies(strategy_classes, strategy_params)
        
        # Performance tracking
        self.daily_returns = []
        self.portfolio_stats = {}
        
        print(f"Portfolio initialized with {len(data_dict)} instruments")
        print(f"Timeline created with {len(self.timeline)} timestamps")
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _create_unified_timeline(self) -> List[datetime]:
        """Create a unified timeline from all instrument data"""
        # Extract all timestamps from all instruments
        all_timestamps = set()
        for symbol, data in self.data_dict.items():
            if "Date_Time" in data.columns:
                all_timestamps.update(data["Date_Time"].to_list())
        
        # Sort timestamps
        sorted_timeline = sorted(list(all_timestamps))
        return sorted_timeline
    
# ---------------------------------------------------------------------------------------------------------------- #

    
    def _initialize_strategies(self, strategy_classes, strategy_params):
        """Initialize strategy instances with proper parameter checking"""
        # Convert to dictionaries if needed
        if not isinstance(strategy_classes, dict):
            strategy_classes = {symbol: strategy_classes for symbol in self.data_dict.keys()}
            
        if not isinstance(strategy_params, dict):
            strategy_params = {symbol: strategy_params for symbol in self.data_dict.keys()}
            
        # Create strategies
        for symbol, data in self.data_dict.items():
            strategy_class = strategy_classes.get(symbol)
            params = strategy_params.get(symbol, {})
            
            # Debug: Print parameters being passed
            print(f"\nInitializing {symbol} with {strategy_class.__name__}")
            print(f"Parameters: {params}")
            
            # Create strategy instance
            self.strategies[symbol] = strategy_class(
                data=data,
                initial_balance=self.initial_capital * self.allocations[symbol],
                **params
            )
            
            # Debug: Check if parameters were applied
            strategy = self.strategies[symbol]
            print(f"\nParameter verification for {symbol}:")
            for param_name, param_value in params.items():
                if hasattr(strategy, param_name):
                    actual_value = getattr(strategy, param_name)
                    if actual_value != param_value:
                        print(f"  MISMATCH: {param_name}: expected={param_value}, actual={actual_value}")
                    else:
                        print(f"  MATCH: {param_name}: {actual_value}")
                elif hasattr(strategy, 'fee') and param_name == 'fee_pct':
                    # Special case for fee parameter
                    actual_value = getattr(strategy, 'fee')
                    if actual_value != param_value:
                        print(f"  MISMATCH: fee_pct/fee: expected={param_value}, actual={actual_value}")
                    else:
                        print(f"  MATCH: fee_pct/fee: {actual_value}")
                else:
                    print(f"  NOT FOUND: Parameter '{param_name}' not found in strategy")
                    
            # Make sure data preparation happens
            if not hasattr(strategy.data, 'rsi') and hasattr(strategy, 'prepare_data'):
                print(f"Explicitly calling prepare_data for {symbol}")
                strategy.prepare_data()
# ---------------------------------------------------------------------------------------------------------------- #

    def _entry_router(self, timestamp, symbol):
        """General strategy entry signal router"""
        # Skip if position already exists
        if symbol in self.open_positions:
            return
                
        strategy = self.strategies[symbol]
        
        # Find data index for this timestamp
        data_idx = self._find_data_index(strategy, timestamp)
        if data_idx is None:
            return
        
        # Save original methods/state to restore later
        original_positions = getattr(strategy, 'positions', []).copy()
        original_methods = {}
        
        # Capture all possible position opening methods
        for method_name in ['open_position', 'open_position_n']:
            if hasattr(strategy, method_name):
                original_methods[method_name] = getattr(strategy, method_name)
        
        # If no methods to hook, we can't capture signals
        if not original_methods:
            print(f"Warning: No position opening methods found for {symbol}")
            return
        
        # Create generic position capture function
        def capture_position_hook(trade_type, idx, stop_loss=None, take_profit=None):
            nonlocal strategy, data_idx, timestamp
            
            # Get the data directly
            current = strategy.data.row(idx)
            
            # Determine position size
            position_size = 1.0  # Default size
            if hasattr(strategy, 'get_position_size'):
                try:
                    position_size = strategy.get_position_size(idx)
                except Exception as e:
                    print(f"Error getting position size: {e}, using default")
            
            # Calculate entry price
            entry_price = current[strategy.colIdx['Close']]
            
            # Calculate SL/TP based on strategy type
            sl, tp = None, None
            
            # Try multiple methods to determine SL/TP
            # 1. Use provided values
            if stop_loss is not None:
                sl = stop_loss
            if take_profit is not None:
                tp = take_profit
                
            # 2. Use strategy's specific attributes if available
            elif hasattr(strategy, 'stop_loss') and hasattr(strategy, 'take_profit'):
                if trade_type == 'buy':
                    sl = entry_price * (1 - strategy.stop_loss)
                    tp = entry_price * (1 + strategy.take_profit)
                else:  # sell
                    sl = entry_price * (1 + strategy.stop_loss)
                    tp = entry_price * (1 - strategy.take_profit)
            
            # Apply portfolio allocation
            adjusted_size = position_size * self.allocations[symbol]
            
            print(f"Signal {trade_type} detected for {symbol} at {timestamp}")
            print(f"  Entry: {entry_price:.4f}, Size: {adjusted_size:.2f}")
            if sl is not None:
                print(f"  SL: {sl:.4f} ({abs(sl-entry_price)/entry_price*100:.2f}%)")
            if tp is not None:
                print(f"  TP: {tp:.4f} ({abs(tp-entry_price)/entry_price*100:.2f}%)")
            
            # Open position through portfolio
            self._open_position(
                symbol, 
                trade_type, 
                entry_price,
                adjusted_size, 
                timestamp,
                sl=sl,
                tp=tp
            )
        
        # Hook all possible methods
        for method_name in original_methods:
            setattr(strategy, method_name, capture_position_hook)
        
        # Temporarily clear positions
        strategy.positions = []
        
        # Call strategy's entry check method
        try:
            strategy.check_entry_conditions(data_idx)
        except Exception as e:
            print(f"Error checking entry for {symbol}: {e}")
        finally:
            # Restore original methods and state
            for method_name, method in original_methods.items():
                setattr(strategy, method_name, method)
            strategy.positions = original_positions

# ---------------------------------------------------------------------------------------------------------------- #

    def _exit_router(self, timestamp, symbol):
        """Generic exit router for all strategy types"""
        if symbol not in self.open_positions:
            return
                
        strategy = self.strategies[symbol]
        position = self.open_positions[symbol]
                
        # Find data index for this timestamp
        data_idx = self._find_data_index(strategy, timestamp)
        if data_idx is None:
            return

        # Get price data
        current = strategy.data.row(data_idx)
        current_high = current[strategy.colIdx['High']]
        current_low = current[strategy.colIdx['Low']]
        current_close = current[strategy.colIdx['Close']]
        
        # 1. Check for SL/TP hits
        sl_hit = False
        tp_hit = False
        
        sl = position.get('sl')
        tp = position.get('tp')
        
        if position['type'] == 'buy':
            if sl is not None and current_low <= sl:
                sl_hit = True
                print(f"SL HIT for {symbol}: Low={current_low:.4f}, SL={sl:.4f}")
            if tp is not None and current_high >= tp:
                tp_hit = True
                print(f"TP HIT for {symbol}: High={current_high:.4f}, TP={tp:.4f}")
        else:  # sell
            if sl is not None and current_high >= sl:
                sl_hit = True
                print(f"SL HIT for {symbol}: High={current_high:.4f}, SL={sl:.4f}")
            if tp is not None and current_low <= tp:
                tp_hit = True
                print(f"TP HIT for {symbol}: Low={current_low:.4f}, TP={tp:.4f}")
        
        # Close position if SL/TP hit
        if sl_hit:
            position['exit_price'] = sl
            position['exit_reason'] = 'stop_loss'
            self._close_position(symbol, timestamp)
            return True
        elif tp_hit:
            position['exit_price'] = tp
            position['exit_reason'] = 'take_profit'
            self._close_position(symbol, timestamp)
            return True
        
        # 2. Let strategy decide if position should be closed
        # Save original positions
        original_positions = getattr(strategy, 'positions', []).copy()
        
        # Inject current position into strategy
        strategy.positions = [position.copy()]
        
        # Call strategy's exit check method
        try:
            strategy.check_exit_conditions(data_idx)
            # If position was removed, it's an exit signal
            if len(strategy.positions) == 0:
                print(f"Strategy exit signal for {symbol}")
                self._close_position(symbol, timestamp)
                return True
            elif len(strategy.positions) > 0:
                # Check for updated SL/TP from strategy
                updated_pos = strategy.positions[0]
                if 'sl' in updated_pos and updated_pos['sl'] != position['sl']:
                    position['sl'] = updated_pos['sl']
                    print(f"Updated SL for {symbol}: {position['sl']:.4f}")
                if 'tp' in updated_pos and updated_pos['tp'] != position['tp']:
                    position['tp'] = updated_pos['tp']
                    print(f"Updated TP for {symbol}: {position['tp']:.4f}")
        except Exception as e:
            print(f"Error in strategy exit check for {symbol}: {e}")
        finally:
            # Restore original positions
            strategy.positions = original_positions
        
        # 3. Strategy-specific checks (fallback)
        if hasattr(strategy, 'bull_sell_rsi') and 'rsi' in strategy.colIdx and 'bull' in strategy.colIdx:
            # ATR-RSI specific exit logic
            is_bull = current[strategy.colIdx['bull']] > 0
            rsi = current[strategy.colIdx['rsi']]
            
            if position['type'] == 'buy':
                if (is_bull and rsi >= strategy.bull_sell_rsi) or (not is_bull and rsi >= strategy.bear_sell_rsi):
                    threshold = strategy.bull_sell_rsi if is_bull else strategy.bear_sell_rsi
                    print(f"RSI exit signal for {symbol} BUY: {rsi:.2f} >= {threshold}")
                    self._close_position(symbol, timestamp)
                    return True
            else:  # sell
                if (is_bull and rsi <= strategy.bull_buy_rsi) or (not is_bull and rsi <= strategy.bear_buy_rsi):
                    threshold = strategy.bull_buy_rsi if is_bull else strategy.bear_buy_rsi
                    print(f"RSI exit signal for {symbol} SELL: {rsi:.2f} <= {threshold}")
                    self._close_position(symbol, timestamp)
                    return True
                    
        return False
# ---------------------------------------------------------------------------------------------------------------- #


    def _find_data_index(self, strategy, timestamp):
        """Find the index in strategy's data that matches or precedes the given timestamp"""
        if not hasattr(strategy, 'data') or not hasattr(strategy.data, 'columns'):
            print(f"Strategy for {strategy.__class__.__name__} doesn't have the expected data structure")
            return None
        
        # Find the timestamp column
        time_col = None
        for col_name in ['Date_Time', 'timestamp', 'date', 'time']:
            if col_name in strategy.data.columns:
                time_col = col_name
                break
        
        if time_col is None:
            print(f"No timestamp column found in strategy data")
            return None
        
        # Find the closest timestamp that's less than or equal to the target
        try:
            # Use Polars filtering for efficient lookup
            filtered = strategy.data.filter(pl.col(time_col) <= timestamp)
            if filtered.height > 0:
                matching_idx = filtered.height - 1  # Last row
                
                # Convert to index in original data if needed
                if hasattr(strategy, 'colIdx'):
                    # Use the last timestamp from filtered data to find in original data
                    last_timestamp = filtered[time_col][matching_idx]
                    # Find this timestamp's position in original data
                    matches = strategy.data.filter(pl.col(time_col) == last_timestamp)
                    if matches.height > 0:
                        # Get first matching row index
                        for i, row in enumerate(strategy.data.iter_rows()):
                            if row[strategy.colIdx[time_col]] == last_timestamp:
                                return i
                
                # Fallback - return the row number directly
                return matching_idx
            return None
        except Exception as e:
            print(f"Error finding data index: {e}")
            return None


# ---------------------------------------------------------------------------------------------------------------- #

    def _open_position(self, symbol, trade_type, entry_price, position_size, timestamp, sl=None, tp=None):
        """Open a new position with given parameters"""
        # Calculate fees
        fee = entry_price * position_size * self.commission
        
        # Create position
        position = {
            'type': trade_type,
            'entry_price': entry_price,
            'entry_time': timestamp,
            'size': position_size,
            'entry_fee': fee,
            'sl': sl,
            'tp': tp
        }
        
        # Log
        print(f"[{timestamp}] Opened {trade_type} position in {symbol} at {entry_price:.4f}, size={position_size:.2f}")
        if sl is not None:
            sl_pct = abs(entry_price - sl) / entry_price * 100
            print(f"  SL: {sl:.4f} ({sl_pct:.2f}%)", end="")
        if tp is not None:
            tp_pct = abs(entry_price - tp) / entry_price * 100
            print(f", TP: {tp:.4f} ({tp_pct:.2f}%)")
        
        # Add to open positions
        self.open_positions[symbol] = position
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _close_position(self, symbol, timestamp, data_idx=None):
        """Close an existing position"""
        if symbol not in self.open_positions:
            return
            
        position = self.open_positions[symbol]
        
        # Determine exit price
        if 'exit_price' in position:
            # Use pre-determined exit price (e.g., from SL/TP hit)
            exit_price = position['exit_price']
        elif data_idx is not None:
            # Use current candle close price
            strategy = self.strategies[symbol]
            current = strategy.data.row(data_idx)
            exit_price = current[strategy.colIdx['Close']]
        else:
            # Fallback - use last known price
            strategy = self.strategies[symbol]
            exit_price = strategy.data['Close'].tail(1).item()
        
        # Calculate P&L
        if position['type'] == 'buy':
            profit = (exit_price - position['entry_price']) * position['size']
        else:  # sell
            profit = (position['entry_price'] - exit_price) * position['size']
            
        # Apply fees
        exit_fee = exit_price * position['size'] * self.commission
        total_profit = profit - position['entry_fee'] - exit_fee
        
        # Update portfolio capital
        self.current_capital += total_profit
        
        # Record trade
        trade = {
            'entry_time': position['entry_time'],
            'exit_time': timestamp,
            'type': position['type'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'profit': total_profit,
            'size': position['size'],
            'fees': position['entry_fee'] + exit_fee,
            'symbol': symbol
        }
        
        # Add to trade history
        self.trades_history[symbol].append(trade)
        self.total_trades += 1
        
        # Remove from open positions
        del self.open_positions[symbol]
        
        # Log
        print(f"[{timestamp}] Closed {symbol} position: Entry={position['entry_price']:.4f}, Exit={exit_price:.4f}, Profit={total_profit:.2f}")
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _record_daily_returns(self, date: datetime):
        """Ensure daily returns are properly recorded"""
        try:
            # Calculate current portfolio value
            portfolio_value = self.current_capital
            
            # Add value of open positions
            for symbol, position in self.open_positions.items():
                strategy = self.strategies[symbol]
                
                # Find the latest price data for this symbol
                latest_data = self._get_latest_data(symbol, date)
                if latest_data is not None:
                    current_price = latest_data[strategy.colIdx['Close']]
                    
                    # Calculate position value
                    if position['type'] == 'buy':
                        position_profit = (current_price - position['entry_price']) * position['size']
                    else:  # sell
                        position_profit = (position['entry_price'] - current_price) * position['size']
                    
                    # Add to portfolio value
                    portfolio_value += position_profit
            
            # Calculate daily return
            if len(self.equity_curve) > 0:
                previous_value = self.equity_curve[-1]['value']
                daily_return = (portfolio_value - previous_value) / previous_value
            else:
                daily_return = 0
            
            # Record equity and return
            self.equity_curve.append({
                'date': date,
                'value': portfolio_value,
                'return': daily_return
            })
            
            self.daily_returns.append({
                'date': date,
                'return': daily_return
            })
            
            # Log occasionally for verification
            if len(self.equity_curve) % 100 == 0:
                print(f"Equity curve point added: {date}, value={portfolio_value:.2f}")
                
        except Exception as e:
            print(f"Error recording daily returns: {e}")
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _get_latest_data(self, symbol: str, date: datetime):
        """Get the latest available data for a symbol up to the given date"""
        strategy = self.strategies[symbol]
        
        # Filter data to get rows up to the given date
        filtered_data = strategy.data.filter(pl.col('Date_Time') <= date)
        
        if filtered_data.height > 0:
            return filtered_data.row(filtered_data.height - 1)
        
        return None
        
# ---------------------------------------------------------------------------------------------------------------- #

    def plot_equity_curve(self):
        """Plot the equity curve and drawdown"""
        if not hasattr(self, 'portfolio_stats') or 'equity_curve' not in self.portfolio_stats:
            print("No equity curve data available.")
            return
            
        equity_df = self.portfolio_stats['equity_curve'].to_pandas()
        equity_df.set_index('date', inplace=True)
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        
        # Plot equity curve
        ax1.plot(equity_df.index, equity_df['value'], label='Portfolio Value')
        ax1.set_title('Portfolio Equity Curve')
        ax1.set_ylabel('Value')
        ax1.grid(True)
        ax1.legend()
        
        # Calculate drawdown
        equity_values = equity_df['value'].values
        peak = np.maximum.accumulate(equity_values)
        drawdown = (equity_values - peak) / peak * 100
        
        # Plot drawdown
        ax2.fill_between(equity_df.index, drawdown, 0, color='red', alpha=0.3)
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown %')
        ax2.set_xlabel('Date')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
        
# ---------------------------------------------------------------------------------------------------------------- #

    def plot_allocations_over_time(self):
        """Plot how allocations changed over time with consistent date types"""
        if not hasattr(self, 'allocation_history') or not self.allocation_history:
            print("No allocation history available.")
            return
        
        from datetime import datetime, date
            
        # Convert allocation history to DataFrame with normalized dates
        data = []
        for date_obj, allocations in self.allocation_history:
            # Normalize date type - convert everything to date objects
            if isinstance(date_obj, datetime):
                date_obj = date_obj.date()
                
            for symbol, weight in allocations.items():
                data.append({
                    'date': date_obj,
                    'symbol': symbol,
                    'weight': weight
                })
        
        # Convert to DataFrame
        df = pd.DataFrame(data)
        
        # Use manual plotting approach that's more robust
        symbols = sorted(df['symbol'].unique())
        dates = sorted(df['date'].unique())
        
        # Create weight matrix
        weights = {}
        for symbol in symbols:
            weights[symbol] = []
            
        # Fill weight matrix
        for date in dates:
            date_data = df[df['date'] == date]
            for symbol in symbols:
                symbol_data = date_data[date_data['symbol'] == symbol]
                if not symbol_data.empty:
                    weights[symbol].append(float(symbol_data['weight'].mean()))
                else:
                    weights[symbol].append(0.0)
        
        # Create plot
        plt.figure(figsize=(12, 6))
        
        # Create stacked area chart
        bottom = np.zeros(len(dates))
        for symbol in symbols:
            plt.fill_between(dates, bottom, bottom + np.array(weights[symbol]), 
                            label=symbol, alpha=0.7)
            bottom += np.array(weights[symbol])
        
        plt.title('Portfolio Allocations Over Time')
        plt.ylabel('Weight')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
        plt.tight_layout()
        plt.show()
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _should_rebalance(self, current_date: datetime) -> bool:
        """Check if portfolio rebalancing is due"""
        # Ensure current_date is converted to date if it's a datetime
        if isinstance(current_date, datetime):
            current_date = current_date.date()
            
        # Skip rebalancing entirely until we have some trades
        if self.total_trades == 0:
            return False
            
        if self.last_rebalance_date is None:
            print(f"[{current_date}] First rebalance needed")
            return True
        
        # Convert last_rebalance_date to date if it's a datetime
        last_rebalance = self.last_rebalance_date
        if isinstance(last_rebalance, datetime):
            last_rebalance = last_rebalance.date()
        
        days_since_rebalance = (current_date - last_rebalance).days
        return days_since_rebalance >= self.rebalance_interval_days
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _rebalance_portfolio(self, current_date: datetime):
        """Rebalance portfolio using HRP allocation"""
        print(f"[{current_date}] Rebalancing portfolio...")
        
        try:
            # Build returns matrix from trade history
            returns_matrix = self._build_returns_matrix()
            if returns_matrix is None or returns_matrix.height < 5:
                print("Not enough trades for HRP allocation. Using equal weight.")
                # Even with equal weight, still record the allocation history
                self.allocation_history.append((current_date, self.allocations.copy()))
                return
            
            # Calculate performance metrics
            summary_df = self._build_summary_df()
            if summary_df is None:
                print("Could not calculate summary metrics. Using equal weight.")
                return
            
            # Calculate HRP allocation
            hrp_allocation = self._calculate_hrp_allocation(returns_matrix, summary_df)
            if hrp_allocation is None:
                print("HRP allocation failed. Using equal weight.")
                return
            
            # Update allocations
            new_allocations = {}
            for symbol in self.data_dict.keys():
                ticker_row = hrp_allocation.filter(pl.col("Ticker") == symbol)
                if ticker_row.height > 0:
                    weight = ticker_row["Weight"][0]
                else:
                    # Assign a small weight if not in the allocation
                    weight = 0.01
                new_allocations[symbol] = weight
            
            # Normalize to ensure sum is 1.0
            total_weight = sum(new_allocations.values())
            if total_weight > 0:
                for symbol in new_allocations:
                    new_allocations[symbol] /= total_weight
            
            
            # Update allocations
            self.allocations = new_allocations
            self.last_rebalance_date = current_date
            
            # Store allocation history
            if not self.allocation_history or self.allocation_history[-1][0] != current_date:
                self.allocation_history.append((current_date, self.allocations.copy()))
            else:
                # Replace if same date
                self.allocation_history[-1] = (current_date, self.allocations.copy())
            
            print(f"Allocation history updated at {current_date}")
            
            # Log the new allocations
            allocation_str = ", ".join([f"{s}: {w:.4f}" for s, w in self.allocations.items()])
            print(f"New allocations: {allocation_str}")
        
        except Exception as e:
            print(f"Error in portfolio rebalancing: {e}")
            # Even if rebalance fails, still record current allocations
            self.allocation_history.append((current_date, self.allocations.copy()))
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _build_returns_matrix(self) -> Optional[pl.DataFrame]:
        """Build a returns matrix from trade history"""
        # Check if we have enough trade data
        if not any(len(trades) > 0 for trades in self.trades_history.values()):
            print("Not enough trade data to build returns matrix")
            return None
        
        # Convert trades to daily returns
        daily_returns = {}
        all_dates = set()
        
        for symbol, trades in self.trades_history.items():
            if not trades:
                continue
                
            # Convert trades to DataFrame
            trades_df = pl.DataFrame(trades)
            
            # Ensure exit_time is datetime
            if "exit_time" in trades_df.columns:
                trades_df = trades_df.with_columns([
                    pl.col('exit_time').cast(pl.Date).alias('date'),
                    (pl.col('profit') / self.initial_capital).alias('return')
                ])
                
                # Group by date
                daily_rets = trades_df.group_by('date').agg([
                    pl.col('return').sum()
                ])
                
                daily_returns[symbol] = daily_rets
                all_dates.update(daily_rets['date'])
        
        if not all_dates:
            print("No valid dates found in trade history")
            return None
            
        # Create returns matrix
        date_range = sorted(list(all_dates))
        returns_matrix = pl.DataFrame({'date': date_range})
        
        # Join returns for each symbol
        for symbol, rets in daily_returns.items():
            # Join to returns matrix
            returns_matrix = returns_matrix.join(
                rets, 
                on='date', 
                how='left',
                coalesce=True
            ).fill_null(0.0)
            
            # Rename return column to symbol name
            if 'return' in returns_matrix.columns:
                returns_matrix = returns_matrix.rename({'return': symbol})
        
        print(f"Built returns matrix with {len(date_range)} days and {len(daily_returns)} symbols")
        return returns_matrix
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _build_summary_df(self) -> Optional[pl.DataFrame]:
        """Build a summary DataFrame with performance metrics for each symbol"""
        if not any(len(trades) > 0 for trades in self.trades_history.values()):
            print("Not enough trade data to build summary metrics")
            return None
            
        summary_data = {
            'Ticker': [],
            'Sharpe': [],
            'Return (%)': [],
            'Win Rate (%)': [],
            'Trades': [],
            'Max_Drawdown': [],
            'Trades/Day': []
        }
        
        # Calculate metrics for each symbol
        for symbol, trades in self.trades_history.items():
            if not trades:
                continue
                
            # Convert to DataFrame
            trades_df = pl.DataFrame(trades)
            
            if len(trades_df) == 0:
                continue
                
            # Calculate metrics
            total_trades = len(trades_df)
            
            if 'profit' in trades_df.columns:
                returns = trades_df['profit'].to_numpy() / self.initial_capital
                total_return = returns.sum() * 100
                win_rate = (trades_df['profit'] > 0).sum() / total_trades * 100
                sharpe = self._calculate_sharpe_ratio(returns)
                
                # Calculate drawdown
                cumulative_returns = np.cumsum(returns)
                peak = np.maximum.accumulate(cumulative_returns)
                drawdown = (cumulative_returns - peak) / (1 + peak)
                max_drawdown = drawdown.min() if len(drawdown) > 0 else 0
                
                # Calculate trade frequency
                if 'exit_time' in trades_df.columns:
                    first_trade = min(trade['exit_time'] for trade in trades)
                    last_trade = max(trade['exit_time'] for trade in trades)
                    days_trading = (last_trade - first_trade).days or 1
                    trades_per_day = total_trades / days_trading
                else:
                    trades_per_day = 0
                
                # Add to summary data
                summary_data['Ticker'].append(symbol)
                summary_data['Sharpe'].append(sharpe)
                summary_data['Return (%)'].append(total_return)
                summary_data['Win Rate (%)'].append(win_rate)
                summary_data['Trades'].append(total_trades)
                summary_data['Max_Drawdown'].append(max_drawdown)
                summary_data['Trades/Day'].append(trades_per_day)
        
        if not summary_data['Ticker']:
            return None
            
        return pl.DataFrame(summary_data, strict=False)
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _calculate_sharpe_ratio(self, returns, risk_free_rate=0):
        """Calculate Sharpe ratio from a series of returns"""
        if len(returns) < 3:
            return 0
            
        # Calculate average returns per trade
        mean_return = returns.mean()
        std_return = returns.std()
        
        if std_return == 0:
            return 0
            
        # Annualize based on approximate number of trades per year
        # Assuming 252 trading days and ~4 trades per day (adjust as needed)
        trades_per_year = 252 * 4
        ann_factor = np.sqrt(trades_per_year / len(returns))
        
        return (mean_return / std_return) * ann_factor
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _calculate_hrp_allocation(self, returns_matrix, summary_df):
        """Calculate optimal allocation using Hierarchical Risk Parity"""
        # Filter instruments with sufficient Sharpe ratio
        filtered_summary = summary_df.filter(pl.col("Sharpe") >= self.min_sharpe)
        tickers = filtered_summary["Ticker"].to_list()
        
        if not tickers:
            print("No instruments meet the minimum Sharpe ratio threshold")
            # Return equal weight as fallback
            return self._equal_weight_allocation(summary_df["Ticker"].to_list())
        
        try:
            returns_df = returns_matrix.select(['date'] + tickers)
            
            # Convert to pandas for correlation calculation
            returns_pd = returns_df.to_pandas().set_index('date')
            
            # Calculate correlation matrix (work with numpy arrays)
            corr_matrix = returns_pd.corr(method='pearson').fillna(0)
            corr_array = corr_matrix.values  # Convert to numpy array immediately
            
            # Ensure diagonal is exactly 1
            np.fill_diagonal(corr_array, 1.0)
            
            # Convert correlation to distance using numpy
            dist_array = np.sqrt(0.5 * (1 - corr_array))
            
            # Ensure diagonal is exactly 0
            np.fill_diagonal(dist_array, 0.0)
            
            # Check if distance matrix has any NaN values
            if np.isnan(dist_array).any():
                print("Warning: Distance matrix contains NaN values. Using equal weight allocation.")
                return self._equal_weight_allocation(list(self.data_dict.keys()))
            
            # Make sure the distance matrix is symmetric
            dist_array = 0.5 * (dist_array + dist_array.T)
            
            # Perform hierarchical clustering
            try:
                # Use squareform on the numpy array
                condensed_dist = squareform(dist_array)
                link = linkage(condensed_dist, 'single')
                clusters = fcluster(link, 0.7, criterion='distance')
            except Exception as e:
                print(f"Error in clustering: {e}. Using equal weight allocation.")
                return self._equal_weight_allocation(list(self.data_dict.keys()))
            
            # Get risk metrics for each ticker (avoid Series operations)
            risk_metrics = {}
            for ticker in tickers:
                instrument_data = filtered_summary.filter(pl.col("Ticker") == ticker)
                if instrument_data.height > 0:
                    risk = float(instrument_data["Max_Drawdown"].abs().item()) + 0.001
                    risk_metrics[ticker] = 1.0 / risk
                else:
                    risk_metrics[ticker] = 1.0  # Default if not found
            
            # Calculate cluster weights without using pandas apply
            # 1. Identify unique clusters and calculate sums
            cluster_dict = {}
            for i, cluster_id in enumerate(clusters):
                cluster_id = int(cluster_id)  # Ensure it's an integer
                ticker = tickers[i]
                
                if cluster_id not in cluster_dict:
                    cluster_dict[cluster_id] = {"tickers": [], "risks": [], "total_risk": 0.0}
                
                cluster_dict[cluster_id]["tickers"].append(ticker)
                cluster_dict[cluster_id]["risks"].append(risk_metrics[ticker])
                cluster_dict[cluster_id]["total_risk"] += risk_metrics[ticker]
            
            # 2. Calculate weights directly
            ticker_weights = {}
            equal_cluster_weight = 1.0 / len(cluster_dict)
            
            for cluster_id, cluster_info in cluster_dict.items():
                for i, ticker in enumerate(cluster_info["tickers"]):
                    # Within-cluster weight × cluster weight
                    if cluster_info["total_risk"] > 0:
                        risk_ratio = cluster_info["risks"][i] / cluster_info["total_risk"]
                    else:
                        risk_ratio = 1.0 / len(cluster_info["tickers"])  # Equal if zero risk
                    
                    ticker_weights[ticker] = risk_ratio * equal_cluster_weight
            
            # 3. Apply maximum allocation and normalize
            for ticker in ticker_weights:
                if ticker_weights[ticker] > self.max_allocation:
                    ticker_weights[ticker] = self.max_allocation
            
            # Normalize to ensure sum is 1.0
            total_weight = sum(ticker_weights.values())
            if total_weight > 0:
                for ticker in ticker_weights:
                    ticker_weights[ticker] /= total_weight
            
            # 4. Create result DataFrame without pandas intermediates
            result_tickers = []
            result_clusters = []
            result_weights = []
            
            # Reconstruct ticker-to-cluster mapping
            ticker_to_cluster = {}
            for i, ticker in enumerate(tickers):
                ticker_to_cluster[ticker] = int(clusters[i])
            
            # Build result lists
            for ticker in tickers:
                result_tickers.append(ticker)
                result_clusters.append(ticker_to_cluster[ticker])
                result_weights.append(ticker_weights[ticker])
            
            # Create output DataFrame
            hrp_allocation = pl.DataFrame({
                "Ticker": result_tickers,
                "Cluster": result_clusters,
                "Weight": result_weights
            }, strict=False)
            
            print(f"Calculated HRP allocation for {len(tickers)} symbols in {len(cluster_dict)} clusters")
            return hrp_allocation
            
        except Exception as e:
            import traceback
            print(f"Error in HRP allocation calculation: {str(e)}")
            traceback.print_exc()  # Print stack trace for debugging
            print("Using equal weight allocation as fallback")
            return self._equal_weight_allocation(list(self.data_dict.keys()))

    def _equal_weight_allocation(self, tickers):
        """Helper to create equal weight allocation DataFrame"""
        return pl.DataFrame({
            "Ticker": tickers,
            "Weight": [1.0 / len(tickers)] * len(tickers),
            "Cluster": [1] * len(tickers)
        }, strict=False)
    
# ---------------------------------------------------------------------------------------------------------------- #

    def _synchronize_data(self, current_timestamp):
        """Synchronize data across all instruments at the given timestamp"""
        indices = {}
        
        for symbol, strategy in self.strategies.items():
            # Find the index of the current timestamp in the data
            if "Date_Time" in strategy.data.columns:
                # Use a more efficient approach to find the closest timestamp
                try:
                    mask = strategy.data["Date_Time"] <= current_timestamp
                    filtered = strategy.data.filter(mask)
                    
                    if filtered.height > 0:
                        # Get the last row (closest to current_timestamp)
                        closest_idx = filtered.height - 1
                        indices[symbol] = closest_idx
                except Exception as e:
                    print(f"Error synchronizing data for {symbol}: {e}")
        
        # Return empty dict instead of None if no indices found
        return indices if indices else {}
        
# ---------------------------------------------------------------------------------------------------------------- #

    def _calculate_performance_metrics(self):
        """Calculate and store portfolio performance metrics"""
        # Convert equity curve to DataFrame
        equity_df = pl.DataFrame(self.equity_curve)
        
        # Calculate daily returns
        daily_returns_df = pl.DataFrame(self.daily_returns)
        
        if daily_returns_df.height == 0:
            print("No daily returns data available")
            self.portfolio_stats = {
                "total_return_pct": 0,
                "sharpe_ratio": 0,
                "max_drawdown_pct": 0,
                "win_rate": 0,
                "trades_count": 0
            }
            return
        
        # Extract return values
        returns = daily_returns_df["return"].to_numpy()
        
        # Calculate metrics
        total_return = (self.current_capital / self.initial_capital - 1) * 100
        
        # Annualized metrics (assuming 252 trading days)
        annual_return = (1 + returns.mean()) ** 252 - 1
        annual_volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility != 0 else 0
        
        # Drawdown
        equity_curve = equity_df["value"].to_numpy()
        peak = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - peak) / peak
        max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0
        
        # Win rate across all trades
        all_trades = []
        for trades in self.trades_history.values():
            all_trades.extend(trades)
        
        if all_trades:
            winning_trades = len([t for t in all_trades if t["profit"] > 0])
            win_rate = winning_trades / len(all_trades) * 100
        else:
            win_rate = 0
        
        # Store metrics
        self.portfolio_stats = {
            "total_return_pct": total_return,
            "annual_return_pct": annual_return * 100,
            "annual_volatility_pct": annual_volatility * 100,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown_pct": max_drawdown * 100,
            "win_rate": win_rate,
            "trades_count": len(all_trades),
            "equity_curve": equity_df
        }
        
        print("\nPerformance Metrics:")
        print(f"Total Return: {total_return:.2f}%")
        print(f"Annual Return: {annual_return * 100:.2f}%")
        print(f"Annual Volatility: {annual_volatility * 100:.2f}%")
        print(f"Sharpe Ratio: {sharpe_ratio:.3f}")
        print(f"Max Drawdown: {max_drawdown * 100:.2f}%")
        print(f"Win Rate: {win_rate:.2f}%")
        print(f"Total Trades: {len(all_trades)}")
    
# ---------------------------------------------------------------------------------------------------------------- #

# ---------------------------------------------------------------------------------------------------------------- #

    def _check_sl_tp_hit(self, symbol, data_idx):
        """Check if SL/TP is hit, using High/Low to catch intra-candle price movements"""
        strategy = self.strategies[symbol]
        position = self.open_positions[symbol]
        
        # Get price range for this candle
        current = strategy.data.row(data_idx)
        high = current[strategy.colIdx['High']]
        low = current[strategy.colIdx['Low']]
        
        # Get SL/TP
        sl = position.get('sl')
        tp = position.get('tp')
        
        # Check SL/TP hits
        if position['type'] == 'buy':
            if sl is not None and low <= sl:
                print(f"SL hit for {symbol} BUY: Low={low}, SL={sl}")
                position['exit_price'] = sl  # Use actual SL price
                self._close_position(symbol, current[strategy.colIdx['Date_Time']], data_idx)
                return True
                
            if tp is not None and high >= tp:
                print(f"TP hit for {symbol} BUY: High={high}, TP={tp}")
                position['exit_price'] = tp  # Use actual TP price
                self._close_position(symbol, current[strategy.colIdx['Date_Time']], data_idx)
                return True
        else:  # sell position
            if sl is not None and high >= sl:
                print(f"SL hit for {symbol} SELL: High={high}, SL={sl}")
                position['exit_price'] = sl
                self._close_position(symbol, current[strategy.colIdx['Date_Time']], data_idx)
                return True
                
            if tp is not None and low <= tp:
                print(f"TP hit for {symbol} SELL: Low={low}, TP={tp}")
                position['exit_price'] = tp
                self._close_position(symbol, current[strategy.colIdx['Date_Time']], data_idx)
                return True
                
        return False

# ---------------------------------------------------------------------------------------------------------------- #

    def _show_position_status(self):
        """Display status of all open positions"""
        if not self.open_positions:
            return
            
        print("\n=== OPEN POSITIONS STATUS ===")
        for sym, pos in self.open_positions.items():
            strategy = self.strategies[sym]
            
            # Find latest price
            latest_idx = min(len(strategy.data) - 1, strategy.data.height - 1)
            latest = strategy.data.row(latest_idx)
            current_price = latest[strategy.colIdx['Close']]
            
            # Calculate P&L
            if pos['type'] == 'buy':
                pl_pct = (current_price - pos['entry_price']) / pos['entry_price'] * 100
            else:
                pl_pct = (pos['entry_price'] - current_price) / pos['entry_price'] * 100
            
            # SL/TP distances
            sl_dist = abs(current_price - pos.get('sl', 0)) / current_price * 100 if pos.get('sl') else 0
            tp_dist = abs(current_price - pos.get('tp', 0)) / current_price * 100 if pos.get('tp') else 0
            
            # Get holding period
            entry_time = pos['entry_time']
            latest_time = latest[strategy.colIdx['Date_Time']]
            days_held = (latest_time - entry_time).days if hasattr(latest_time, 'days') else 0
            
            print(f"{sym}: {pos['type'].upper()} @ {pos['entry_price']:.4f}, Current: {current_price:.4f}, P/L: {pl_pct:.2f}%")
            if pos.get('sl'):
                print(f"  SL: {pos['sl']:.4f} ({sl_dist:.2f}% away)", end="")
            if pos.get('tp'):
                print(f", TP: {pos['tp']:.4f} ({tp_dist:.2f}% away)")
            print(f"  Held for: {days_held} days")
        print("===========================\n")

# ---------------------------------------------------------------------------------------------------------------- #

    def run_backtest(self):
        """Run the portfolio backtest with proper integration of strategy signals"""
        print(f"Starting portfolio backtest with {len(self.timeline)} timestamps...")
        
        # Sample the timeline if needed
        sample_rate = 300
        sampled_timeline = self.timeline[::sample_rate]
        
        # Initialize tracking variables
        start_time = time.time()
        last_update_time = start_time
        last_trades_count = 0
        prev_date = None
        
        # Record initial allocation
        start_date = self.timeline[0] if self.timeline else datetime.now()
        self.allocation_history.append((start_date, self.allocations.copy()))
        self._rebalance_portfolio(start_date)
        self.last_rebalance_date = start_date
        
        # Process each timestamp
        for i, current_time in enumerate(sampled_timeline):
            try:
                current_date = current_time.date()
                
                # Update daily tracking if date changed
                if prev_date is None or current_date > prev_date:
                    self._record_daily_returns(current_date)
                    prev_date = current_date
                
                # Synchronize instruments at current timestamp
                indices = self._synchronize_data(current_time)
                if not indices:
                    continue
                
                # FIRST: Process exits (close existing positions if needed)
                for symbol in list(self.open_positions.keys()):
                    if symbol in indices:
                        data_idx = indices[symbol]
                        strategy = self.strategies[symbol]
                        position = self.open_positions[symbol]
                        
                        # 1. Check direct SL/TP hits first
                        if self._check_sl_tp_hit(symbol, data_idx):
                            continue  # Position closed, no need to check other exit conditions
                            
                        # 2. Let the strategy decide if position should be closed
                        # Temporarily inject our position into strategy for signal generation
                        original_positions = strategy.positions.copy() if hasattr(strategy, 'positions') else []
                        strategy.positions = [position.copy()]  # Inject our position
                        
                        try:
                            strategy.check_exit_conditions(data_idx)
                            # If strategy removed the position, it's a close signal
                            if len(strategy.positions) == 0:
                                self._close_position(symbol, current_time, data_idx)
                            else:
                                # Update our position with any changes from strategy (like updated SL/TP)
                                updated_pos = strategy.positions[0]
                                if 'sl' in updated_pos and updated_pos['sl'] != position['sl']:
                                    position['sl'] = updated_pos['sl']
                                if 'tp' in updated_pos and updated_pos['tp'] != position['tp']:
                                    position['tp'] = updated_pos['tp']
                                    
                                # Allow trailing stops to be updated
                                if hasattr(strategy, 'update_trailing_stop'):
                                    strategy.update_trailing_stop(data_idx)
                                    # Capture updated stops
                                    if len(strategy.positions) > 0:
                                        position['sl'] = strategy.positions[0].get('sl', position['sl'])
                                
                        finally:
                            # Always restore original positions
                            strategy.positions = original_positions
                
                # SECOND: Process new entries
                for symbol, data_idx in indices.items():
                    # Skip if we already have an open position
                    if symbol in self.open_positions:
                        continue
                        
                    strategy = self.strategies[symbol]
                    
                    # Let strategy decide if it wants to enter
                    # Save original state
                    original_positions = strategy.positions.copy() if hasattr(strategy, 'positions') else []
                    original_open_method = None
                    
                    if hasattr(strategy, 'open_position_n'):
                        original_open_method = strategy.open_position_n
                        
                        # Create capture function for new positions
                        def capture_position(trade_type, idx, sl=None, tp=None):
                            # This will be called when strategy wants to open a position
                            nonlocal strategy, symbol, current_time, data_idx
                            current = strategy.data.row(idx)
                            
                            # Get position details
                            entry_price = current[strategy.colIdx['Close']]
                            position_size = strategy.get_position_size(idx)
                            
                            # Apply portfolio allocation weight
                            adjusted_size = position_size * self.allocations.get(symbol, 1.0)
                            
                            # Ensure SL/TP are set
                            final_sl = sl
                            final_tp = tp
                            
                            if final_sl is None and hasattr(strategy, 'stop_loss'):
                                if trade_type == 'buy':
                                    final_sl = entry_price * (1 - strategy.stop_loss)
                                else:
                                    final_sl = entry_price * (1 + strategy.stop_loss)
                                    
                            if final_tp is None and hasattr(strategy, 'take_profit'):
                                if trade_type == 'buy':
                                    final_tp = entry_price * (1 + strategy.take_profit)
                                else:
                                    final_tp = entry_price * (1 - strategy.take_profit)
                            
                            # Open the position through portfolio manager
                            print(f"New {trade_type} signal for {symbol} at {current_time}")
                            self._open_position(
                                symbol=symbol,
                                trade_type=trade_type,
                                entry_price=entry_price,
                                position_size=adjusted_size,
                                timestamp=current_time,
                                sl=final_sl,
                                tp=final_tp
                            )
                        
                        # Replace with our capture function
                        strategy.open_position_n = capture_position
                    
                    try:
                        # Call strategy's entry condition checker
                        strategy.check_entry_conditions(data_idx)
                    finally:
                        # Restore original methods
                        if original_open_method:
                            strategy.open_position_n = original_open_method
                        strategy.positions = original_positions
                
                # Check for rebalancing
                if self._should_rebalance(current_date):
                    self._rebalance_portfolio(current_date)
                
                # Print progress updates
                current_time_secs = time.time()
                if current_time_secs - last_update_time >= 5:
                    # Progress reporting code
                    progress = (i / len(sampled_timeline)) * 100
                    elapsed = current_time_secs - start_time
                    estimated_total = elapsed / (progress / 100) if progress > 0 else 0
                    remaining = estimated_total - elapsed
                    trades_diff = self.total_trades - last_trades_count
                    last_trades_count = self.total_trades
                    
                    print(f"Progress: {progress:.1f}% | Time: {elapsed:.1f}s / {estimated_total:.1f}s | ETA: {remaining:.1f}s | Capital: {self.current_capital:.2f} | Positions: {len(self.open_positions)} | Trades: {self.total_trades} | +{trades_diff} new trades")
                    last_update_time = current_time_secs
                    
                    # Show position status
                    if len(self.open_positions) > 0 and i % 1000 == 0:
                        self._show_position_status()
                
            except Exception as e:
                print(f"Error processing timestamp {current_time}: {e}")
                import traceback
                traceback.print_exc()
        
        # Calculate final performance
        self._calculate_performance_metrics()
        
        # Log final results
        print("\nBacktest completed!")
        print(f"Final capital: {self.current_capital}")
        print(f"Return: {(self.current_capital / self.initial_capital - 1) * 100:.2f}%")
        print(f"Total trades: {self.total_trades}")
        
        return self.portfolio_stats
        

# ---------------------------------------------------------------------------------------------------------------- #