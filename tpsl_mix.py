import polars as pl
import numpy as np
from datetime import datetime

class TPSLMixin:
    """Mixin class for advanced TP/SL logic extracted from the MT5SignalExecutor"""
    
    def setup_tp_sl_parameters(self, 
                              risk_percent=2.0, 
                              trailing_stop_enabled=True,
                              trailing_activation_pct=0.5,
                              risk_reward_ratio=2.0,
                              use_pivot_stops=True):
        """
        Initialize TP/SL parameters
        
        Args:
            risk_percent: Percentage of account to risk per trade
            trailing_stop_enabled: Whether to use trailing stops
            trailing_activation_pct: % of target reached to activate trailing
            risk_reward_ratio: Target risk:reward ratio
            use_pivot_stops: Use pivot points for stop placement
        """
        self.risk_percent = risk_percent
        self.trailing_stop_enabled = trailing_stop_enabled
        self.trailing_activation_pct = trailing_activation_pct
        self.risk_reward_ratio = risk_reward_ratio
        self.use_pivot_stops = use_pivot_stops
        
        # Initialize trailing stop tracking
        self.trailing_active = False
        self.trailing_stop_level = None
        
        # Symbol-specific parameters for TP/SL distances
        self.instrument_settings = {
            # Symbol: {"min_profit_pct": x, "trailing_pct": y}
            "XAUUSD": {"min_profit_pct": 1.0, "trailing_pct": 0.5},
            "NAS100": {"min_profit_pct": 0.5, "trailing_pct": 0.25},
            "US30": {"min_profit_pct": 0.5, "trailing_pct": 0.25},
            "US500": {"min_profit_pct": 0.5, "trailing_pct": 0.25},
            "FRA40": {"min_profit_pct": 0.5, "trailing_pct": 0.25},
            "UK100": {"min_profit_pct": 0.5, "trailing_pct": 0.25},
            "EURUSD": {"min_profit_pct": 0.3, "trailing_pct": 0.15},
            "GBPUSD": {"min_profit_pct": 0.3, "trailing_pct": 0.15},
            "AUDUSD": {"min_profit_pct": 0.3, "trailing_pct": 0.15},
            "USDCAD": {"min_profit_pct": 0.3, "trailing_pct": 0.15},
            "default": {"min_profit_pct": 0.5, "trailing_pct": 0.25}
        }
    
    def calculate_tp_sl_levels(self, current_price, symbol, direction, i):
        """
        Calculate TP and SL levels based on price action and risk parameters
        
        Args:
            current_price: Current price
            symbol: Trading symbol
            direction: "buy" or "sell"
            i: Current index in the data
            
        Returns:
            tuple: (stop_level, target_level, initial_risk)
        """
        # Get ATR if available, otherwise calculate basic volatility
        atr = None
        if hasattr(self, 'data') and 'atr' in self.data.columns:
            atr = self.data["atr"][i]
        
        # If ATR is None, calculate a basic volatility measure
        if atr is None:
            if hasattr(self, 'data'):
                lookback = 14  # Default ATR period
                high_low_range = (self.data["High"][max(0, i-lookback):i+1] - 
                                 self.data["Low"][max(0, i-lookback):i+1]).mean()
                atr = float(high_low_range)
            else:
                # Fallback if no data available
                atr = current_price * 0.01  # 1% of price
        
        # Get settings for this symbol
        symbol_settings = self.instrument_settings.get(
            symbol if symbol in self.instrument_settings else "default"
        )
        
        # Calculate base stop loss distance (ATR-based)
        stop_distance = atr * 1.5  # Default 1.5x ATR
        
        # Calculate initial SL and TP levels
        if direction == "buy":
            stop_level = current_price - stop_distance
            
            # Try to use pivot lows if enabled
            if self.use_pivot_stops and hasattr(self, 'data') and 'last_pivot_low' in self.data.columns:
                pivot_low = self.data["last_pivot_low"][i]
                if pivot_low is not None:
                    pivot_stop = float(pivot_low) - (0.1 * atr)  # Small buffer below pivot
                    
                    # Use pivot stop if it's not too far (would create too much risk)
                    max_risk_distance = current_price * (self.risk_percent / 100)
                    if (current_price - pivot_stop) <= max_risk_distance:
                        stop_level = pivot_stop
            
            # Calculate take profit based on risk:reward ratio
            risk = current_price - stop_level
            target_level = current_price + (risk * self.risk_reward_ratio)
            
        else:  # sell
            stop_level = current_price + stop_distance
            
            # Try to use pivot highs if enabled
            if self.use_pivot_stops and hasattr(self, 'data') and 'last_pivot_high' in self.data.columns:
                pivot_high = self.data["last_pivot_high"][i]
                if pivot_high is not None:
                    pivot_stop = float(pivot_high) + (0.1 * atr)  # Small buffer above pivot
                    
                    # Use pivot stop if it's not too far (would create too much risk)
                    max_risk_distance = current_price * (self.risk_percent / 100)
                    if (pivot_stop - current_price) <= max_risk_distance:
                        stop_level = pivot_stop
            
            # Calculate take profit based on risk:reward ratio
            risk = stop_level - current_price
            target_level = current_price - (risk * self.risk_reward_ratio)
        
        # Ensure stop distance is not too small
        min_stop_distance = current_price * 0.002  # Minimum 0.2% of price
        if abs(current_price - stop_level) < min_stop_distance:
            if direction == "buy":
                stop_level = current_price - min_stop_distance
            else:
                stop_level = current_price + min_stop_distance
            
            # Recalculate target based on risk:reward ratio
            if direction == "buy":
                risk = current_price - stop_level
                target_level = current_price + (risk * self.risk_reward_ratio)
            else:
                risk = stop_level - current_price
                target_level = current_price - (risk * self.risk_reward_ratio)
        
        # Calculate initial risk
        initial_risk = abs(current_price - stop_level)
        
        return stop_level, target_level, initial_risk
    
    def apply_trailing_stop(self, position, current_price, high_price, low_price):
        """
        Apply trailing stop logic to an active position
        
        Args:
            position: Dict containing position details
            current_price: Current market price
            high_price: Current bar's high
            low_price: Current bar's low
            
        Returns:
            tuple: (should_exit, new_stop_level, exit_reason)
        """
        if not self.trailing_stop_enabled:
            # Check regular stop loss
            if (position['type'] == 'buy' and low_price <= position['stop_level']) or \
               (position['type'] == 'sell' and high_price >= position['stop_level']):
                return True, position['stop_level'], 'stop_loss'
            
            # Check take profit
            if (position['type'] == 'buy' and high_price >= position['target_level']) or \
               (position['type'] == 'sell' and low_price <= position['target_level']):
                return True, position['target_level'], 'take_profit'
                
            return False, position['stop_level'], None
        
        # Get symbol
        symbol = position.get('symbol', 'default')
        
        # Get profit
        entry_price = position['entry_price']
        if position['type'] == 'buy':
            profit_pct = (high_price - entry_price) / entry_price * 100
        else:
            profit_pct = (entry_price - low_price) / entry_price * 100
        
        # Get settings for this symbol
        symbol_settings = self.instrument_settings.get(
            symbol if symbol in self.instrument_settings else "default"
        )
        min_profit_pct = symbol_settings["min_profit_pct"]
        trailing_pct = symbol_settings["trailing_pct"]
        
        # Update highest profit reached
        position['highest_profit'] = max(
            position.get('highest_profit', 0),
            profit_pct
        )
        
        # Check if we've reached the trailing stop activation threshold
        if not self.trailing_active:
            target_level = position['target_level']
            
            # Calculate percent progress toward target
            if position['type'] == 'buy':
                profit_so_far = high_price - entry_price
                target_profit = target_level - entry_price
                
                if target_profit > 0:
                    progress = profit_so_far / target_profit
                    
                    if progress >= self.trailing_activation_pct:
                        self.trailing_active = True
                        # Initialize trailing stop level
                        self.trailing_stop_level = max(
                            position['stop_level'],
                            entry_price - position['initial_risk'] * 0.5  # Half of initial risk
                        )
            else:  # sell
                profit_so_far = entry_price - low_price
                target_profit = entry_price - target_level
                
                if target_profit > 0:
                    progress = profit_so_far / target_profit
                    
                    if progress >= self.trailing_activation_pct:
                        self.trailing_active = True
                        # Initialize trailing stop level
                        self.trailing_stop_level = min(
                            position['stop_level'],
                            entry_price + position['initial_risk'] * 0.5  # Half of initial risk
                        )
        
        # Update trailing stop if active
        if self.trailing_active:
            if position['type'] == 'buy':
                # New trailing stop would be a percentage of the move from entry
                new_stop = high_price - (position['initial_risk'] * 0.5)
                # Only move the stop up, never down
                if new_stop > self.trailing_stop_level:
                    self.trailing_stop_level = new_stop
                
                # Check if trailing stop hit
                if low_price <= self.trailing_stop_level:
                    self.trailing_active = False
                    return True, self.trailing_stop_level, 'trailing_stop'
            
            else:  # sell
                # New trailing stop would be a percentage of the move from entry
                new_stop = low_price + (position['initial_risk'] * 0.5)
                # Only move the stop down, never up
                if new_stop < self.trailing_stop_level:
                    self.trailing_stop_level = new_stop
                
                # Check if trailing stop hit
                if high_price >= self.trailing_stop_level:
                    self.trailing_active = False
                    return True, self.trailing_stop_level, 'trailing_stop'
        
        # Check regular stop/target if trailing not activated or not hit
        if not self.trailing_active:
            if (position['type'] == 'buy' and low_price <= position['stop_level']) or \
               (position['type'] == 'sell' and high_price >= position['stop_level']):
                return True, position['stop_level'], 'stop_loss'
            
            if (position['type'] == 'buy' and high_price >= position['target_level']) or \
               (position['type'] == 'sell' and low_price <= position['target_level']):
                return True, position['target_level'], 'take_profit'
        
        return False, position['stop_level'] if not self.trailing_active else self.trailing_stop_level, None
    
    def calculate_position_size(self, i, stop_level, entry_price, direction, symbol='default'):
        """
        Calculate position size based on risk management rules
        
        Args:
            i: Current bar index
            stop_level: Stop loss price
            entry_price: Entry price
            direction: "buy" or "sell"
            symbol: Trading symbol
            
        Returns:
            float: Position size
        """
        # Calculate risk amount (% of account balance)
        risk_amount = self.initial_balance * (self.risk_percent / 100)
        
        # Calculate stop loss distance in price terms
        sl_distance = abs(entry_price - stop_level)
        
        # Avoid division by zero
        if sl_distance <= 0:
            sl_distance = entry_price * 0.01  # Default 1% of price
        
        # Calculate position size
        position_size = risk_amount / sl_distance
        
        # Apply symbol-specific adjustments
        if entry_price > 1000.0:  # For indices/high-priced assets
            position_size = max(position_size, 10.0)  # Minimum size
        else:  # For forex
            position_size = min(position_size, 150_000)  # Cap size for FX
        
        # Apply volatility adjustment if we have the data
        if hasattr(self, 'data') and all(x in self.data.columns for x in ["price_vol", "mean_vol"]):
            price_vol = self.data["price_vol"][i]
            mean_vol = self.data["mean_vol"][i]
            
            # Avoid division by zero
            price_vol = max(price_vol, 0.00001)
            
            # Volatility adjustment
            vol_ratio = float(mean_vol) / float(price_vol)
            vol_adjustment = max(min(vol_ratio, 1.5), 0.5)
            
            position_size *= vol_adjustment
        
        return float(round(position_size, 2))
    
    def open_position_with_tp_sl(self, position_type, i, entry_price=None, size=None, symbol='default'):
        """
        Enhanced position opening with TP/SL logic
        
        Args:
            position_type: "buy" or "sell"
            i: Current bar index
            entry_price: Optional entry price, defaults to current close
            size: Optional position size, will be calculated if not provided
            symbol: Trading symbol
            
        Returns:
            dict: Position details
        """
        if entry_price is None:
            entry_price = float(self.data["Close"][i])
        
        # Calculate TP/SL levels
        stop_level, target_level, initial_risk = self.calculate_tp_sl_levels(
            entry_price, symbol, position_type, i
        )
        
        # Calculate position size if not provided
        if size is None:
            size = self.calculate_position_size(i, stop_level, entry_price, position_type, symbol)
        
        # Calculate entry fee
        entry_fee = entry_price * size * self.fee_pct
        
        # Create position dictionary with enhanced TP/SL info
        position = {
            'type': position_type,
            'entry_price': entry_price,
            'entry_time': self.data["Date_Time"][i] if "Date_Time" in self.data.columns else i,
            'entry_idx': i,
            'size': size,
            'entry_fee': entry_fee,
            'stop_level': stop_level,
            'target_level': target_level,
            'initial_risk': initial_risk,
            'highest_profit': 0.0,  # For trailing stop tracking
            'symbol': symbol,
            'trailing_active': False
        }
        
        # Add to positions list
        self.positions.append(position)
        
        # Reset trailing stop state for this new position
        self.trailing_stop_level = None
        self.trailing_active = False
        
        return position