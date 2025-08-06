"""
BENCHMARK TICKERS

Instrument	Yahoo Finance Ticker
AUD/USD	AUDUSD=X
EUR/AUD	EURAUD=X
FRA40	^FCHI
GBP/NZD	GBPNZD=X
NAS100	^NDX
SPX500	^GSPC
UK100	^FTSE
US30	^DJI
XAU/USD	GC=F

# ---------------------------------------------------------- #
# ---------------------------------------------------------- #

***** AR_Strategy *******
portfolio_params = {
    'FX': {
        'fee_pct': 0.00002,
        'atr_period': 27,
        'bear_buy_rsi': 25,
        'bear_sell_rsi': 81,
        'bull_buy_rsi': 46,
        'bull_sell_rsi': 95,
        'offset_tick': 0.56,
        'rsi_period': 16,
        'stop_loss': 0.0012,
        'take_profit': 0.0014,
        'trailing_limit': 0.0005,
        'trend_rsi_period': 28
    },
    'Indices': {
        'fee_pct': 0.00007,
        'atr_period': 27,
        'bear_buy_rsi': 25,
        'bear_sell_rsi': 81,
        'bull_buy_rsi': 46,
        'bull_sell_rsi': 95,
        'offset_tick': 0.56,
        'rsi_period': 16,
        'stop_loss': 0.0022,
        'take_profit': 0.004,
        'trailing_limit': 0.001,
        'trend_rsi_period': 28
    },
    'Metals': {
        'fee_pct': 0.00001,
        'atr_period': 27,
        'bear_buy_rsi': 25,
        'bear_sell_rsi': 81,
        'bull_buy_rsi': 46,
        'bull_sell_rsi': 95,
        'offset_tick': 0.56,
        'rsi_period': 16,
        'stop_loss': 0.001,
        'take_profit': 0.002,
        'trailing_limit': 0.0007,
        'trend_rsi_period': 28
    }
}

# ---------------------------------------------------------- #
# ---------------------------------------------------------- #

***** Doji_Strategy ******

Averaged parameters FX: {
    'ema_length': 10,  
    'stop_length_long': 3,
    "stop_length_short": 5,
    "regime_filter": 0.0004,
    'tr_length': 11, 
    'atr_length': 44
}


Averaged parameters Indexs: {
    'ema_length': 67, 
    'stop_length_long': 26, 
    'stop_length_short': 7, 
    'regime_filter': 0.0006,
    'time_threshold': 6,
    'tr_length': 2, 
    'atr_length': 34
    
}



# ---------------------------------------------------------- #
# ---------------------------------------------------------- #

***** Hawkes_Strategy ******
Averaged parameters 5m: {
    'kappa': 0.552598, 
    'atr_lookback': 297, 
    'quantile_lookback': 27
}

Averaged parameters 3m: {
    'kappa': 0.517664, 
    'atr_lookback': 251, 
    'quantile_lookback': 97
}

Averaged parameters 2m: {
    'kappa': 0.778944, 
    'atr_lookback': 195, 
    'quantile_lookback': 114
}




# ---------------------------------------------------------- #
# ---------------------------------------------------------- #

US-Indicies
Averaged parameters: {
    'fast_length': 16, 
    'slow_length': 59
}
Maximum drawdown found: -3.2275%


FX-Pairs
Averaged parameters: {
    'fast_length': 13, 
    'slow_length': 57
}
Maximum drawdown found: -3.9803%
Averaged parameters: {
    'fast_length': 16, 
    'slow_length': 63
}
Maximum drawdown found: -3.6221%


Crypto
Best parameters: {
    'fast_length': 26, 
    'slow_length': 21
}
Best Sharpe: 4.116

Averaged parameters: {
    'fast_length': 28, 
    'slow_length': 49
}
Maximum drawdown found: -54.5910%




























































"""

