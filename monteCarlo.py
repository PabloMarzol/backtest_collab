## Montecarlo
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from typing import Union, List

# ---------------------------------------------------------------------- #
def montecarlo_simulation(
    ohlc: Union[pl.DataFrame, List[pl.DataFrame]], start_index: int = 0, seed = None
):  
    assert start_index >= 0
    
    np.random.seed(seed)
    
    if isinstance(ohlc, list):
        time_index = ohlc[0].get_column("Date_Time").to_numpy()
        for mkt in ohlc:
            assert np.all(time_index == mkt.get_column("Date_Time").to_numpy())
        n_markets = len(ohlc)
    else:
        n_markets = 1
        time_index = ohlc.get_column("Date_Time").to_numpy()
        ohlc = [ohlc]
        
    n_bars = len(ohlc[0])
    
    perm_index = start_index + 1
    perm_n = n_bars - perm_index
    
    start_bar = np.empty((n_markets, 4))
    relative_open = np.empty((n_markets, perm_n))
    relative_high = np.empty((n_markets, perm_n))
    relative_low = np.empty((n_markets, perm_n))
    relative_close = np.empty((n_markets, perm_n))
    
    for mkt_i, reg_bars in enumerate(ohlc):
        # Convert to numpy for calculations
        log_open = np.log(reg_bars.get_column("Open").to_numpy())
        log_high = np.log(reg_bars.get_column("High").to_numpy())
        log_low = np.log(reg_bars.get_column("Low").to_numpy())
        log_close = np.log(reg_bars.get_column("Close").to_numpy())
        
        # Store start bar
        start_bar[mkt_i] = [log_open[start_index], log_high[start_index], 
                           log_low[start_index], log_close[start_index]]
        
        # Calculate relative values
        # Open relative to last Close
        r_o = np.zeros_like(log_open)
        r_o[1:] = log_open[1:] - log_close[:-1]
        
        r_h = log_high - log_open  # High relative to Open
        r_l = log_low - log_open   # Low relative to Open
        r_c = log_close - log_open # Close relative to Open
        
        relative_open[mkt_i] = r_o[perm_index:]
        relative_high[mkt_i] = r_h[perm_index:]
        relative_low[mkt_i] = r_l[perm_index:]
        relative_close[mkt_i] = r_c[perm_index:]
    
    idx = np.arange(perm_n)
    
    # Shuffle intrabar relative values
    perm1 = np.random.permutation(idx)
    relative_high = relative_high[:, perm1]
    relative_low = relative_low[:, perm1]
    relative_close = relative_close[:, perm1]
    
    # Shuffle last Close to Open (gaps) separately
    perm2 = np.random.permutation(idx)
    relative_open = relative_open[:, perm2]
    
    # Create permutation from relative prices
    perm_ohlc = []
    for mkt_i, reg_bars in enumerate(ohlc):
        perm_bars = np.zeros((n_bars, 4))
        
        # Copy over real data before start index
        perm_bars[:start_index+1, 0] = np.log(reg_bars.get_column("Open").to_numpy()[:start_index+1])
        perm_bars[:start_index+1, 1] = np.log(reg_bars.get_column("High").to_numpy()[:start_index+1])
        perm_bars[:start_index+1, 2] = np.log(reg_bars.get_column("Low").to_numpy()[:start_index+1])
        perm_bars[:start_index+1, 3] = np.log(reg_bars.get_column("Close").to_numpy()[:start_index+1])
        
        for i in range(perm_index, n_bars):
            k = i - perm_index
            perm_bars[i, 0] = perm_bars[i - 1, 3] + relative_open[mkt_i][k]  # Open relative to previous Close
            perm_bars[i, 1] = perm_bars[i, 0] + relative_high[mkt_i][k]      # High relative to Open
            perm_bars[i, 2] = perm_bars[i, 0] + relative_low[mkt_i][k]       # Low relative to Open
            perm_bars[i, 3] = perm_bars[i, 0] + relative_close[mkt_i][k]     # Close relative to Open
        
        # Convert back to regular prices from log prices
        perm_bars = np.exp(perm_bars)
        
        # Create a Polars DataFrame from the numpy array
        perm_df = pl.DataFrame({
            "Date_Time": time_index,
            "Open": perm_bars[:, 0],
            "High": perm_bars[:, 1],
            "Low": perm_bars[:, 2],
            "Close": perm_bars[:, 3]
        })
        
        perm_ohlc.append(perm_df)
    
    if n_markets > 1:
        return perm_ohlc
    else:
        return perm_ohlc[0]

# ---------------------------------------------------------------------- #    
    
def plot_montecarlo_results(original_df, permuted_df, n_to_plot=5):


    plt.figure(figsize=(14, 8))
    plt.style.use("dark_background")
    # Plot the original data
    plt.plot(
        original_df.get_column("Date_Time"), 
        original_df.get_column("Close"),
        color="cyan", 
        linewidth=1, 
        label="Original"
    )
    
    # If we have a single permutation DataFrame
    if not isinstance(permuted_df, list):
        permuted_df = [permuted_df]
    
    # Plot up to n_to_plot permutations
    colors = plt.cm.tab10(np.linspace(0, 1, min(len(permuted_df), n_to_plot)))
    for i, perm_df in enumerate(permuted_df[:n_to_plot]):
        plt.plot(
            perm_df.get_column("Date_Time"), 
            perm_df.get_column("Close"),
            linestyle="--", 
            color=colors[i], 
            alpha=0.7, 
            linewidth=1,
            label=f"Permutation {i+1}"
        )
    
    # Formatting
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.title("Monte Carlo Price Simulations", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    
    # Format dates on x-axis if index is datetime
    if isinstance(original_df.get_column("Date_Time")[0], (datetime, np.datetime64)):
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.gca().xaxis.set_major_locator(mdates.WeekdayLocator(interval=4))
        plt.gcf().autofmt_xdate()
    
    plt.tight_layout()
    plt.show()
    

# ---------------------------------------------------------------------- #

def change_timeframe(data: pl.DataFrame, time_frame: str) -> pl.DataFrame:
    
    df = data.group_by_dynamic(
        index_column = "Date_Time", 
        every = time_frame, 
        closed = "left"
    ).agg([
        pl.col("Open").first(),
        pl.col("High").max(),
        pl.col("Low").min(),
        pl.col("Close").last()
    ])

    return df




