import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

# --------------- PORTFOLIO OPTIMIZATION FUNCTIONS --------------- #

def risk_adjusted_allocation(summary_df, total_capital=100_000, 
                          min_sharpe=0.1, max_allocation=0.25,
                          sharpe_weight=2.0, return_weight=1.0, drawdown_weight=1.5):
    """Allocate capital based on risk-adjusted metrics"""
    # Filter instruments with sufficient Sharpe ratio
    filtered_df = summary_df.filter(pl.col("Sharpe") >= min_sharpe)
    
    if filtered_df.height == 0:
        print("No instruments meet the minimum Sharpe ratio threshold")
        # Create empty dataframe with appropriate structure
        tickers = summary_df["Ticker"].to_list()
        zero_values = [0.0] * len(tickers)
        return pl.DataFrame({
            "Ticker": tickers,
            "Capital": zero_values,
            "Weight": zero_values,
            "Score": zero_values
        })
    
    # Calculate risk-adjusted score
    filtered_df = filtered_df.with_columns([
        (pl.col("Sharpe") * sharpe_weight + 
         pl.col("Return (%)") * return_weight / 100 - 
         pl.col("Max_Drawdown").abs() * drawdown_weight).alias("score")
    ])
    
    # Ensure positive scores - FIXED THIS LINE
    filtered_df = filtered_df.with_columns([
        pl.when(pl.col("score") < 0).then(0).otherwise(pl.col("score")).alias("score")
    ])
    
    # Calculate total score and weights
    total_score = filtered_df["score"].sum()
    
    if total_score == 0:
        print("All scores are zero or negative")
        # Create zero allocation
        tickers = filtered_df["Ticker"].to_list()
        zero_values = [0.0] * len(tickers)
        return pl.DataFrame({
            "Ticker": tickers,
            "Capital": zero_values,
            "Weight": zero_values,
            "Score": zero_values
        })
    
    # Calculate initial weights
    filtered_df = filtered_df.with_columns([
        (pl.col("score") / total_score).alias("weight")
    ])
    
    # Apply maximum allocation constraint and normalize
    weights = filtered_df["weight"].to_list()  
    tickers = filtered_df["Ticker"].to_list()  
    scores = filtered_df["score"].to_list()    
    
    # Cap weights at max_allocation
    for i in range(len(weights)):
        if weights[i] > max_allocation:
            weights[i] = max_allocation
    
    # Normalize to ensure sum is 1.0
    total_weight = sum(weights)
    if total_weight > 0:
        weights = [w / total_weight for w in weights]
    
    # Calculate capital allocation
    capital = [w * total_capital for w in weights]
    
    # Create allocation DataFrame
    allocation_df = pl.DataFrame({
        "Ticker": tickers,
        "Weight": weights,
        "Capital": capital,
        "Score": scores
    })
    
    return allocation_df.sort("Weight", descending=True)

def hrp_allocation(returns_matrix, summary_df, total_capital = 100_000, min_sharpe=0.5):
    """Allocate capital using Hierarchical Risk Parity method"""
    # Filter instruments with sufficient Sharpe ratio
    filtered_summary = summary_df.filter(pl.col("Sharpe") >= min_sharpe)
    tickers = filtered_summary["Ticker"].to_list()
    
    if not tickers:
        print("No instruments meet the minimum Sharpe ratio threshold")
        # Create empty dataframe with appropriate structure
        original_tickers = summary_df["Ticker"].to_list()
        zero_values = [0.0] * len(original_tickers)
        return pl.DataFrame({
            "Ticker": original_tickers,
            "Capital": zero_values,
            "Weight": zero_values,
            "Cluster": [1] * len(original_tickers)  # Default cluster
        })
    
    # Clean ticker names before selecting columns
    clean_tickers = [ticker.replace('.csv', '') for ticker in tickers]
    
    # Get available columns in returns_matrix
    available_columns = [col for col in returns_matrix.columns if col != 'date']
    
    # Filter tickers to only include those that exist in returns_matrix
    valid_tickers = [ticker for ticker in clean_tickers if ticker in available_columns]
    
    if not valid_tickers:
        print("No valid tickers found in returns matrix after filtering for Sharpe ratio")
        original_tickers = summary_df["Ticker"].to_list()
        zero_values = [0.0] * len(original_tickers)
        return pl.DataFrame({
            "Ticker": original_tickers,
            "Capital": zero_values,
            "Weight": zero_values,
            "Cluster": [1] * len(original_tickers)  # Default cluster
        })
    
    # Extract returns for selected tickers
    returns_df = returns_matrix.select(['date'] + valid_tickers)
    
    # Convert to pandas for correlation calculation
    returns_pd = returns_df.to_pandas().set_index('date')
    
    # Calculate correlation matrix
    corr_matrix = returns_pd.corr(method='pearson').fillna(0)
    
    # Convert correlation to distance
    dist_matrix = np.sqrt(0.5 * (1 - corr_matrix))
    
    # Perform hierarchical clustering
    link = linkage(squareform(dist_matrix), 'single')
    
    # Get clusters
    clusters = fcluster(link, 0.7, criterion='distance')
    
    # Get risk metrics for each ticker
    risk_metrics = {}
    for clean_ticker, orig_ticker in zip(valid_tickers, [t for t in tickers if t.replace('.csv', '') in valid_tickers]):
        # Use inverse of max drawdown as risk measure
        instrument_data = summary_df.filter(pl.col("Ticker") == orig_ticker)
        risk = instrument_data["Max_Drawdown"].abs().item() + 0.001  # Add small constant
        risk_metrics[clean_ticker] = 1 / risk
    
    # Create DataFrame for allocation
    allocation_data = {
        'ticker': valid_tickers,
        'cluster': clusters,
        'inv_risk': [risk_metrics[t] for t in valid_tickers]
    }
    allocation_df = pd.DataFrame(allocation_data)
    
    # Normalize within clusters
    cluster_sums = allocation_df.groupby('cluster')['inv_risk'].sum()
    allocation_df['cluster_weight'] = allocation_df.apply(
        lambda row: row['inv_risk'] / cluster_sums[row['cluster']], axis=1
    )
    
    # Distribute weights among clusters (equal weight to clusters)
    n_clusters = len(cluster_sums)
    cluster_weight = 1.0 / n_clusters
    
    # Calculate final weights
    allocation_df['final_weight'] = allocation_df.apply(
        lambda row: row['cluster_weight'] * cluster_weight, axis=1
    )
    
    # Map back to original ticker names with .csv extension for consistency
    ticker_mapping = {clean: orig for clean, orig in zip(valid_tickers, [t for t in tickers if t.replace('.csv', '') in valid_tickers])}
    
    # Create output DataFrame
    hrp_allocation = pl.DataFrame({
        "Ticker": [ticker_mapping.get(t, t) for t in allocation_df['ticker'].values],
        "Cluster": allocation_df['cluster'].values,
        "Weight": allocation_df['final_weight'].values,
        "Capital": allocation_df['final_weight'].values * total_capital
    })
    
    return hrp_allocation.sort("Weight", descending=True)


def simulate_portfolio_performance(returns_matrix, allocation_df, method_name="Allocation"):
    """Simulate portfolio performance based on allocation - completely rewritten to avoid column reference issues"""
    
    
    # Clean ticker names in allocation DataFrame to ensure they match the returns_matrix columns
    allocation_df = allocation_df.with_columns([
        pl.col("Ticker").str.replace(".csv", "").alias("Ticker")
    ])
    
    # Get the list of tickers and weights
    tickers = allocation_df["Ticker"].to_list()
    weights = allocation_df["Weight"].to_list()
    
    # Create a dictionary mapping tickers to weights
    weight_dict = {ticker: weight for ticker, weight in zip(tickers, weights)}
    
    # Get available columns in the returns matrix (excluding 'date')
    available_columns = [col for col in returns_matrix.columns if col != 'date']
   
    
    # Filter down to only tickers that exist in the returns matrix
    valid_tickers = []
    valid_weights = []
    
    for ticker, weight in weight_dict.items():
        if ticker in available_columns:
            valid_tickers.append(ticker)
            valid_weights.append(weight)
        else:
            print(f"Warning: Ticker '{ticker}' not found in returns matrix, skipping")
    
    if not valid_tickers:
        print(f"Error: No valid tickers found for {method_name}")
        # Create empty portfolio DataFrame with required columns
        portfolio_df = returns_matrix.select(['date']).with_columns([
            pl.lit(0.0).alias('portfolio_return'),
            pl.lit(1.0).alias('cum_wealth'),
            pl.lit(0.0).alias('cum_return'),
            pl.lit(0.0).alias('peak'),
            pl.lit(0.0).alias('drawdown')
        ])
        
        # Create empty metrics DataFrame - with fixed type handling
        metrics_df = pl.DataFrame({
            'Metric': ['Annualized Return', 'Annualized Volatility', 'Sharpe Ratio', 
                      'Maximum Drawdown', 'Win Rate', 'Calmar Ratio'],
            'Value': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'Method': [method_name] * 6  # Create a separate column for the method name
        })
        
        return portfolio_df, metrics_df
    
    # Normalize weights to sum to 1.0
    
    total_weight = sum(valid_weights)
    if total_weight == 0:
        total_weight = 0.0001
    valid_weights = [w / total_weight for w in valid_weights]
    
    
    
    # Start with date column only
    portfolio_df = returns_matrix.select(['date'])
    
    # Calculate portfolio return manually rather than using column references
    portfolio_returns = []
    
    # Iterate through each row and calculate the weighted sum manually
    for i in range(returns_matrix.height):
        weighted_sum = 0.0
        for ticker, weight in zip(valid_tickers, valid_weights):
            weighted_sum += returns_matrix[i, returns_matrix.columns.index(ticker)] * weight
        portfolio_returns.append(weighted_sum)
    
    # Add portfolio return as a new column
    portfolio_df = portfolio_df.with_columns([
        pl.Series(portfolio_returns).alias('portfolio_return')
    ])
    
    # Calculate cumulative returns and drawdowns
    portfolio_df = portfolio_df.with_columns([
        (1 + pl.col('portfolio_return')).cum_prod().alias('cum_wealth'),
        ((1 + pl.col('portfolio_return')).cum_prod() - 1).alias('cum_return')
    ]).with_columns([
        pl.col('cum_return').cum_max().alias('peak')
    ]).with_columns([
        ((pl.col('cum_return') - pl.col('peak')) / (1 + pl.col('peak'))).alias('drawdown')
    ])
    
    # Calculate performance metrics
    mean_daily_return = portfolio_df['portfolio_return'].mean()
    std_daily_return = portfolio_df['portfolio_return'].std()
    
    ann_return = mean_daily_return * 252
    ann_vol = std_daily_return * np.sqrt(252)
    sharpe_ratio = ann_return / ann_vol if ann_vol != 0 else 0.0
    
    max_dd = portfolio_df['drawdown'].min()
    
    # Calculate other metrics
    win_days = (portfolio_df['portfolio_return'] > 0).sum()
    total_days = portfolio_df.height
    win_rate = win_days / total_days if total_days > 0 else 0
    
    # Calculate Calmar ratio (annualized return / max drawdown)
    calmar_ratio = ann_return / abs(max_dd) if max_dd != 0 else 0
    
    # Create metrics DataFrame with method in a separate column
    metrics_df = pl.DataFrame({
        'Metric': ['Annualized Return', 'Annualized Volatility', 'Sharpe Ratio', 
                  'Maximum Drawdown', 'Win Rate', 'Calmar Ratio'],
        'Value': [ann_return, ann_vol, sharpe_ratio, max_dd, win_rate, calmar_ratio],
        'Method': [method_name] * 6  # Create a separate column for the method name
    })
    
    
    return portfolio_df, metrics_df


def plot_allocation_comparison(risk_adj_allocation, hrp_allocation):
    """Plot allocation comparison between risk-adjusted and HRP methods"""
    # Convert to pandas for easier plotting
    risk_adj_pd = risk_adj_allocation.select(["Ticker", "Weight"]).to_pandas()
    hrp_pd = hrp_allocation.select(["Ticker", "Weight"]).to_pandas()
    
    # Set up the plot
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot risk-adjusted allocation
    risk_adj_pd = risk_adj_pd.sort_values("Weight", ascending=True)
    ax[0].barh(risk_adj_pd["Ticker"], risk_adj_pd["Weight"] * 100)
    ax[0].set_title("Risk-Adjusted Allocation")
    ax[0].set_xlabel("Weight (%)")
    ax[0].set_ylabel("Instrument")
    
    # Plot HRP allocation
    hrp_pd = hrp_pd.sort_values("Weight", ascending=True)
    ax[1].barh(hrp_pd["Ticker"], hrp_pd["Weight"] * 100)
    ax[1].set_title("HRP Allocation")
    ax[1].set_xlabel("Weight (%)")
    
    plt.suptitle("Portfolio Allocation Comparison")
    plt.tight_layout()
    plt.show()


def plot_correlation_clustered(returns_matrix, hrp_allocation):
    """Plot correlation matrix with clustered instruments"""
    
    
    # Get tickers and their clusters
    tickers = hrp_allocation["Ticker"].to_list()
    clusters = hrp_allocation["Cluster"].to_list()
    
    # Clean ticker names
    clean_tickers = [ticker.replace('.csv', '') for ticker in tickers]
    
    # Get available columns (excluding 'date')
    available_columns = [col for col in returns_matrix.columns if col != 'date']
    
    # Filter to only valid tickers
    valid_indices = [i for i, ticker in enumerate(clean_tickers) if ticker in available_columns]
    valid_tickers = [clean_tickers[i] for i in valid_indices]
    valid_clusters = [clusters[i] for i in valid_indices]
    
    if not valid_tickers:
        print("Warning: No valid tickers found for correlation matrix")
        return
    
    # Sort tickers by cluster
    ticker_clusters = {ticker: cluster for ticker, cluster in zip(valid_tickers, valid_clusters)}
    sorted_indices = sorted(range(len(valid_tickers)), key=lambda i: valid_clusters[i])
    sorted_tickers = [valid_tickers[i] for i in sorted_indices]
    
    # Extract returns for selected tickers
    try:
        returns_df = returns_matrix.select(['date'] + sorted_tickers)
        
        # Convert to pandas for correlation calculation
        returns_pd = returns_df.to_pandas().set_index('date')
        
        # Calculate correlation matrix
        corr_matrix = returns_pd.corr(method='pearson').fillna(0)
        
        # Plot correlation matrix
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        
        sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                    square=True, linewidths=.5, annot=True, fmt=".2f", cbar_kws={"shrink": .5})
        
        plt.title('Clustered Correlation Matrix')
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error plotting correlation matrix: {e}")
        # Print debug info
        print(f"Valid tickers: {valid_tickers}")
        print(f"Returns matrix columns: {returns_matrix.columns}")


def plot_portfolio_comparison(portfolio_dfs, metrics_dfs):
    """Plot performance comparison between different portfolio allocations"""
    plt.figure(figsize=(12, 8))
    
    # Plot cumulative returns
    for method, df in portfolio_dfs.items():
        plt.plot(df['date'], df['cum_return'], label=method)
    
    plt.title("Portfolio Performance Comparison")
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.grid(True)
    
    # Create a table with metrics
    metrics_table = pd.DataFrame()
    for method, df in metrics_dfs.items():
        # Check if we have the old or new format
        if 'Method' in df.columns:
            # New format - extract just the Metric and Value columns
            method_metrics = df.select(['Metric', 'Value']).to_pandas()
            method_metrics = method_metrics.set_index('Metric')
            method_metrics.columns = [method]  # Now just one column to rename
        else:
            # Old format - filter out 'Method' metric
            method_metrics = df.filter(pl.col('Metric') != 'Method').to_pandas()
            method_metrics = method_metrics.set_index('Metric')
            method_metrics.columns = [method]
        
        if metrics_table.empty:
            metrics_table = method_metrics
        else:
            metrics_table = metrics_table.join(method_metrics)
    
    # Convert metrics table to string type before formatting
    metrics_table_display = metrics_table.astype(str)
    
    # Format metrics table with percentages and decimals
    for metric in ['Annualized Return', 'Annualized Volatility', 'Maximum Drawdown', 'Win Rate']:
        if metric in metrics_table.index:
            for col in metrics_table.columns:
                try:
                    val = float(metrics_table.loc[metric, col])
                    metrics_table_display.loc[metric, col] = f"{val*100:.2f}%"
                except (ValueError, TypeError):
                    # Keep as is if conversion fails
                    pass
    
    for metric in ['Sharpe Ratio', 'Calmar Ratio']:
        if metric in metrics_table.index:
            for col in metrics_table.columns:
                try:
                    val = float(metrics_table.loc[metric, col])
                    metrics_table_display.loc[metric, col] = f"{val:.3f}"
                except (ValueError, TypeError):
                    # Keep as is if conversion fails
                    pass
    
    print("\nPortfolio Performance Metrics Comparison:")
    print(metrics_table_display)
    
    plt.show()


def calculate_portfolio_var_cvar(returns_matrix, allocation_df, confidence_level=0.95):
    """Calculate VaR and CVaR for a portfolio allocation"""
    
    
    # Get tickers and weights
    tickers = allocation_df["Ticker"].to_list()
    weights = allocation_df["Weight"].to_list()
    
    # Clean ticker names to match returns_matrix columns
    clean_tickers = [ticker.replace('.csv', '') for ticker in tickers]
    
    # Create weight dictionary with clean tickers
    weight_dict = {ticker: weight for ticker, weight in zip(clean_tickers, weights)}
    
    # Get available columns in returns_matrix (excluding 'date')
    available_columns = [col for col in returns_matrix.columns if col != 'date']
    
    # Filter to only use valid tickers
    valid_tickers = [ticker for ticker in clean_tickers if ticker in available_columns]
    valid_weights = [weight_dict[ticker] for ticker in valid_tickers]
    
    # Check if we have any valid tickers
    if not valid_tickers or sum(valid_weights) == 0:
        print("Warning: No valid tickers found for VaR/CVaR calculation")
        return {
            "VaR": 0.0,
            "CVaR": 0.0,
            "VaR (%)": 0.0,
            "CVaR (%)": 0.0
        }
    
    # Normalize weights to sum to 1.0
    total_weight = sum(valid_weights)
    valid_weights = [w / total_weight for w in valid_weights]
    
    # Create dictionary of normalized weights
    norm_weight_dict = dict(zip(valid_tickers, valid_weights))
    
    # Calculate daily portfolio returns
    portfolio_returns = []
    for i in range(returns_matrix.height):
        daily_return = 0
        for ticker in valid_tickers:
            ticker_return = returns_matrix[i, returns_matrix.columns.index(ticker)]
            daily_return += ticker_return * norm_weight_dict.get(ticker, 0)
        portfolio_returns.append(daily_return)
    
    # Convert to numpy array
    portfolio_returns = np.array(portfolio_returns)
    
    # Calculate VaR
    var = np.percentile(portfolio_returns, (1 - confidence_level) * 100)
    
    # Calculate CVaR
    cvar = portfolio_returns[portfolio_returns <= var].mean() if any(portfolio_returns <= var) else var
    
    
    
    return {
        "VaR": var,
        "CVaR": cvar,
        "VaR (%)": var * 100,
        "CVaR (%)": cvar * 100
    }