import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

def visualize_portfolio_analysis(returns_matrix, summary_df, portfolio_dfs, metrics_dfs, 
                                risk_adj_allocation, hrp_allocation, equal_weight,
                                fx_tickers=None, use_dark_theme=True):
    """
    Comprehensive visualization of portfolio analysis results
    
    Parameters:
    -----------
    returns_matrix : polars.DataFrame
        DataFrame with daily returns for each instrument
    summary_df : polars.DataFrame
        Summary performance metrics for each instrument
    portfolio_dfs : dict
        Dictionary of portfolio performance DataFrames
    metrics_dfs : dict
        Dictionary of portfolio metrics DataFrames
    risk_adj_allocation : polars.DataFrame
        Risk-adjusted allocation weights
    hrp_allocation : polars.DataFrame
        HRP allocation weights
    equal_weight : polars.DataFrame
        Equal weight allocation
    fx_tickers : list, optional
        List of ticker names (if None, extracted from summary_df)
    use_dark_theme : bool, default=True
        Whether to use dark theme for plots
    """
    if fx_tickers is None:
        fx_tickers = summary_df["Ticker"].to_list()
    
    # Clean ticker names to ensure they match columns in returns_matrix
    clean_fx_tickers = [ticker.replace('.csv', '') for ticker in fx_tickers]
    
    # Get column names from returns_matrix (excluding 'date')
    available_columns = [col for col in returns_matrix.columns if col != 'date']
    
    # Valid tickers that exist in the returns matrix
    valid_tickers = [ticker for ticker in clean_fx_tickers if ticker in available_columns]
    
    if not valid_tickers:
        print("Warning: No valid tickers found in returns matrix. Check ticker names.")
        # Create a simple plot with just the portfolio performance
        plt.figure(figsize=(9, 4))
        for method, df in portfolio_dfs.items():
            plt.plot(df['date'], df['cum_return'], label=method)
        plt.title('Portfolio Performance Comparison')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return')
        plt.legend()
        plt.grid(True)
        plt.show()
        
        # Return metrics table
        metrics_table = pd.DataFrame()
        for method, df in metrics_dfs.items():
            method_metrics = df.filter(pl.col('Metric') != 'Method').to_pandas()
            method_metrics = method_metrics.set_index('Metric')
            method_metrics.columns = [method]
            if metrics_table.empty:
                metrics_table = method_metrics
            else:
                metrics_table = metrics_table.join(method_metrics)
        return metrics_table
    
    # Set plot style
    if use_dark_theme:
        plt.style.use("dark_background")
    else:
        plt.style.use("bmh")
    
    # Create the figure FIRST
    fig = plt.figure(figsize=(12, 12))
    
    # 1. CORRELATION MATRIX
    plt.subplot(3, 2, 1)
    
    correlation_matrix = returns_matrix.select(valid_tickers).corr()
    
    # Check if correlation matrix is symmetric and fix if needed
    corr_pd = correlation_matrix.to_pandas()
    # Ensure symmetry by averaging with its transpose
    corr_symmetric = (corr_pd + corr_pd.T) / 2
    
    sns.heatmap(
        corr_symmetric,
        annot=True,
        cmap='ocean' if use_dark_theme else 'coolwarm',
        center=0,
        fmt='.2f',
        xticklabels=valid_tickers,
        yticklabels=valid_tickers
    )
    plt.title('Return Correlations Between Instruments', fontsize=8)
    
    # 2. ALLOCATION COMPARISON
    plt.subplot(3, 2, 2)
    
    # Prepare allocation data
    allocation_comparison = pd.DataFrame({
        'Ticker': fx_tickers,
        'Risk-Adjusted': [0] * len(fx_tickers),
        'HRP': [0] * len(fx_tickers),
        'Equal-Weight': [0] * len(fx_tickers)
    }).set_index('Ticker')
    
    # Fill in allocation values
    for ticker, weight in zip(risk_adj_allocation["Ticker"], risk_adj_allocation["Weight"]):
        if ticker in allocation_comparison.index:
            allocation_comparison.loc[ticker, 'Risk-Adjusted'] = weight * 100
            
    for ticker, weight in zip(hrp_allocation["Ticker"], hrp_allocation["Weight"]):
        if ticker in allocation_comparison.index:
            allocation_comparison.loc[ticker, 'HRP'] = weight * 100
            
    for ticker, weight in zip(equal_weight["Ticker"], equal_weight["Weight"]):
        if ticker in allocation_comparison.index:
            allocation_comparison.loc[ticker, 'Equal-Weight'] = weight * 100
    
    # Plot allocation comparison
    allocation_comparison.plot(kind='bar', width=0.2, colormap='tab10')
    plt.title('Allocation Comparison Across Methods', fontsize=8)
    plt.ylabel('Weight (%)')
    plt.legend(loc='best')
    plt.xticks(rotation=45)
    
    # 3. CUMULATIVE RETURNS BY INSTRUMENT
    plt.subplot(3, 2, 3)
    cumulative_returns = returns_matrix.with_columns([
        pl.exclude('date').cum_sum()
    ])
    
    for ticker in fx_tickers:
        if ticker in cumulative_returns.columns:
            plt.plot(returns_matrix['date'], cumulative_returns[ticker], label=ticker)
            
    plt.title('Cumulative Returns by Instrument', fontsize=8)
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend(loc='upper left', ncol=2)
    plt.grid(True, alpha=0.15)
    
    # 4. PORTFOLIO PERFORMANCE COMPARISON
    plt.subplot(3, 2, 4)
    
    for method, df in portfolio_dfs.items():
        plt.plot(df['date'], df['cum_return'], label=method, linewidth=0.5)
        
    plt.title('Portfolio Performance Comparison', fontsize=8)
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.15)
    
    # Create a table with performance metrics
    metrics_table = pd.DataFrame()
    for method, df in metrics_dfs.items():
        method_metrics = df.filter(pl.col('Metric') != 'Method').to_pandas()
        method_metrics = method_metrics.set_index('Metric')
        method_metrics.columns = [method]
        
        if metrics_table.empty:
            metrics_table = method_metrics
        else:
            metrics_table = metrics_table.join(method_metrics)
    
    # Add annotations of key metrics
    y_pos = 0.8
    x_pos = 0.5
    for method in portfolio_dfs.keys():
        sharpe = float(metrics_dfs[method].filter(pl.col('Metric') == 'Sharpe Ratio')['Value'].item())
        ret = float(metrics_dfs[method].filter(pl.col('Metric') == 'Annualized Return')['Value'].item())
        dd = float(metrics_dfs[method].filter(pl.col('Metric') == 'Maximum Drawdown')['Value'].item())
        
        plt.annotate(f"{method} - Sharpe: {sharpe:.2f}, Return: {ret:.2%}, Max DD: {dd:.2%}",
                    xy=(x_pos, y_pos), xycoords='axes fraction',
                    fontsize=8, ha='center', va='center',
                    bbox=dict(boxstyle='round', alpha=0.6))
        y_pos -= 0.05
    
    # 5. PORTFOLIO DRAWDOWNS
    plt.subplot(3, 2, 5)
    
    for method, df in portfolio_dfs.items():
        plt.plot(df['date'], df['drawdown'], label=method)
        plt.fill_between(df['date'], df['drawdown'], 0, alpha=0.1)
        
    plt.title('Portfolio Drawdowns', fontsize=8)
    plt.xlabel('Date')
    plt.ylabel('Drawdown')
    plt.legend(loc='lower left')
    plt.grid(True, alpha=0.15)
    
    # 6. HIERARCHICAL CLUSTERING DENDROGRAM
    plt.subplot(3, 2, 6)
    
    try:
        # Calculate distance matrix for clustering - ensure it's symmetric
        distance_matrix = np.sqrt(0.5 * (1 - corr_symmetric))
        
        # Force symmetry
        distance_matrix = (distance_matrix + distance_matrix.T) / 2
        
        # Create linkage
        link = linkage(squareform(distance_matrix), 'ward')
        
        # Plot dendrogram
        dendrogram(link, labels=valid_tickers, orientation='right')
        plt.title('Hierarchical Clustering of Instruments', fontsize=14)
        plt.xlabel('Distance')
    except Exception as e:
        plt.text(0.5, 0.5, f"Could not create dendrogram: {str(e)}", 
                horizontalalignment='center', verticalalignment='center')
        plt.title('Hierarchical Clustering (Error)', fontsize=14)
    
    # Adjust layout and show
    plt.tight_layout()
    plt.subplots_adjust(top=0.95, hspace=0.3)
    plt.suptitle('FX Portfolio Analysis Dashboard', fontsize=8, y=0.98)
    plt.show()
    
    # Print performance metrics table
    print("\nPortfolio Performance Metrics Comparison:")
    print(metrics_table)
    return metrics_table

def plot_performance_metrics(metrics_dfs):
    """
    Create bar charts comparing key performance metrics across portfolios
    
    Parameters:
    -----------
    metrics_dfs : dict
        Dictionary of portfolio metrics DataFrames
    """
    metrics = ['Sharpe Ratio', 'Annualized Return', 'Maximum Drawdown', 'Win Rate']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        values = {}
        for method, df in metrics_dfs.items():
            # Check if we have the old or new format
            if 'Method' in df.columns:
                # New format - use row where Metric is the current metric
                metric_row = df.filter(pl.col('Metric') == metric)
                if not metric_row.is_empty():
                    values[method] = float(metric_row['Value'].item())
            else:
                # Old format - filter by Metric column
                values[method] = float(df.filter(pl.col('Metric') == metric)['Value'].item())
        
        # Special handling for percentages
        if metric in ['Annualized Return', 'Maximum Drawdown', 'Win Rate']:
            values = {k: v * 100 for k, v in values.items()}
            
        # Create bar chart
        ax = axes[i]
        bars = ax.bar(values.keys(), values.values(), color=['blue', 'green', 'orange'])
        ax.set_title(metric)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if metric in ['Annualized Return', 'Maximum Drawdown', 'Win Rate']:
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
                        f'{height:.2f}%', ha='center', va='bottom')
            else:
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                        f'{height:.2f}', ha='center', va='bottom')
        
        # Add grid
        ax.grid(True, alpha=0.15, axis='y')
        
        # Set y-axis limits for better comparison
        if metric == 'Sharpe Ratio':
            top_value = max(values.values())
            ax.set_ylim(0, top_value * 1.1)
        elif metric == 'Maximum Drawdown':
            ax.set_ylim(min(values.values()) * 1.2, 0)  # Make drawdowns negative
            
    plt.tight_layout()
    plt.suptitle('Key Performance Metrics Comparison', fontsize=14, y=1.02)
    plt.show()

def plot_returns_distribution(portfolio_dfs):
    """
    Plot the distribution of daily returns for each portfolio
    
    Parameters:
    -----------
    portfolio_dfs : dict
        Dictionary of portfolio performance DataFrames
    """
    try:
        plt.figure(figsize=(12, 6))
        
        for method, df in portfolio_dfs.items():
            # Ensure the 'portfolio_return' column exists
            if 'portfolio_return' not in df.columns:
                print(f"Warning: 'portfolio_return' column not found in {method} DataFrame, skipping")
                continue
                
            returns = df['portfolio_return'].to_numpy()
            
            # Check if there's enough data for a meaningful distribution
            if len(returns) < 5:
                print(f"Warning: Not enough data points in {method} to plot distribution, skipping")
                continue
                
            # Use try/except to handle potential errors with individual methods
            try:
                sns.kdeplot(returns, label=method, fill=True, alpha=0.3)
            except Exception as e:
                print(f"Error plotting distribution for {method}: {str(e)}")
        
        plt.title('Portfolio Daily Returns Distribution', fontsize=14)
        plt.xlabel('Return')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.15)
        
        # Add vertical line at zero
        plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
        
        # Add statistics annotations
        y_pos = 0.9
        for method, df in portfolio_dfs.items():
            if 'portfolio_return' not in df.columns:
                continue
                
            returns = df['portfolio_return'].to_numpy()
            
            # Skip if not enough data
            if len(returns) < 5:
                continue
                
            try:
                mean = np.mean(returns)
                std = np.std(returns)
                skew = pd.Series(returns).skew()
                kurtosis = pd.Series(returns).kurtosis()
                
                plt.annotate(f"{method}: Mean={mean:.4f}, Std={std:.4f}, Skew={skew:.2f}, Kurt={kurtosis:.2f}",
                            xy=(0.02, y_pos), xycoords='axes fraction',
                            fontsize=10, va='center',
                            bbox=dict(boxstyle='round', alpha=0.6))
                y_pos -= 0.05
            except Exception as e:
                print(f"Error calculating statistics for {method}: {str(e)}")
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error plotting returns distribution: {str(e)}")
        # Create a simple fallback plot
        try:
            plt.figure(figsize=(10, 5))
            for method, df in portfolio_dfs.items():
                if 'portfolio_return' in df.columns:
                    plt.hist(df['portfolio_return'].to_numpy(), alpha=0.5, label=method, bins=20)
            plt.title('Portfolio Returns Histogram (fallback)')
            plt.xlabel('Return')
            plt.ylabel('Frequency')
            plt.legend()
            plt.grid(True, alpha=0.15)
            plt.show()
        except:
            print("Could not create fallback histogram plot either")

def visualize_hrp_clusters(hrp_allocation, returns_matrix):
    """
    Visualize the clusters from Hierarchical Risk Parity
    
    Parameters:
    -----------
    hrp_allocation : polars.DataFrame
        HRP allocation with cluster information
    returns_matrix : polars.DataFrame
        DataFrame with daily returns for each instrument
    """
    if "Cluster" not in hrp_allocation.columns:
        print("No cluster information available in HRP allocation")
        return
    
    # Get tickers and their clusters
    tickers = hrp_allocation["Ticker"].to_list()
    clusters = hrp_allocation["Cluster"].to_list()
    
    # Create a dictionary mapping tickers to clusters
    ticker_clusters = {ticker: cluster for ticker, cluster in zip(tickers, clusters)}
    
    # Get unique clusters
    unique_clusters = set(clusters)
    
    # Create a color map for clusters
    cluster_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
    cluster_color_map = {cluster: cluster_colors[i] for i, cluster in enumerate(sorted(unique_clusters))}
    
    # Create subplots for each cluster
    fig, axes = plt.subplots(len(unique_clusters), 1, figsize=(9, 4 * len(unique_clusters)))
    if len(unique_clusters) == 1:
        axes = [axes]
    
    for i, cluster in enumerate(sorted(unique_clusters)):
        ax = axes[i]
        cluster_tickers = [ticker for ticker, c in ticker_clusters.items() if c == cluster]
        
        # Plot cumulative returns for tickers in this cluster
        cumulative_returns = returns_matrix.with_columns([
            pl.exclude('date').cum_sum()
        ])
        
        for ticker in cluster_tickers:
            if ticker in cumulative_returns.columns:
                ax.plot(returns_matrix['date'], cumulative_returns[ticker], label=ticker)
        
        ax.set_title(f'Cluster {cluster}: {", ".join(cluster_tickers)}', fontsize=8)
        ax.set_xlabel('Date')
        ax.set_ylabel('Cumulative Return')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.15)
    
    plt.tight_layout()
    plt.suptitle('Cumulative Returns by HRP Cluster', fontsize=10, y=1.02)
    plt.show()
    
    # Create correlation matrix visualization with clusters
    correlation_matrix = returns_matrix.select([col for col in returns_matrix.columns if col != 'date']).corr().to_pandas()
    
    # Sort tickers by cluster
    sorted_tickers = sorted(tickers, key=lambda x: ticker_clusters.get(x, 0))
    correlation_matrix = correlation_matrix.reindex(index=sorted_tickers, columns=sorted_tickers)
    
    # Create row colors for clusters
    row_colors = [cluster_color_map[ticker_clusters[ticker]] for ticker in sorted_tickers]
    
    # Plot clustered heatmap
    plt.figure(figsize=(12, 10))
    clustered_heatmap = sns.clustermap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        center=0,
        fmt='.2f',
        row_colors=row_colors,
        col_colors=row_colors,
        row_cluster=False,
        col_cluster=False,
        figsize=(9, 4)
    )
    
    # Add cluster legend
    for cluster, color in cluster_color_map.items():
        clustered_heatmap.ax_col_dendrogram.bar(0, 0, color=color, label=f'Cluster {cluster}', linewidth=0)
    clustered_heatmap.ax_col_dendrogram.legend(title='Clusters', loc='center', ncol=len(unique_clusters))
    
    plt.title('Correlation Matrix with HRP Clusters', fontsize=8)
    plt.tight_layout()
    plt.show()

def generate_complete_analysis(returns_matrix, summary_df, portfolio_dfs, metrics_dfs, 
                              risk_adj_allocation, hrp_allocation, equal_weight, fx_tickers=None):
    """
    Generate complete portfolio analysis visualizations
    
    Parameters:
    -----------
    returns_matrix : polars.DataFrame
        DataFrame with daily returns for each instrument
    summary_df : polars.DataFrame
        Summary performance metrics for each instrument
    portfolio_dfs : dict
        Dictionary of portfolio performance DataFrames
    metrics_dfs : dict
        Dictionary of portfolio metrics DataFrames
    risk_adj_allocation : polars.DataFrame
        Risk-adjusted allocation weights
    hrp_allocation : polars.DataFrame
        HRP allocation weights
    equal_weight : polars.DataFrame
        Equal weight allocation
    fx_tickers : list, optional
        List of ticker names (if None, extracted from summary_df)
    """
    # Set default style
    plt.style.use("fivethirtyeight")
    
    # Extract tickers if not provided
    if fx_tickers is None:
        fx_tickers = summary_df["Ticker"].to_list()
    
    try:
        # 1. Main dashboard
        metrics_table = visualize_portfolio_analysis(
            returns_matrix, summary_df, portfolio_dfs, metrics_dfs,
            risk_adj_allocation, hrp_allocation, equal_weight,
            fx_tickers=fx_tickers, use_dark_theme=True
        )
    except Exception as e:
        print(f"Error generating portfolio analysis dashboard: {str(e)}")
        # Fall back to simpler dashboard
        metrics_table = plot_portfolio_dashboard(portfolio_dfs, metrics_dfs)
    
    try:
        # 2. Performance metrics comparison
        plot_performance_metrics(metrics_dfs)
    except Exception as e:
        print(f"Error generating performance metrics chart: {str(e)}")
    
    try:
        # 3. Returns distribution
        plot_returns_distribution(portfolio_dfs)
    except Exception as e:
        print(f"Error generating returns distribution chart: {str(e)}")
    
    try:
        # 4. HRP clusters visualization
        visualize_hrp_clusters(hrp_allocation, returns_matrix)
    except Exception as e:
        print(f"Error generating HRP clusters visualization: {str(e)}")
    
    return metrics_table

def plot_portfolio_dashboard(portfolio_dfs, metrics_dfs):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Portfolio Performance
    ax1 = axes[0, 0]
    for method, df in portfolio_dfs.items():
        ax1.plot(df['date'], df['cum_return'], label=method)
    ax1.set_title('Portfolio Performance')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Cumulative Return')
    ax1.legend()
    ax1.grid(True)
    
    # 2. Portfolio Drawdowns
    ax2 = axes[0, 1]
    for method, df in portfolio_dfs.items():
        ax2.plot(df['date'], df['drawdown'], label=method)
        ax2.fill_between(df['date'], df['drawdown'], 0, alpha=0.1)
    ax2.set_title('Portfolio Drawdowns')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Drawdown')
    ax2.legend()
    ax2.grid(True)
    
    # 3. Bar chart of Sharpe Ratios
    ax3 = axes[1, 0]
    sharpe_values = {}
    for method, df in metrics_dfs.items():
        if 'Method' in df.columns:
            # New format - use row where Metric is 'Sharpe Ratio'
            sharpe_row = df.filter(pl.col('Metric') == 'Sharpe Ratio')
            if not sharpe_row.is_empty():
                sharpe_values[method] = float(sharpe_row['Value'].item())
        else:
            # Old format - filter by Metric column
            sharpe_values[method] = float(df.filter(pl.col('Metric') == 'Sharpe Ratio')['Value'].item())
    
    ax3.bar(sharpe_values.keys(), sharpe_values.values())
    ax3.set_title('Sharpe Ratio Comparison')
    ax3.set_ylabel('Sharpe Ratio')
    ax3.grid(True, axis='y')
    
    # 4. Bar chart of Returns
    ax4 = axes[1, 1]
    return_values = {}
    for method, df in metrics_dfs.items():
        if 'Method' in df.columns:
            # New format - use row where Metric is 'Annualized Return'
            return_row = df.filter(pl.col('Metric') == 'Annualized Return')
            if not return_row.is_empty():
                return_values[method] = float(return_row['Value'].item()) * 100
        else:
            # Old format - filter by Metric column
            return_values[method] = float(df.filter(pl.col('Metric') == 'Annualized Return')['Value'].item()) * 100
    
    ax4.bar(return_values.keys(), return_values.values())
    ax4.set_title('Annualized Return Comparison (%)')
    ax4.set_ylabel('Return (%)')
    ax4.grid(True, axis='y')
    
    plt.tight_layout()
    plt.show()
    
    # Print metrics table
    metrics_table = pd.DataFrame()
    for method, df in metrics_dfs.items():
        # Check if we have the old or new format
        if 'Method' in df.columns:
            # New format - extract just the Metric and Value columns
            method_metrics = df.select(['Metric', 'Value']).to_pandas()
            method_metrics = method_metrics.set_index('Metric')
            method_metrics.columns = [method]  # Now just one column to rename
        else:
            # Old format - filter out the 'Method' entry
            method_metrics = df.filter(pl.col('Metric') != 'Method').to_pandas()
            method_metrics = method_metrics.set_index('Metric')
            method_metrics.columns = [method]
        
        if metrics_table.empty:
            metrics_table = method_metrics
        else:
            metrics_table = metrics_table.join(method_metrics)
    
    # Create a copy with string type for display formatting
    metrics_table_display = metrics_table.copy().astype(str)
    
    # Format the table for readability
    for col in metrics_table.columns:
        for idx in metrics_table.index:
            try:
                if idx in ['Annualized Return', 'Annualized Volatility', 'Maximum Drawdown', 'Win Rate']:
                    val = float(metrics_table.loc[idx, col])
                    metrics_table_display.loc[idx, col] = f"{val*100:.2f}%"
                elif idx in ['Sharpe Ratio', 'Calmar Ratio']:
                    val = float(metrics_table.loc[idx, col])
                    metrics_table_display.loc[idx, col] = f"{val:.3f}"
            except (ValueError, TypeError):
                # Keep the original value if conversion fails
                pass
    
    print("\nPortfolio Performance Metrics Comparison:")
    print(metrics_table_display)
    
    return metrics_table  # Return the original numeric table, not the formatted display version