from typing import List
import polars as pl

idx_list = ["AUS200", "FRA40", "JPN225", "NAS100", "SPX500", "UK100", "US30", "US2000"]

def agg_training_data(inst_list: List[str], base_path: str = "Indexs/"):
    """
    Prepare and combine multiple index data for training
    
    """
    all_data = []
    
    global_stats = {
        "max_price": 0,
        "min_price": float("inf"),
        "avg_price": 0,
        "price_count": 0
    }
    
    for idx in inst_list:
        try:
            df = pl.read_csv(f"{base_path}{idx}.csv")
            global_stats["max_price"] = max(global_stats["max_price"], df["Close"].max())
            global_stats["min_price"] = min(global_stats["min_price"], df["Close"].min())
            global_stats["avg_price"] += df["Close"].mean()
            global_stats["price_count"] += 1
        
        except Exception as e:
            print(f"Error loading global stats: {e}")
    
    global_stats["avg_price"] /= global_stats["price_count"]
    
    for idx in inst_list:
        # Read individual index data
        try:
            df = pl.read_csv(f"{base_path}{idx}.csv")
            
            # Add index identifier
            df = df.with_columns([
                pl.lit(idx).alias("instrument")
            ])
            
            norm_factor = global_stats["avg_price"]
            
            # Normalize the data specific to this instrument
            df = df.with_columns([
                # Normalize all price columns to the same scale
                (pl.col("Open") / norm_factor).alias("norm_open"),
                (pl.col("Close") / norm_factor).alias("norm_close"),
                (pl.col("High") / norm_factor).alias("norm_high"),
                (pl.col("Low") / norm_factor).alias("norm_low"),
                
                # Keep raw prices for referece
                pl.col("Open").alias("raw_open"),
                pl.col("Close").alias("raw_close"),
                
                # Normilize spreads to account for different index scales
                (pl.col("Spread") / pl.col("Close") * 10_000).alias("normalized_spread"),
                
                # Normalize Ranges
                ((pl.col("High") - pl.col("Low")) / pl.col("Close") * 10_000).alias("normalized_range"),
                
                # Add instrument volatility context
                (pl.col("Close").pct_change().rolling_std(20) * 100).fill_null(0.0).alias("historical_vol")
            ])
            
            all_data.append(df)
                        
        except Exception as e:
            print(f"Error loading Data: {e}")
            continue
        
    # Combine all data  
    combined_data = pl.concat(all_data)
    
    # Sort by Date
    combined_data = combined_data.sort("DateOpen")
    
    # Calculate split Data
    total_size = len(combined_data)
    train_size = int(total_size * 0.6)
    validation_size = int(total_size * 0.2)
    test_size = total_size - train_size - validation_size
    
    # Split data for training and testing
    train_data = combined_data.head(train_size)
    validation_data = combined_data.slice(train_size,  train_size + validation_size)
    test_data = combined_data.tail(test_size)
    
    # # Print summary statistics
    # print("\nData Summary:")
    # print(f"Total samples: {total_size:,}")
    # print(f"Training samples: {len(train_data):,}")
    # print(f"Validation samples: {len(validation_data):,}")
    # print(f"Test samples: {len(test_data):,}")
    
    # # Print instrument representation
    # print("\nInstrument Distribution in Training Set:")
    # train_dist = (train_data
    #              .group_by('instrument')
    #              .agg(pl.len())
    #              .with_columns([
    #                  (pl.col('len') / len(train_data) * 100).alias('percentage')
    #              ]))
    # print(train_dist)
    
    # # Verify temporal continuity
    # print("\nDate Ranges:")
    # for name, data in [("Training", train_data), 
    #                   ("Validation", validation_data), 
    #                   ("Test", test_data)]:
    #     start = data['DateOpen'].min()
    #     end = data['DateOpen'].max()
    #     print(f"{name}: {start} to {end}")
    
    return train_data, validation_data, test_data

train_data, validation_data, test_data = agg_training_data(idx_list)
new_training_data = train_data.drop([
    "Open", "Close", "High", "Low", "instrument", "raw_open", "raw_close", "normalized_spread", "normalized_range", "historical_vol"
])
new_training_data = new_training_data.with_columns([
    pl.col("norm_open").alias("Open"),
    pl.col("norm_close").alias("Close"),
    pl.col("norm_high").alias("High"),
    pl.col("norm_low").alias("Low")
]).drop([
    "norm_open", "norm_close", "norm_low", "norm_high"
])

new_training_data