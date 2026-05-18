import os
import pandas as pd
import numpy as np
from scipy import stats

def identify_vm_profiles():
    target_folder = os.path.join("archive", "fastStorage", "2013-8")
    
    vm_stats = []
    
    files = [f for f in os.listdir(target_folder) if f.endswith(".csv")]
    print(f"Total files to process: {len(files)}")
    
    # Process all to gather population statistics, so we can accurately rank them.
    for i, file in enumerate(files):
        path = os.path.join(target_folder, file)
        
        try:
            # We need CPU for everything
            df = pd.read_csv(path, sep=';', usecols=lambda x: 'CPU usage [%]' in x)
            col_name = df.columns[0]
            cpu_series = df[col_name]
            
            # Basic stats
            mean_val = cpu_series.mean()
            std_val = cpu_series.std()
            max_val = cpu_series.max()
            median_val = cpu_series.median()
            
            # --- Advanced Stats ---
            # 1. Autocorrelation (for Periodic/Seasonal workflows)
            # A lag of 288 (1 day if 5-min intervals)
            # The data resolution is 5 mins, 288 intervals = 24 hours.
            # We'll check lag 288 and lag 2016 (7 days) for strong positive correlation.
            try:
                autocorr_1d = cpu_series.autocorr(lag=288)
            except:
                autocorr_1d = 0
            
            # 2. Linear Drift (for Trending workflows)
            # Fit a simple linear regression line over time to see if usage steadily climbs
            # X = index, Y = usage
            try:
                x = np.arange(len(cpu_series))
                slope, _, r_value, _, _ = stats.linregress(x, cpu_series)
                drift_score = slope * len(cpu_series) # Total projected change over month
            except:
                drift_score = 0
                r_value = 0
                
            # 3. Step Workload detection
            # Calculate difference between consecutive values. If it stays stable then jumps largely and drops largely
            # Instead of looking into continuous volatility, we're looking for huge discrete changes.
            # We can measure the max absolute difference over time
            max_step = cpu_series.diff().abs().max()

            stats_dict = {
                "vm_id": file.replace(".csv", ""),
                "mean": mean_val,
                "std": std_val,
                "max": max_val,
                "median": median_val,
                "autocorr_1d": autocorr_1d if not np.isnan(autocorr_1d) else 0,
                "drift_score": drift_score if not np.isnan(drift_score) else 0,
                "drift_r2": (r_value**2) if not np.isnan(r_value) else 0,
                "max_step": max_step if not np.isnan(max_step) else 0
            }
            
            vm_stats.append(stats_dict)
            
            if (i+1) % 250 == 0:
                print(f"Processed {i+1} files...")
                
        except Exception as e:
            pass # Skip broken files completely for now
            
    stats_df = pd.DataFrame(vm_stats)
    
    print("\n--- VM PROFILES ---\n")
    selected_vms = []
    
    # 1. Heavy Volatile (High Std Dev)
    volatile_vms = stats_df.nlargest(2, "std")
    print("HEAVY VOLATILE (Top 2 by Std-Dev):")
    print(volatile_vms[['vm_id', 'mean', 'std', 'max', 'median']].to_string(index=False))
    print()
    selected_vms.extend(volatile_vms["vm_id"].tolist())
    
    # 2. Burst (High Max, Low Median)
    burst_candidates = stats_df[(stats_df["median"] < 5) & (~stats_df["vm_id"].isin(selected_vms))]
    burst_vms = burst_candidates.nlargest(1, "max")
    print("BURST (1 VM with low median, highest peak):")
    print(burst_vms[['vm_id', 'mean', 'std', 'max', 'median']].to_string(index=False))
    print()
    selected_vms.extend(burst_vms["vm_id"].tolist())
    
    # 3. Moderate (Average around 30-60%, low std-dev relative to mean)
    mod_candidates = stats_df[
        (stats_df["mean"] > 30) & 
        (stats_df["mean"] < 60) & 
        (~stats_df["vm_id"].isin(selected_vms))
    ]
    moderate_vms = mod_candidates.nsmallest(1, "std")
    print("MODERATE (1 VM with 30-60% mean and lowest variance):")
    print(moderate_vms[['vm_id', 'mean', 'std', 'max', 'median']].to_string(index=False))
    print()
    selected_vms.extend(moderate_vms["vm_id"].tolist())
    
    # 4. Idle (Consistent low usage)
    idle_candidates = stats_df[
        (stats_df["mean"] < 1) & 
        (stats_df["max"] < 5) &
        (~stats_df["vm_id"].isin(selected_vms))
    ]
    idle_vms = idle_candidates.nsmallest(1, "max")
    if idle_vms.empty:
        idle_candidates = stats_df[(stats_df["mean"] < 2) & (~stats_df["vm_id"].isin(selected_vms))]
        idle_vms = idle_candidates.nsmallest(1, "mean")
    print("IDLE (1 VM with lowest mean/max):")
    print(idle_vms[['vm_id', 'mean', 'std', 'max', 'median']].to_string(index=False))
    print()
    selected_vms.extend(idle_vms["vm_id"].tolist())

    # --- NEW PROFILES --- #

    # 5. Periodic / Seasonal (High 1-day Auto-correlation) 
    periodic_cands = stats_df[~stats_df["vm_id"].isin(selected_vms)]
    periodic_vms = periodic_cands.nlargest(1, "autocorr_1d")
    print("PERIODIC / SEASONAL (Top 1 by highest 24hr Autocorrelation):")
    print(periodic_vms[['vm_id', 'mean', 'autocorr_1d', 'max']].to_string(index=False))
    print()
    selected_vms.extend(periodic_vms["vm_id"].tolist())

    # 6. Consistently High (Heavy) (Maximized usage, low std)
    heavy_cands = stats_df[
        (stats_df["mean"] > 80) & 
        (~stats_df["vm_id"].isin(selected_vms))
    ]
    heavy_vms = heavy_cands.nsmallest(1, "std")
    if heavy_vms.empty: # Fallback just in case
        heavy_cands = stats_df[(stats_df["mean"] > 70) & (~stats_df["vm_id"].isin(selected_vms))]
        heavy_vms = heavy_cands.nsmallest(1, "std")
        
    print("CONSISTENTLY HIGH (1 VM > 80% mean and lowest variance):")
    print(heavy_vms[['vm_id', 'mean', 'std', 'max']].to_string(index=False))
    print()
    selected_vms.extend(heavy_vms["vm_id"].tolist())

    # 7. Trending / Drifting (Highest Rsquared tracking a large positive/negative drift score)
    # Filter for R^2 > 0.5 to ensure it's a solid line, then max absolute drift.
    drift_cands = stats_df[
        (stats_df["drift_r2"] > 0.5) & 
        (~stats_df["vm_id"].isin(selected_vms))
    ]
    
    # We'll take the largest absolute drift
    if drift_cands.empty:
         # fallback: just strongest slope ignoring strict r2
        drift_cands = stats_df[~stats_df["vm_id"].isin(selected_vms)]
        # We need sort of 'abs drift', so we'll just temporarily rank
        drift_cands['abs_drift'] = drift_cands['drift_score'].abs()
        trending_vms = drift_cands.nlargest(1, "abs_drift")
    else:
        drift_cands['abs_drift'] = drift_cands['drift_score'].abs()
        trending_vms = drift_cands.nlargest(1, "abs_drift")
        
    print("TRENDING / DRIFTING (1 VM with large linear progression up or down):")
    print(trending_vms[['vm_id', 'mean', 'drift_score', 'drift_r2']].to_string(index=False))
    print()
    selected_vms.extend(trending_vms["vm_id"].tolist())

    # 8. On-Off (Step) Workload
    # High max_step but low variance compared to that step size. 
    # That means it jumps 50% instantly, but stays mostly flat otherwise.
    # To identify: the ratio of `max_step` to `std` is extremely large.
    step_cands = stats_df[
        (stats_df["max_step"] > 20) & # It must have jumped by at least 20% in 5 minutes!
        (~stats_df["vm_id"].isin(selected_vms))
    ]
    if step_cands.empty:
         step_nodes = stats_df.nlargest(1, "max_step")
    else:
         step_cands['step_ratio'] = step_cands['max_step'] / (step_cands['std'] + 1) # avoid div0
         step_nodes = step_cands.nlargest(1, "step_ratio")
         
    print("STEP / ON-OFF (1 VM with sudden sharp sustained capacity flips):")
    if 'step_ratio' in step_nodes.columns:
        print(step_nodes[['vm_id', 'mean', 'max_step', 'step_ratio']].to_string(index=False))
    else:
        print(step_nodes[['vm_id', 'mean', 'max_step']].to_string(index=False))
    print()

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore') # ignore scipy dividing by zero for flat instances
    identify_vm_profiles()
