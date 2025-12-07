import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno
from sklearn.impute import KNNImputer
from scipy import stats

# Load the data
df = pd.read_csv(r"D:\TPs\ISD\world-data-2023.csv")
# Basic info
print(df.shape, "\n")
print(df.columns.tolist(), "\n")
df.info()
print(df.head(), "\n")
print(df.describe(), "\n")

print(f"Initial missing values: {df.isnull().sum().sum()}")

# Make a clean copy
df_clean = df.copy()

# Clean column names
df_clean.columns = [str(col).replace('\n', ' ').replace('  ', ' ').strip() for col in df_clean.columns]

print("\n" + "="*60)
print("DATA CLEANING PROCESS")
print("="*60)

# First, let's see what columns we have and their data types
print("\nColumn names and data types:")
for i, col in enumerate(df_clean.columns):
    missing = df_clean[col].isnull().sum()
    dtype = df_clean[col].dtype
    print(f"{i+1:2d}. {col:40s} {str(dtype):10s} Missing: {missing:4d}")

# Check for percentage columns and convert them
print("\n" + "="*60)
print("CONVERTING PERCENTAGE COLUMNS")
print("="*60)

percentage_columns = []
for col in df_clean.columns:
    col_lower = str(col).lower()
    # Check if column name suggests it's a percentage
    if any(keyword in col_lower for keyword in ['%', 'percent', 'rate', 'ratio', 'enrollment']):
        # Check sample values
        sample = df_clean[col].dropna().head(3).astype(str).tolist()
        if any('%' in str(val) for val in sample):
            percentage_columns.append(col)
            print(f"Converting percentage column: {col}")
            print(f"  Sample values before: {sample}")
            
            # Convert percentage strings to numeric
            try:
                df_clean[col] = df_clean[col].astype(str).str.replace('%', '')
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                # Convert from percentage to decimal (e.g., 5.2% → 0.052)
                df_clean[col] = df_clean[col] / 100
                print(f"  Converted to decimal")
            except Exception as e:
                print(f"  Error converting: {e}")

# Check for currency/numeric columns with symbols
print("\n" + "="*60)
print("CONVERTING CURRENCY/NUMERIC COLUMNS")
print("="*60)

currency_columns = []
for col in df_clean.columns:
    if df_clean[col].dtype == 'object':
        sample = df_clean[col].dropna().head(3).astype(str).tolist()
        has_currency = any(any(symbol in str(val) for symbol in ['$', '€', '£', '¥']) for val in sample)
        has_commas = any(',' in str(val) for val in sample)
        
        if has_currency or has_commas:
            currency_columns.append(col)
            print(f"Cleaning numeric column: {col}")
            print(f"  Sample values before: {sample}")
            
            try:
                # Remove currency symbols and commas
                df_clean[col] = df_clean[col].astype(str).str.replace('$', '', regex=False)
                df_clean[col] = df_clean[col].astype(str).str.replace(',', '')
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                print(f"  Converted to numeric")
            except Exception as e:
                print(f"  Error converting: {e}")

# Check for other object columns that should be numeric
print("\n" + "="*60)
print("CHECKING OTHER COLUMNS")
print("="*60)

for col in df_clean.columns:
    if df_clean[col].dtype == 'object':
        # Skip if it's clearly text (like country names)
        sample = df_clean[col].dropna().head(5)
        if len(sample) > 0:
            # Check if most values look numeric
            numeric_count = 0
            for val in sample:
                val_str = str(val).strip()
                # Remove common symbols and check if it's numeric
                val_clean = val_str.replace('%', '').replace(',', '').replace('$', '').strip()
                if val_clean.replace('.', '', 1).replace('-', '', 1).isdigit():
                    numeric_count += 1
            
            if numeric_count >= 3:  # If at least 3 of 5 look numeric
                print(f"Column '{col}' appears to contain numeric data as strings")
                print(f"  Sample: {sample.tolist()}")
                try:
                    # Try to convert
                    original_missing = df_clean[col].isnull().sum()
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                    new_missing = df_clean[col].isnull().sum()
                    if new_missing > original_missing:
                        print(f"  WARNING: Created {new_missing - original_missing} new missing values!")
                    else:
                        print(f"  Successfully converted to numeric")
                except Exception as e:
                    print(f"  Could not convert: {e}")

# Remove duplicates
print("\n" + "="*60)
print("REMOVING DUPLICATES")
print("="*60)

duplicates_before = df_clean.duplicated().sum()
print(f"Duplicates before: {duplicates_before}")
df_clean = df_clean.drop_duplicates()
duplicates_after = df_clean.duplicated().sum()
print(f"Duplicates after: {duplicates_after}")

# Show missing values before imputation
print("\n" + "="*60)
print("MISSING VALUES BEFORE IMPUTATION")
print("="*60)

missing_before = df_clean.isnull().sum()
missing_cols = missing_before[missing_before > 0].sort_values(ascending=False)

if len(missing_cols) > 0:
    print(f"Total missing values: {missing_before.sum()}")
    print(f"Columns with missing values: {len(missing_cols)}")
    
    print("\nTop 10 columns with most missing values:")
    for i, (col, count) in enumerate(missing_cols.head(10).items()):
        percent = (count / len(df_clean)) * 100
        dtype = df_clean[col].dtype
        print(f"  {i+1:2d}. {col:40s} {str(dtype):10s} Missing: {count:4d} ({percent:.1f}%)")
else:
    print("No missing values found!")

# SIMPLE IMPUTATION - FIX ALL MISSING VALUES
print("\n" + "="*60)
print("IMPUTING ALL MISSING VALUES")
print("="*60)

# Strategy: Different imputation for different column types
imputation_summary = []

for col in df_clean.columns:
    missing_count = df_clean[col].isnull().sum()
    if missing_count > 0:
        dtype = df_clean[col].dtype
        
        if dtype in ['float64', 'int64', 'float32', 'int32']:
            # Numeric columns: use median
            impute_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(impute_val)
            imputation_summary.append((col, "numeric", "median", missing_count, impute_val))
            
        elif dtype == 'object':
            # Text columns: use mode or 'Unknown'
            mode_values = df_clean[col].mode()
            if len(mode_values) > 0:
                impute_val = mode_values[0]
                df_clean[col] = df_clean[col].fillna(impute_val)
                imputation_summary.append((col, "text", "mode", missing_count, f'"{impute_val}"'))
            else:
                df_clean[col] = df_clean[col].fillna('Unknown')
                imputation_summary.append((col, "text", "'Unknown'", missing_count, "'Unknown'"))
        
        else:
            # Other types: use forward fill
            df_clean[col] = df_clean[col].fillna(method='ffill').fillna(method='bfill')
            imputation_summary.append((col, "other", "forward/backward fill", missing_count, "varies"))

# Print imputation summary
print(f"\nImputed {len(imputation_summary)} columns:")
for col, col_type, method, count, value in imputation_summary[:15]:  # Show first 15
    if col_type == "numeric":
        print(f"  {col:30s}: {count:3d} values with {method} = {value:.4f}")
    else:
        print(f"  {col:30s}: {count:3d} values with {method} = {value}")

if len(imputation_summary) > 15:
    print(f"  ... and {len(imputation_summary) - 15} more columns")

# Verify ALL missing values are gone
missing_after = df_clean.isnull().sum().sum()
print(f"\nMissing values after imputation: {missing_after}")

if missing_after > 0:
    print("\nWARNING: Still have missing values!")
    for col in df_clean.columns:
        missing = df_clean[col].isnull().sum()
        if missing > 0:
            print(f"  {col}: {missing} missing values")
    
    # Force fill any remaining missing values
    print("\nForcing fill of remaining missing values...")
    df_clean = df_clean.fillna(0)  # Fill with 0 as last resort
    df_clean = df_clean.replace([np.inf, -np.inf], 0)
    print(f"Missing values after force fill: {df_clean.isnull().sum().sum()}")
print("\n" + "="*60)
print("OUTLIER DETECTION & TREATMENT")
print("="*60)

# --- Detect and handle outliers using IQR method ---

numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
outlier_summary = []

def detect_outliers_iqr(series):
    """Return boolean mask of outliers based on 1.5 * IQR rule."""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mask = (series < lower_bound) | (series > upper_bound)
    return mask, lower_bound, upper_bound

print("\nDetecting outliers in numeric columns...")

for col in numeric_cols:
    mask, lower, upper = detect_outliers_iqr(df_clean[col])
    outlier_count = mask.sum()

    if outlier_count > 0:
        outlier_summary.append((col, outlier_count, lower, upper))
        print(f"✓ {col}: {outlier_count} outliers detected (Lower={lower:.2f}, Upper={upper:.2f})")
    else:
        print(f"- {col}: No outliers found")

# --- Treatment Strategy (Capping Method) ---
print("\nApplying capping (winsorization) to limit outliers...")

for col, outlier_count, lower, upper in outlier_summary:
    df_clean[col] = np.where(df_clean[col] < lower, lower, df_clean[col])
    df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])

print("\nOutlier treatment completed with capping (value limiting).")

print("\nSummary of treated columns:")
for col, outlier_count, lower, upper in outlier_summary[:10]:  # display first 10
    print(f"  {col:<30} → {outlier_count} values capped")

if len(outlier_summary) > 10:
    print(f"... and {len(outlier_summary) - 10} more columns")

# ====== CREATE PLOTS ======
print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

# Set style for better looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Missing values heatmap (SHOULD BE ALL BLACK)
plt.figure(figsize=(18, 12))
missing_matrix = df_clean.isnull()

# Check if there are any missing values
if missing_matrix.sum().sum() == 0:
    # Create a completely black image
    black_array = np.zeros((len(df_clean), len(df_clean.columns)))
    sns.heatmap(black_array, cbar=False, cmap="viridis", 
                xticklabels=df_clean.columns, yticklabels=False)
    plt.title("NO MISSING VALUES - Data Cleaning Complete ✓", 
              fontsize=18, fontweight='bold', color='green')
else:
    # If there are still missing values, show them
    sns.heatmap(missing_matrix, cbar=False, cmap="viridis", 
                yticklabels=False)
    plt.title(f"Missing Values After Cleaning ({missing_matrix.sum().sum()} remaining) ⚠", 
              fontsize=18, fontweight='bold', color='orange')

plt.xticks(rotation=90, fontsize=10)
plt.tight_layout()
plt.savefig('missing_values_after_cleaning.png', dpi=150, bbox_inches='tight')
plt.show()

# Find columns for the required plots
print("\nSearching for columns needed for plots...")

# Function to find column by keywords
def find_col(keywords, df):
    """Find column containing any of the keywords"""
    for col in df.columns:
        col_lower = str(col).lower()
        for kw in keywords:
            if kw.lower() in col_lower:
                return col
    return None

# Define keywords for each plot
plot_columns = {
    'GDP': ['gdp', 'gross domestic product'],
    'Life Expectancy': ['life expectancy', 'life_expectancy'],
    'Unemployment Rate': ['unemployment rate', 'unemployment'],
    'CO2 Emissions': ['co2', 'co2-emissions', 'carbon emission'],
    'Physicians': ['physicians per thousand', 'physicians', 'doctors'],
    'Density': ['density', 'density (p/km2)', 'pop density'],
    'Fertility Rate': ['fertility rate', 'fertility', 'birth rate'],
    'Education': ['gross tertiary education enrollment', 'tertiary education', 'enrollment']
}

found_columns = {}
for name, keywords in plot_columns.items():
    col = find_col(keywords, df_clean)
    if col:
        found_columns[name] = col
        print(f"✓ Found {name}: {col}")
    else:
        print(f"✗ Could not find column for {name}")

# 2. GDP vs Life Expectancy
if 'GDP' in found_columns and 'Life Expectancy' in found_columns:
    gdp_col = found_columns['GDP']
    life_col = found_columns['Life Expectancy']
    
    # Check if columns are numeric
    if pd.api.types.is_numeric_dtype(df_clean[gdp_col]) and pd.api.types.is_numeric_dtype(df_clean[life_col]):
        plt.figure(figsize=(12, 8))
        plt.scatter(df_clean[gdp_col], df_clean[life_col], alpha=0.6, s=50, color='blue')
        plt.xlabel(gdp_col, fontsize=12)
        plt.ylabel(life_col, fontsize=12)
        plt.title(f'{gdp_col} vs {life_col}', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Add trend line
        try:
            z = np.polyfit(df_clean[gdp_col], df_clean[life_col], 1)
            p = np.poly1d(z)
            plt.plot(df_clean[gdp_col], p(df_clean[gdp_col]), "r--", alpha=0.8, linewidth=2)
        except:
            pass
        
        plt.tight_layout()
        plt.savefig('gdp_vs_life_expectancy.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✓ Created GDP vs Life Expectancy plot")
    else:
        print(f"⚠ Skipping GDP vs Life Expectancy: Columns not numeric")
else:
    print("⚠ Skipping GDP vs Life Expectancy: Required columns not found")

# 3. Correlation Heatmap
# Find numeric columns for correlation
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nFound {len(numeric_cols)} numeric columns")

if len(numeric_cols) >= 5:
    # Take top 10 numeric columns by variability
    variability = df_clean[numeric_cols].std().sort_values(ascending=False)
    top_cols = variability.head(10).index.tolist()
    
    plt.figure(figsize=(14, 10))
    
    # Calculate correlation
    corr_matrix = df_clean[top_cols].corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Plot heatmap
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', 
                fmt=".2f", center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    plt.title('Correlation Heatmap of Top 10 Numeric Variables', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✓ Created correlation heatmap with {len(top_cols)} columns")
else:
    print(f"⚠ Skipping correlation heatmap: Not enough numeric columns ({len(numeric_cols)})")

# 4. Distribution of GDP
if 'GDP' in found_columns:
    gdp_col = found_columns['GDP']
    if pd.api.types.is_numeric_dtype(df_clean[gdp_col]):
        plt.figure(figsize=(12, 7))
        
        # Remove any infinite values
        gdp_data = df_clean[gdp_col].replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(gdp_data) > 0:
            # Check skewness
            skewness = gdp_data.skew()
            
            # Use log scale if highly skewed
            if abs(skewness) > 1:
                # Add 1 to avoid log(0)
                gdp_data = np.log10(gdp_data + 1)
                xlabel = f'{gdp_col} (log scale)'
                title_suffix = ' (Log Scale)'
            else:
                xlabel = gdp_col
                title_suffix = ''
            
            # Create histogram
            plt.hist(gdp_data, bins=30, edgecolor='black', alpha=0.7, color='teal')
            plt.xlabel(xlabel, fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.title(f'Distribution of {gdp_col}{title_suffix}', fontsize=16, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('gdp_distribution.png', dpi=150, bbox_inches='tight')
            plt.show()
            print("✓ Created GDP distribution plot")
    else:
        print(f"⚠ Skipping GDP distribution: Column not numeric")
else:
    print("⚠ Skipping GDP distribution: GDP column not found")

# 5. CO2 Emissions vs GDP
if 'CO2 Emissions' in found_columns and 'GDP' in found_columns:
    co2_col = found_columns['CO2 Emissions']
    gdp_col = found_columns['GDP']
    
    if (pd.api.types.is_numeric_dtype(df_clean[co2_col]) and 
        pd.api.types.is_numeric_dtype(df_clean[gdp_col])):
        
        plt.figure(figsize=(12, 8))
        plt.scatter(df_clean[co2_col], df_clean[gdp_col], alpha=0.6, s=50, color='darkgreen')
        plt.xlabel(co2_col, fontsize=12)
        plt.ylabel(gdp_col, fontsize=12)
        plt.title(f'{co2_col} vs {gdp_col}', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('co2_vs_gdp.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✓ Created CO2 vs GDP plot")
    else:
        print(f"⚠ Skipping CO2 vs GDP: Columns not numeric")
else:
    print("⚠ Skipping CO2 vs GDP: Required columns not found")

# 6. Physicians per thousand vs Life Expectancy
if 'Physicians' in found_columns and 'Life Expectancy' in found_columns:
    phys_col = found_columns['Physicians']
    life_col = found_columns['Life Expectancy']
    
    if (pd.api.types.is_numeric_dtype(df_clean[phys_col]) and 
        pd.api.types.is_numeric_dtype(df_clean[life_col])):
        
        plt.figure(figsize=(12, 8))
        plt.scatter(df_clean[phys_col], df_clean[life_col], alpha=0.6, s=50, color='purple')
        plt.xlabel(phys_col, fontsize=12)
        plt.ylabel(life_col, fontsize=12)
        plt.title(f'{phys_col} vs {life_col}', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('physicians_vs_life_expectancy.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✓ Created Physicians vs Life Expectancy plot")
    else:
        print(f"⚠ Skipping Physicians vs Life Expectancy: Columns not numeric")
else:
    print("⚠ Skipping Physicians vs Life Expectancy: Required columns not found")

# 7. Distribution of Unemployment Rate
if 'Unemployment Rate' in found_columns:
    unemp_col = found_columns['Unemployment Rate']
    
    if pd.api.types.is_numeric_dtype(df_clean[unemp_col]):
        plt.figure(figsize=(12, 7))
        
        # Remove any infinite values
        unemp_data = df_clean[unemp_col].replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(unemp_data) > 0:
            # Create histogram with KDE
            sns.histplot(unemp_data, kde=True, bins=25, color='coral')
            plt.xlabel(unemp_col, fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.title(f'Distribution of {unemp_col}', fontsize=16, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('unemployment_distribution.png', dpi=150, bbox_inches='tight')
            plt.show()
            print("✓ Created Unemployment distribution plot")
    else:
        print(f"⚠ Skipping Unemployment distribution: Column not numeric")
else:
    print("⚠ Skipping Unemployment distribution: Column not found")

# FINAL SUMMARY
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"Dataset shape: {df_clean.shape}")
print(f"Total missing values: {df_clean.isnull().sum().sum()}")
print(f"Data types:")
print(df_clean.dtypes.value_counts())

print("\nPlots created:")
plot_files = [
    'missing_values_after_cleaning.png',
    'gdp_vs_life_expectancy.png', 
    'correlation_heatmap.png',
    'gdp_distribution.png',
    'co2_vs_gdp.png',
    'physicians_vs_life_expectancy.png',
    'unemployment_distribution.png'
]

import os
for plot_file in plot_files:
    if os.path.exists(plot_file):
        print(f"  ✓ {plot_file}")
    else:
        print(f"  ✗ {plot_file} (not created)")

print("\n" + "="*60)
print("PROCESS COMPLETE")
print("="*60)