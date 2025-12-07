{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# World Data 2023 - Data Analysis Project\n",
    "**Author:** [Your Name]  \n",
    "**Date:** December 2024\n",
    "\n",
    "This notebook demonstrates data cleaning, exploration, and visualization of world countries data including demographics, economics, and environmental metrics."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Import Libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Set visualization style\n",
    "sns.set_style(\"whitegrid\")\n",
    "plt.rcParams['figure.figsize'] = (10, 6)\n",
    "\n",
    "print(\"Libraries imported successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load the Dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load the CSV file\n",
    "df = pd.read_csv('worlddata2023.csv')\n",
    "\n",
    "print(\"Dataset loaded successfully!\")\n",
    "print(f\"\\nDataset shape: {df.shape[0]} rows and {df.shape[1]} columns\")\n",
    "\n",
    "# Display first few rows\n",
    "print(\"\\nFirst 5 rows of the dataset:\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Initial Data Exploration"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\"*80)\n",
    "print(\"INITIAL DATA EXPLORATION\")\n",
    "print(\"=\"*80)\n",
    "\n",
    "# Check column names\n",
    "print(\"\\nColumn names:\")\n",
    "print(df.columns.tolist())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check data types\n",
    "print(\"\\nData types:\")\n",
    "print(df.dtypes)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check dataset info\n",
    "print(\"\\nDataset info:\")\n",
    "df.info()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Basic statistics\n",
    "print(\"\\nBasic statistics:\")\n",
    "df.describe()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Data Cleaning"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 1: Check for Missing Values"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"1. Checking for missing values:\")\n",
    "missing_values = df.isnull().sum()\n",
    "print(missing_values)\n",
    "print(f\"\\nTotal missing values: {missing_values.sum()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 2: Check for Duplicates"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"2. Checking for duplicate rows:\")\n",
    "duplicates = df.duplicated().sum()\n",
    "print(f\"Number of duplicate rows: {duplicates}\")\n",
    "\n",
    "if duplicates > 0:\n",
    "    print(\"Removing duplicates...\")\n",
    "    df = df.drop_duplicates()\n",
    "    print(f\"Duplicates removed. New shape: {df.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 3: Fix Data Types"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"3. Converting data types:\")\n",
    "\n",
    "# Function to clean numeric columns (remove commas, handle missing values)\n",
    "def clean_numeric(column):\n",
    "    \"\"\"Convert string numbers to numeric, handling commas and missing values\"\"\"\n",
    "    # Replace empty strings and spaces with NaN\n",
    "    column = column.replace('', np.nan).replace(' ', np.nan)\n",
    "    # Remove commas from numbers\n",
    "    column = column.astype(str).str.replace(',', '')\n",
    "    # Convert to numeric\n",
    "    return pd.to_numeric(column, errors='coerce')\n",
    "\n",
    "# Columns to convert\n",
    "numeric_columns = ['Density\\n(P/Km2)', 'Co2-Emissions', 'GDP', 'Population']\n",
    "\n",
    "print(\"\\nBefore conversion:\")\n",
    "print(df[numeric_columns].dtypes)\n",
    "\n",
    "# Convert each column\n",
    "for col in numeric_columns:\n",
    "    if col in df.columns:\n",
    "        df[col] = clean_numeric(df[col])\n",
    "        print(f\"Converted {col} to numeric\")\n",
    "\n",
    "print(\"\\nAfter conversion:\")\n",
    "print(df[numeric_columns].dtypes)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 4: Handle Missing Values After Conversion"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"4. Checking missing values after type conversion:\")\n",
    "missing_after = df.isnull().sum()\n",
    "print(missing_after)\n",
    "print(f\"\\nTotal missing values: {missing_after.sum()}\")\n",
    "\n",
    "# Calculate percentage of missing values\n",
    "missing_percent = (df.isnull().sum() / len(df)) * 100\n",
    "print(\"\\nPercentage of missing values:\")\n",
    "print(missing_percent[missing_percent > 0])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 5: Handle Rows with Excessive Missing Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"5. Handling rows with excessive missing data:\")\n",
    "print(f\"Rows before cleaning: {len(df)}\")\n",
    "df_clean = df.dropna(thresh=4)  # Keep rows with at least 4 non-null values\n",
    "print(f\"Rows after cleaning: {len(df_clean)}\")\n",
    "print(f\"Rows removed: {len(df) - len(df_clean)}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 6: Rename Columns for Easier Use"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"6. Renaming columns for easier access:\")\n",
    "df_clean.columns = ['Country', 'Density_PKm2', 'CO2_Emissions', 'GDP', 'Life_Expectancy', 'Population']\n",
    "print(\"Columns renamed:\")\n",
    "print(df_clean.columns.tolist())"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Cleaned Dataset Summary"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\"*80)\n",
    "print(\"CLEANED DATASET SUMMARY\")\n",
    "print(\"=\"*80)\n",
    "print(f\"\\nFinal shape: {df_clean.shape}\")\n",
    "print(\"\\nData types:\")\n",
    "print(df_clean.dtypes)\n",
    "print(\"\\nMissing values:\")\n",
    "print(df_clean.isnull().sum())\n",
    "\n",
    "# Save cleaned dataset\n",
    "df_clean.to_csv('worlddata2023_cleaned.csv', index=False)\n",
    "print(\"\\nCleaned dataset saved as 'worlddata2023_cleaned.csv'\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Univariate Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\"*80)\n",
    "print(\"UNIVARIATE ANALYSIS\")\n",
    "print(\"=\"*80)\n",
    "\n",
    "# Summary statistics for numeric columns\n",
    "print(\"\\nSummary statistics:\")\n",
    "df_clean.describe()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Distribution of each variable\n",
    "print(\"\\nDistribution analysis:\")\n",
    "for col in ['Density_PKm2', 'CO2_Emissions', 'GDP', 'Life_Expectancy', 'Population']:\n",
    "    if col in df_clean.columns:\n",
    "        print(f\"\\n{col}:\")\n",
    "        print(f\"  Mean: {df_clean[col].mean():.2f}\")\n",
    "        print(f\"  Median: {df_clean[col].median():.2f}\")\n",
    "        print(f\"  Std Dev: {df_clean[col].std():.2f}\")\n",
    "        print(f\"  Min: {df_clean[col].min():.2f}\")\n",
    "        print(f\"  Max: {df_clean[col].max():.2f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Bivariate Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\"*80)\n",
    "print(\"BIVARIATE ANALYSIS\")\n",
    "print(\"=\"*80)\n",
    "\n",
    "# Correlation matrix\n",
    "print(\"\\nCorrelation Matrix:\")\n",
    "correlation_matrix = df_clean[['Density_PKm2', 'CO2_Emissions', 'GDP', 'Life_Expectancy', 'Population']].corr()\n",
    "print(correlation_matrix)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Key correlations\n",
    "print(\"\\nKey correlations with Life Expectancy:\")\n",
    "life_exp_corr = correlation_matrix['Life_Expectancy'].sort_values(ascending=False)\n",
    "print(life_exp_corr)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Visualizations"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\"*80)\n",
    "print(\"CREATING VISUALIZATIONS\")\n",
    "print(\"=\"*80)\n",
    "\n",
    "# Create a figure with subplots\n",
    "fig = plt.figure(figsize=(20, 15))\n",
    "\n",
    "# --- PLOT 1: Histogram - Life Expectancy Distribution ---\n",
    "plt.subplot(3, 3, 1)\n",
    "plt.hist(df_clean['Life_Expectancy'].dropna(), bins=20, color='skyblue', edgecolor='black')\n",
    "plt.xlabel('Life Expectancy (years)')\n",
    "plt.ylabel('Frequency')\n",
    "plt.title('Distribution of Life Expectancy Across Countries')\n",
    "plt.grid(axis='y', alpha=0.3)\n",
    "\n",
    "# --- PLOT 2: Histogram - GDP Distribution (Log Scale) ---\n",
    "plt.subplot(3, 3, 2)\n",
    "plt.hist(np.log10(df_clean['GDP'].dropna() + 1), bins=20, color='lightgreen', edgecolor='black')\n",
    "plt.xlabel('GDP (log scale)')\n",
    "plt.ylabel('Frequency')\n",
    "plt.title('Distribution of GDP Across Countries')\n",
    "plt.grid(axis='y', alpha=0.3)\n",
    "\n",
    "# --- PLOT 3: Boxplot - Life Expectancy ---\n",
    "plt.subplot(3, 3, 3)\n",
    "plt.boxplot(df_clean['Life_Expectancy'].dropna(), vert=True)\n",
    "plt.ylabel('Life Expectancy (years)')\n",
    "plt.title('Boxplot of Life Expectancy')\n",
    "plt.grid(axis='y', alpha=0.3)\n",
    "\n",
    "# --- PLOT 4: Scatterplot - GDP vs Life Expectancy ---\n",
    "plt.subplot(3, 3, 4)\n",
    "plt.scatter(df_clean['GDP'], df_clean['Life_Expectancy'], alpha=0.6, c='coral')\n",
    "plt.xlabel('GDP')\n",
    "plt.ylabel('Life Expectancy (years)')\n",
    "plt.title('GDP vs Life Expectancy')\n",
    "plt.xscale('log')\n",
    "plt.grid(alpha=0.3)\n",
    "\n",
    "# --- PLOT 5: Scatterplot - CO2 Emissions vs GDP ---\n",
    "plt.subplot(3, 3, 5)\n",
    "plt.scatter(df_clean['GDP'], df_clean['CO2_Emissions'], alpha=0.6, c='purple')\n",
    "plt.xlabel('GDP')\n",
    "plt.ylabel('CO2 Emissions')\n",
    "plt.title('GDP vs CO2 Emissions')\n",
    "plt.xscale('log')\n",
    "plt.yscale('log')\n",
    "plt.grid(alpha=0.3)\n",
    "\n",
    "# --- PLOT 6: Heatmap - Correlation Matrix ---\n",
    "plt.subplot(3, 3, 6)\n",
    "sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, \n",
    "            square=True, linewidths=1, fmt='.2f')\n",
    "plt.title('Correlation Heatmap')\n",
    "\n",
    "# --- PLOT 7: Bar Plot - Top 10 Countries by Life Expectancy ---\n",
    "plt.subplot(3, 3, 7)\n",
    "top_life = df_clean.nlargest(10, 'Life_Expectancy')[['Country', 'Life_Expectancy']]\n",
    "plt.barh(top_life['Country'], top_life['Life_Expectancy'], color='lightblue')\n",
    "plt.xlabel('Life Expectancy (years)')\n",
    "plt.title('Top 10 Countries by Life Expectancy')\n",
    "plt.gca().invert_yaxis()\n",
    "\n",
    "# --- PLOT 8: Bar Plot - Top 10 Countries by CO2 Emissions ---\n",
    "plt.subplot(3, 3, 8)\n",
    "top_co2 = df_clean.nlargest(10, 'CO2_Emissions')[['Country', 'CO2_Emissions']]\n",
    "plt.barh(top_co2['Country'], top_co2['CO2_Emissions'], color='salmon')\n",
    "plt.xlabel('CO2 Emissions')\n",
    "plt.title('Top 10 Countries by CO2 Emissions')\n",
    "plt.gca().invert_yaxis()\n",
    "\n",
    "# --- PLOT 9: Boxplot - Population Density ---\n",
    "plt.subplot(3, 3, 9)\n",
    "plt.boxplot(df_clean['Density_PKm2'].dropna(), vert=True)\n",
    "plt.ylabel('Density (P/Km2)')\n",
    "plt.title('Boxplot of Population Density')\n",
    "plt.grid(axis='y', alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('world_data_analysis_plots.png', dpi=300, bbox_inches='tight')\n",
    "print(\"\\nAll plots created and saved as 'world_data_analysis_plots.png'\")\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Key Insights"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\"*80)\n",
    "print(\"KEY INSIGHTS\")\n",
    "print(\"=\"*80)\n",
    "\n",
    "# Insight 1: GDP and Life Expectancy Relationship\n",
    "gdp_life_corr = correlation_matrix.loc['GDP', 'Life_Expectancy']\n",
    "print(f\"\\n1. GDP and Life Expectancy Correlation: {gdp_life_corr:.3f}\")\n",
    "print(\"   → Higher GDP countries tend to have higher life expectancy\")\n",
    "\n",
    "# Insight 2: Top polluters\n",
    "print(f\"\\n2. Top 5 CO2 Emitters:\")\n",
    "print(df_clean.nlargest(5, 'CO2_Emissions')[['Country', 'CO2_Emissions']])\n",
    "\n",
    "# Insight 3: Life expectancy range\n",
    "print(f\"\\n3. Life Expectancy Range:\")\n",
    "print(f\"   Highest: {df_clean['Life_Expectancy'].max():.1f} years - {df_clean.loc[df_clean['Life_Expectancy'].idxmax(), 'Country']}\")\n",
    "print(f\"   Lowest: {df_clean['Life_Expectancy'].min():.1f} years - {df_clean.loc[df_clean['Life_Expectancy'].idxmin(), 'Country']}\")\n",
    "print(f\"   Average: {df_clean['Life_Expectancy'].mean():.1f} years\")\n",
    "\n",
    "print(\"\\n\" + \"=\"*80)\n",
    "print(\"ANALYSIS COMPLETE!\")\n",
    "print(\"=\"*80)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}