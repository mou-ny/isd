{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# World Data 2023 - Comprehensive Data Analysis\n",
    "## A Complete Data Treatment and Analysis Project\n",
    "\n",
    "**Dataset:** Countries of the World 2023 (Kaggle)  \n",
    "**Selected Variables:** Country, Population, GDP, Life Expectancy, CO2 Emissions, Population Density  \n",
    "**Objective:** Clean, analyze, and extract insights from global country data\n",
    "\n",
    "---"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Table of Contents\n",
    "\n",
    "1. [Dataset Description](#1-dataset-description)\n",
    "2. [Load and Explore Data](#2-load-and-explore-data)\n",
    "3. [Data Cleaning](#3-data-cleaning)\n",
    "4. [Univariate and Bivariate Analysis](#4-univariate-and-bivariate-analysis)\n",
    "5. [Visualizations](#5-visualizations)\n",
    "6. [Key Findings and Insights](#6-key-findings-and-insights)\n",
    "7. [Final Report](#7-final-report)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Dataset Description\n",
    "\n",
    "### About the Dataset\n",
    "\n",
    "The **Countries of the World 2023** dataset provides comprehensive information about countries worldwide. For this analysis, we focus on 6 key variables that tell a compelling story about global development, health, and environmental impact:\n",
    "\n",
    "| Column | Description | Type |\n",
    "|--------|-------------|------|\n",
    "| **Country** | Country name | Categorical |\n",
    "| **Population** | Total population | Numerical |\n",
    "| **GDP** | Gross Domestic Product (USD) | Numerical |\n",
    "| **Life Expectancy** | Average life expectancy (years) | Numerical |\n",
    "| **CO2 Emissions** | Carbon dioxide emissions | Numerical |\n",
    "| **Density** | Population density (people per km²) | Numerical |\n",
    "\n",
    "These variables allow us to explore relationships between economic development, population characteristics, health outcomes, and environmental impact."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load and Explore Data\n",
    "\n",
    "### 2.1 Setup and Import Libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Import required libraries\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import warnings\n",
    "\n",
    "# Configuration\n",
    "warnings.filterwarnings('ignore')\n",
    "sns.set_style('whitegrid')\n",
    "plt.rcParams['figure.figsize'] = (12, 6)\n",
    "pd.set_option('display.max_columns', None)\n",
    "\n",
    "print(\"✅ Libraries imported successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.2 Load Dataset from Local Path"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load the dataset from local path\n",
    "file_path = r\"C:\\Users\\Mouny\\Desktop\\isd\\world-data-2023.csv\"\n",
    "\n",
    "df = pd.read_csv(file_path)\n",
    "\n",
    "print(f\"✅ Dataset loaded successfully!\")\n",
    "print(f\"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns\")\n",
    "print(f\"\\nColumns in the dataset: {df.columns.tolist()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.3 Verify Our 6 Columns"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check if we have exactly 6 columns\n",
    "print(f\"Number of columns: {len(df.columns)}\")\n",
    "print(f\"\\nColumn names:\")\n",
    "for i, col in enumerate(df.columns, 1):\n",
    "    print(f\"  {i}. {col}\")\n",
    "\n",
    "# If column names are different, we'll rename them for consistency\n",
    "# This ensures the rest of the notebook works smoothly\n",
    "if len(df.columns) == 6:\n",
    "    expected_names = ['Country', 'Population', 'GDP', 'Life_Expectancy', 'CO2_Emissions', 'Density']\n",
    "    df.columns = expected_names\n",
    "    print(f\"\\n✅ Columns standardized for analysis!\")\n",
    "else:\n",
    "    print(f\"\\n⚠️ Warning: Expected 6 columns, but found {len(df.columns)}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2.4 Initial Data Exploration"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Display first rows\n",
    "print(\"First 10 rows of the dataset:\")\n",
    "df.head(10)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Display last rows\n",
    "print(\"Last 5 rows of the dataset:\")\n",
    "df.tail()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Dataset structure information\n",
    "print(\"Dataset Information:\")\n",
    "print(\"=\" * 60)\n",
    "df.info()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Summary statistics\n",
    "print(\"Statistical Summary:\")\n",
    "print(\"=\" * 60)\n",
    "df.describe()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check data types\n",
    "print(\"Data Types:\")\n",
    "print(\"=\" * 60)\n",
    "print(df.dtypes)\n",
    "print(f\"\\nShape: {df.shape}\")\n",
    "print(f\"Number of countries: {df['Country'].nunique()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Data Cleaning\n",
    "\n",
    "### 3.1 Missing Values Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check for missing values\n",
    "missing_values = df.isnull().sum()\n",
    "missing_percentage = (missing_values / len(df)) * 100\n",
    "\n",
    "missing_df = pd.DataFrame({\n",
    "    'Missing_Values': missing_values,\n",
    "    'Percentage': missing_percentage\n",
    "})\n",
    "\n",
    "print(\"Missing Values Summary:\")\n",
    "print(\"=\" * 60)\n",
    "print(missing_df)\n",
    "print(f\"\\nTotal missing values: {missing_values.sum()}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize missing values\n",
    "if missing_values.sum() > 0:\n",
    "    missing_plot_df = missing_df[missing_df['Missing_Values'] > 0].sort_values('Percentage', ascending=True)\n",
    "    \n",
    "    if len(missing_plot_df) > 0:\n",
    "        plt.figure(figsize=(10, 6))\n",
    "        plt.barh(missing_plot_df.index, missing_plot_df['Percentage'], color='coral', edgecolor='black')\n",
    "        plt.xlabel('Percentage of Missing Values (%)', fontsize=12)\n",
    "        plt.ylabel('Column', fontsize=12)\n",
    "        plt.title('Missing Values by Column', fontsize=14, fontweight='bold')\n",
    "        plt.grid(axis='x', alpha=0.3)\n",
    "        \n",
    "        # Add percentage labels\n",
    "        for i, v in enumerate(missing_plot_df['Percentage']):\n",
    "            plt.text(v + 0.5, i, f'{v:.1f}%', va='center')\n",
    "        \n",
    "        plt.tight_layout()\n",
    "        plt.show()\n",
    "    else:\n",
    "        print(\"✅ No missing values found!\")\n",
    "else:\n",
    "    print(\"✅ No missing values found in the dataset!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3.2 Handling Missing Values"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Create a copy for cleaning\n",
    "df_clean = df.copy()\n",
    "\n",
    "print(\"Cleaning Strategy:\")\n",
    "print(\"=\" * 60)\n",
    "\n",
    "# For numerical columns, we'll use median imputation\n",
    "numerical_cols = ['Population', 'GDP', 'Life_Expectancy', 'CO2_Emissions', 'Density']\n",
    "\n",
    "for col in numerical_cols:\n",
    "    missing_count = df_clean[col].isnull().sum()\n",
    "    if missing_count > 0:\n",
    "        median_value = df_clean[col].median()\n",
    "        df_clean[col].fillna(median_value, inplace=True)\n",
    "        print(f\"✓ {col}: Filled {missing_count} missing values with median ({median_value:.2f})\")\n",
    "    else:\n",
    "        print(f\"✓ {col}: No missing values\")\n",
    "\n",
    "# For Country column, drop rows if any are missing (shouldn't happen)\n",
    "if df_clean['Country'].isnull().sum() > 0:\n",
    "    df_clean = df_clean.dropna(subset=['Country'])\n",
    "    print(f\"✓ Dropped rows with missing Country names\")\n",
    "\n",
    "print(f\"\\n✅ Missing values after cleaning: {df_clean.isnull().sum().sum()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3.3 Checking for Duplicates"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Check for duplicate rows\n",
    "duplicates = df_clean.duplicated().sum()\n",
    "print(f\"Number of duplicate rows: {duplicates}\")\n",
    "\n",
    "if duplicates > 0:\n",
    "    print(\"\\nDuplicate rows:\")\n",
    "    print(df_clean[df_clean.duplicated(keep=False)].sort_values('Country'))\n",
    "    \n",
    "    df_clean = df_clean.drop_duplicates()\n",
    "    print(f\"\\n✅ Duplicates removed. New shape: {df_clean.shape}\")\n",
    "else:\n",
    "    print(\"✅ No duplicate rows found!\")\n",
    "\n",
    "# Check for duplicate country names\n",
    "duplicate_countries = df_clean['Country'].duplicated().sum()\n",
    "print(f\"\\nDuplicate country names: {duplicate_countries}\")\n",
    "\n",
    "if duplicate_countries > 0:\n",
    "    print(\"\\nDuplicate countries:\")\n",
    "    print(df_clean[df_clean['Country'].duplicated(keep=False)].sort_values('Country'))\n",
    "    df_clean = df_clean.drop_duplicates(subset=['Country'], keep='first')\n",
    "    print(f\"\\n✅ Duplicate countries removed. New shape: {df_clean.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3.4 Data Type Verification and Conversion"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"Data types before conversion:\")\n",
    "print(\"=\" * 60)\n",
    "print(df_clean.dtypes)\n",
    "\n",
    "# Ensure numerical columns are numeric\n",
    "for col in numerical_cols:\n",
    "    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')\n",
    "\n",
    "print(\"\\nData types after conversion:\")\n",
    "print(\"=\" * 60)\n",
    "print(df_clean.dtypes)\n",
    "\n",
    "print(\"\\n✅ Data types verified and corrected!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3.5 Outlier Detection"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Detect outliers using IQR method\n",
    "def detect_outliers_iqr(data, column):\n",
    "    Q1 = data[column].quantile(0.25)\n",
    "    Q3 = data[column].quantile(0.75)\n",
    "    IQR = Q3 - Q1\n",
    "    lower_bound = Q1 - 1.5 * IQR\n",
    "    upper_bound = Q3 + 1.5 * IQR\n",
    "    \n",
    "    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]\n",
    "    return len(outliers), lower_bound, upper_bound, outliers\n",
    "\n",
    "print(\"Outlier Analysis (IQR Method):\")\n",
    "print(\"=\" * 60)\n",
    "\n",
    "for col in numerical_cols:\n",
    "    n_outliers, lower, upper, outlier_data = detect_outliers_iqr(df_clean, col)\n",
    "    print(f\"\\n{col}:\")\n",
    "    print(f\"  Outliers detected: {n_outliers}\")\n",
    "    print(f\"  Normal range: [{lower:.2f}, {upper:.2f}]\")\n",
    "    if n_outliers > 0 and n_outliers <= 5:\n",
    "        print(f\"  Outlier countries: {outlier_data['Country'].tolist()}\")\n",
    "\n",
    "# Note: We keep outliers as they represent real countries (e.g., China, India for population)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3.6 Data Cleaning Summary"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"=\" * 60)\n",
    "print(\"DATA CLEANING SUMMARY\")\n",
    "print(\"=\" * 60)\n",
    "print(f\"Original dataset shape: {df.shape}\")\n",
    "print(f\"Cleaned dataset shape: {df_clean.shape}\")\n",
    "print(f\"Rows removed: {df.shape[0] - df_clean.shape[0]}\")\n",
    "print(f\"\\nCleaning Steps Performed:\")\n",
    "print(f\"  ✓ Missing values handled: {df.isnull().sum().sum()} → {df_clean.isnull().sum().sum()}\")\n",
    "print(f\"  ✓ Duplicates removed: {duplicates}\")\n",
    "print(f\"  ✓ Data types verified and corrected\")\n",
    "print(f\"  ✓ Outliers identified (kept as valid data)\")\n",
    "print(f\"\\nData Quality Metrics:\")\n",
    "print(f\"  - Completeness: {(1 - df_clean.isnull().sum().sum()/(df_clean.shape[0]*df_clean.shape[1]))*100:.2f}%\")\n",
    "print(f\"  - Uniqueness: {(df_clean['Country'].nunique()/len(df_clean))*100:.2f}%\")\n",
    "print(\"\\n✅ Dataset is now clean and ready for analysis!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Univariate and Bivariate Analysis\n",
    "\n",
    "### 4.1 Univariate Analysis - Distribution of Each Variable"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Descriptive statistics for each numerical variable\n",
    "print(\"Descriptive Statistics for Each Variable:\")\n",
    "print(\"=\" * 60)\n",
    "\n",
    "for col in numerical_cols:\n",
    "    print(f\"\\n{col}:\")\n",
    "    print(f\"  Mean: {df_clean[col].mean():,.2f}\")\n",
    "    print(f\"  Median: {df_clean[col].median():,.2f}\")\n",
    "    print(f\"  Std Dev: {df_clean[col].std():,.2f}\")\n",
    "    print(f\"  Min: {df_clean[col].min():,.2f}\")\n",
    "    print(f\"  Max: {df_clean[col].max():,.2f}\")\n",
    "    print(f\"  Skewness: {df_clean[col].skew():.2f}\")\n",
    "    print(f\"  Kurtosis: {df_clean[col].kurtosis():.2f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4.2 Bivariate Analysis - Relationships Between Variables"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Correlation analysis\n",
    "correlation_matrix = df_clean[numerical_cols].corr()\n",
    "\n",
    "print(\"Correlation Matrix:\")\n",
    "print(\"=\" * 60)\n",
    "print(correlation_matrix.round(3))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Identify strongest correlations\n",
    "print(\"\\nStrongest Correlations (excluding diagonal):\")\n",
    "print(\"=\" * 60)\n",
    "\n",
    "# Get correlations in a list format\n",
    "corr_pairs = []\n",
    "for i in range(len(correlation_matrix.columns)):\n",
    "    for j in range(i+1, len(correlation_matrix.columns)):\n",
    "        corr_pairs.append((\n",
    "            correlation_matrix.columns[i],\n",
    "            correlation_matrix.columns[j],\n",
    "            correlation_matrix.iloc[i, j]\n",
    "        ))\n",
    "\n",
    "# Sort by absolute correlation\n",
    "corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)\n",
    "\n",
    "for var1, var2, corr in corr_pairs[:5]:\n",
    "    print(f\"{var1} vs {var2}: {corr:.3f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4.3 Top and Bottom Countries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Top 10 countries by different metrics\n",
    "print(\"Top 10 Countries by Population:\")\n",
    "print(df_clean.nlargest(10, 'Population')[['Country', 'Population']])\n",
    "\n",
    "print(\"\\nTop 10 Countries by GDP:\")\n",
    "print(df_clean.nlargest(10, 'GDP')[['Country', 'GDP']])\n",
    "\n",
    "print(\"\\nTop 10 Countries by Life Expectancy:\")\n",
    "print(df_clean.nlargest(10, 'Life_Expectancy')[['Country', 'Life_Expectancy']])\n",
    "\n",
    "print(\"\\nTop 10 Countries by CO2 Emissions:\")\n",
    "print(df_clean.nlargest(10, 'CO2_Emissions')[['Country', 'CO2_Emissions']])"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Visualizations\n",
    "\n",
    "### 5.1 Histogram - Population Distribution"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(12, 6))\n",
    "plt.hist(df_clean['Population'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)\n",
    "plt.xlabel('Population', fontsize=12)\n",
    "plt.ylabel('Frequency (Number of Countries)', fontsize=12)\n",
    "plt.title('Distribution of Population Across Countries', fontsize=14, fontweight='bold')\n",
    "plt.grid(axis='y', alpha=0.3)\n",
    "\n",
    "# Add statistical annotations\n",
    "mean_pop = df_clean['Population'].mean()\n",
    "median_pop = df_clean['Population'].median()\n",
    "plt.axvline(mean_pop, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_pop:,.0f}')\n",
    "plt.axvline(median_pop, color='green', linestyle='--', linewidth=2, label=f'Median: {median_pop:,.0f}')\n",
    "plt.legend()\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print(f\"Interpretation: The population distribution is highly right-skewed, \")\n",
    "print(f\"with most countries having populations below {median_pop:,.0f}, \")\n",
    "print(f\"while a few populous countries (outliers) significantly raise the mean.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 5.2 Boxplot - Life Expectancy Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n",
    "\n",
    "# Single boxplot\n",
    "axes[0].boxplot(df_clean['Life_Expectancy'].dropna(), vert=True, patch_artist=True,\n",
    "                boxprops=dict(facecolor='lightgreen', alpha=0.7),\n",
    "                medianprops=dict(color='red', linewidth=2),\n",
    "                whiskerprops=dict(linewidth=1.5),\n",
    "                capprops=dict(linewidth=1.5))\n",
    "axes[0].set_ylabel('Life Expectancy (years)', fontsize=12)\n",
    "axes[0].set_title('Life Expectancy Distribution', fontsize=14, fontweight='bold')\n",
    "axes[0].grid(axis='y', alpha=0.3)\n",
    "\n",
    "# Multiple boxplots for comparison\n",
    "box_data = [df_clean[col].dropna() for col in ['Population', 'GDP', 'Life_Expectancy', 'CO2_Emissions', 'Density']]\n",
    "axes[1].boxplot(box_data, labels=['Population', 'GDP', 'Life Exp.', 'CO2', 'Density'],\n",
    "                patch_artist=True)\n",
    "axes[1].set_ylabel('Normalized Values', fontsize=12)\n",
    "axes[1].set_title('Comparison of All Variables (Scaled)', fontsize=14, fontweight='bold')\n",
    "axes[1].tick_params(axis='x', rotation=45)\n",
    "axes[1].set_yscale('log')  # Log scale for better comparison\n",
    "axes[1].grid(axis='y', alpha=0.3)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
    ]
  }
 ]}