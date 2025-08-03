import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load the CSV file into a pandas DataFrame
df = pd.read_csv('/home/varshith/projects/codealpha_tasks/unemployment_analysis/Unemployment_Rate_upto_11_2020.csv')

# Display the first 5 rows of the DataFrame
print("First 5 rows of the DataFrame:")
print(df.head())

# Display the column names and their data types
print("\nColumn names and their data types:")
df.info()

# Display a summary of the DataFrame's descriptive statistics
print("\nSummary of the DataFrame's descriptive statistics:")
print(df.describe())

# Inspect for missing values
print("Missing values per column:")
print(df.isnull().sum())

# Check for duplicate rows
print("\nNumber of duplicate rows:", df.duplicated().sum())

# Handle duplicate rows by dropping them
df.drop_duplicates(inplace=True)
print("Number of rows after dropping duplicates:", len(df))

# Convert ' Date' column to datetime objects
df[' Date'] = pd.to_datetime(df[' Date'], dayfirst=True)
print("\nData type of ' Date' column after conversion:", df[' Date'].dtype)

# Examine the ' Frequency' column
print("\nUnique values in ' Frequency' column:", df[' Frequency'].unique())

# Print all column names to identify the correct names
print("DataFrame columns:", df.columns)

# Inspect numerical columns for potential outliers or data entry errors using correct column names
print("\nDescriptive statistics for numerical columns:")
print(df[[' Estimated Unemployment Rate (%)', ' Estimated Employed', ' Estimated Labour Participation Rate (%)']].describe())

# Extract month and year from the ' Date' column
df['Month'] = df[' Date'].dt.month
df['Year'] = df[' Date'].dt.year

# Create 'Pre_Post_Covid' column
# Assume pre-Covid is before March 2020 (month < 3 or year < 2020)
df['Pre_Post_Covid'] = df[' Date'].apply(lambda x: 'Pre-Covid' if (x.year < 2020) or (x.year == 2020 and x.month < 3) else 'Post-Covid')

# Display the first few rows with the new columns
print(df.head())

# 1. Generate descriptive statistics for ' Estimated Unemployment Rate (%)'
print("Descriptive statistics for Estimated Unemployment Rate (%):")
print(df[' Estimated Unemployment Rate (%)'].describe())

# 2. Create a histogram of ' Estimated Unemployment Rate (%)'
plt.figure(figsize=(10, 6))
sns.histplot(df[' Estimated Unemployment Rate (%)'], kde=True, bins=30)
plt.title('Distribution of Estimated Unemployment Rate (%)')
plt.xlabel('Estimated Unemployment Rate (%)')
plt.ylabel('Frequency')
plt.show()

# 3. Create a box plot of ' Estimated Unemployment Rate (%)'
plt.figure(figsize=(8, 6))
sns.boxplot(y=df[' Estimated Unemployment Rate (%)'])
plt.title('Box Plot of Estimated Unemployment Rate (%)')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.show()

# 4. Create a line plot of ' Estimated Unemployment Rate (%)' over time
plt.figure(figsize=(14, 7))
sns.lineplot(data=df, x=' Date', y=' Estimated Unemployment Rate (%)')
plt.title('Estimated Unemployment Rate (%) Over Time')
plt.xlabel('Date')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.show()

# 5. Create a box plot of ' Estimated Unemployment Rate (%)' grouped by 'Region'
plt.figure(figsize=(18, 8))
sns.boxplot(data=df, x='Region', y=' Estimated Unemployment Rate (%)')
plt.title('Estimated Unemployment Rate (%) by Region')
plt.xlabel('Region')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# 6. Create a box plot of ' Estimated Unemployment Rate (%)' grouped by 'Pre_Post_Covid'
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='Pre_Post_Covid', y=' Estimated Unemployment Rate (%)')
plt.title('Estimated Unemployment Rate (%) Before and After Covid-19')
plt.xlabel('Period')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.show()

# Sort the DataFrame by the ' Date' column
df_sorted = df.sort_values(by=' Date')

# Create a line plot of the ' Estimated Unemployment Rate (%)' over time
plt.figure(figsize=(14, 7))
sns.lineplot(data=df_sorted, x=' Date', y=' Estimated Unemployment Rate (%)')

# Label the axes and add a title
plt.xlabel('Date')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.title('Estimated Unemployment Rate (%) Over Time')

# Display the plot
plt.show()

# 1. Filter data for Pre-Covid and Post-Covid periods
df_pre_covid = df[df['Pre_Post_Covid'] == 'Pre-Covid']
df_post_covid = df[df['Pre_Post_Covid'] == 'Post-Covid']

# 2. Calculate and print descriptive statistics
print("Descriptive Statistics for Estimated Unemployment Rate (%):")
print("\nPre-Covid Period:")
print(df_pre_covid[' Estimated Unemployment Rate (%)'].describe())
print("\nPost-Covid Period:")
print(df_post_covid[' Estimated Unemployment Rate (%)'].describe())

# 3. Create a box plot comparing the two periods
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='Pre_Post_Covid', y=' Estimated Unemployment Rate (%)')
plt.title('Estimated Unemployment Rate (%) Before and After Covid-19')
plt.xlabel('Period')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.show()

# 4. Perform an independent samples t-test
ttest_result = stats.ttest_ind(df_pre_covid[' Estimated Unemployment Rate (%)'], df_post_covid[' Estimated Unemployment Rate (%)'])

print(f"\nIndependent Samples t-test results:")
print(f"  T-statistic: {ttest_result.statistic:.4f}")
print(f"  P-value: {ttest_result.pvalue:.4f}")

# 1. Group by 'Month' and calculate the mean unemployment rate
monthly_avg_unemployment = df.groupby('Month')[' Estimated Unemployment Rate (%)'].mean().reset_index()

# 2. Create a bar plot for average unemployment rate by month
plt.figure(figsize=(12, 6))
sns.barplot(data=monthly_avg_unemployment, x='Month', y=' Estimated Unemployment Rate (%)', hue='Month', palette='viridis', legend=False)
plt.xlabel('Month')
plt.ylabel('Average Estimated Unemployment Rate (%)')
plt.title('Average Estimated Unemployment Rate (%) by Month')
plt.xticks(rotation=0)
plt.show()

# 3. Create a line plot of ' Estimated Unemployment Rate (%)' over time with 'Region' hue
plt.figure(figsize=(18, 8))
sns.lineplot(data=df_sorted, x=' Date', y=' Estimated Unemployment Rate (%)', hue='Region')
plt.xlabel('Date')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.title('Estimated Unemployment Rate (%) Over Time by Region')
plt.show()

print("## Summary of Key Findings and Policy Implications")

print("\n### Impact of Covid-19")
print("The analysis clearly shows a significant impact of the Covid-19 pandemic on unemployment rates in India.")
print("Descriptive statistics and a box plot comparing the pre-Covid (Jan-Feb 2020) and post-Covid (March-Oct 2020) periods revealed a substantial increase in the estimated unemployment rate.")
print(f"The mean unemployment rate rose from {df_pre_covid[' Estimated Unemployment Rate (%)'].mean():.2f}% before Covid to {df_post_covid[' Estimated Unemployment Rate (%)'].mean():.2f}% during the post-Covid period.")
print("An independent samples t-test confirmed this difference is statistically significant (p-value < 0.05), indicating the pandemic had a profound and measurable effect on the labor market.")
print("The box plot also highlighted a wider spread and higher outliers in unemployment rates during the post-Covid period, suggesting increased volatility and regional disparities.")

print("\n### Identified Patterns and Trends")
print("The time series analysis of the estimated unemployment rate over time showed a sharp spike in unemployment around April-May 2020, coinciding with the nationwide lockdown.")
print("While the bar plot of average unemployment rate by month showed peaks in April and May, this appears to be primarily driven by the Covid-19 shock rather than a consistent, recurring seasonal pattern across all years.")
print("The regional time series plot revealed significant variations in unemployment trends across different states.")
print("Some regions experienced much higher peaks in unemployment during the lockdown compared to others, and the pace of recovery also varied considerably by region.")
print("This highlights that while a national event like Covid-19 has a broad impact, regional economic structures and responses play a crucial role in shaping unemployment outcomes.")

print("\n### Potential Implications for Economic and Social Policies")
print("The findings underscore the vulnerability of the labor market to large-scale economic shocks like a pandemic.")
print("Policymakers should consider strengthening social safety nets and unemployment benefits to support individuals during such crises.")
print("Targeted interventions may be necessary for regions that are particularly hard-hit or have slower recovery rates.")
print("Understanding the regional disparities in unemployment trends is crucial for designing effective place-based policies.")
print("Investing in diversified regional economies and adaptable workforce training programs could help mitigate the impact of future shocks and reduce regional inequalities in unemployment.")
print("The data suggests the need for timely and granular data collection on labor market indicators to enable rapid assessment and response during economic downturns.")