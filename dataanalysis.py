import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Data Loading and Exploration ---

print("--- Task 1: Data Loading and Exploration ---")
print("Loading the Iris dataset...")

try:
    # Load the Iris dataset from a public URL.
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
    df = pd.read_csv(url, header=None, names=columns)
    print("Dataset loaded successfully.")

    # Display the first few rows to inspect the data structure.
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # Check the data types and look for any missing values.
    print("\nDataset Information (data types and non-null counts):")
    df.info()
    
    # Check for missing values in each column.
    print("\nChecking for missing values (isnull().sum()):")
    missing_values = df.isnull().sum()
    print(missing_values)

    # Note: Since there are no missing values in this dataset, no cleaning is required.
    # If there were, you could use methods like df.dropna() or df.fillna()
    # to handle them, depending on the context.
    
except Exception as e:
    print(f"Error: Could not load the dataset. Please check your internet connection or the URL.")
    print(f"Details: {e}")
    exit() # Exit the script if data loading fails

# --- 2. Basic Data Analysis ---

print("\n--- Task 2: Basic Data Analysis ---")

# Compute basic statistics for all numerical columns.
print("\nStatistical summary of numerical columns:")
print(df.describe())
# Observation: This provides a quick overview of the data's distribution,
# including mean, standard deviation, and quartile ranges.

# Group the data by species ('class') and compute the mean of all numerical features.
print("\nMean values of features by species:")
mean_by_species = df.groupby('class').mean()
print(mean_by_species)
# Observation: There are clear differences in average feature values across the
# three species, especially in petal length and width.

# --- 3. Data Visualization ---

print("\n--- Task 3: Data Visualization ---")

# Set up the plotting grid for four visualizations.
plt.style.use('seaborn-v0_8-whitegrid')
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Iris Dataset Visualizations', fontsize=20, y=1.02)

# Visualization 1: Scatter Plot (Relationship between two features)
scatter = axes[0, 0].scatter(
    df['sepal_length'],
    df['petal_length'],
    c=df['class'].astype('category').cat.codes,
    cmap='viridis',
    s=50,
    alpha=0.7
)
axes[0, 0].set_title('Sepal Length vs. Petal Length')
axes[0, 0].set_xlabel('Sepal Length (cm)')
axes[0, 0].set_ylabel('Petal Length (cm)')
# Create a legend to map colors to species
handles, labels = scatter.legend_elements(prop="colors", num_colors=3)
species = df['class'].unique()
axes[0, 0].legend(handles, species, title="Species")

# Visualization 2: Histogram (Distribution of a single feature)
axes[0, 1].hist(df['sepal_width'], bins=15, color='teal', edgecolor='black', alpha=0.8)
axes[0, 1].set_title('Distribution of Sepal Width')
axes[0, 1].set_xlabel('Sepal Width (cm)')
axes[0, 1].set_ylabel('Frequency')

# Visualization 3: Bar Chart (Comparison across categories)
# Plot the average petal length for each species
petal_mean = mean_by_species['petal_length']
petal_mean.plot(kind='bar', ax=axes[1, 0], color=['darkorange', 'purple', 'green'], alpha=0.8)
axes[1, 0].set_title('Average Petal Length by Species')
axes[1, 0].set_xlabel('Species')
axes[1, 0].set_ylabel('Average Petal Length (cm)')
axes[1, 0].tick_params(axis='x', rotation=0)

# Visualization 4: Line Chart (Shows trends/progression)
# Note: Iris is not a time-series dataset. This plot shows the trend of petal length
# for each species as sepal length increases, demonstrating the plot type.
for species_name in df['class'].unique():
    subset = df[df['class'] == species_name].sort_values('sepal_length')
    axes[1, 1].plot(subset['sepal_length'], subset['petal_length'], marker='o', label=species_name)
axes[1, 1].set_title('Petal Length vs. Sepal Length Trend')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend(title="Species")

plt.tight_layout()
plt.show()

# --- 4. Findings and Observations ---

print("\n--- Key Findings and Observations ---")
print("1. **Data Quality:** The dataset is exceptionally clean with no missing values, allowing for direct analysis without any data cleaning steps.")
print("2. **Species Differences:** The analysis confirms significant differences between the three species, particularly in their petal dimensions. *Iris-setosa* has notably smaller petals than the other two species.")
print("3. **Visual Insights from Plots:**")
print("   - **Scatter Plot:** Visually confirms the separation of the three species into distinct clusters based on their sepal and petal measurements. It also shows a strong positive correlation between sepal and petal length.")
print("   - **Histogram:** Reveals that the majority of flowers in the dataset have a sepal width of around 3.0 cm, with the distribution centered around that value.")
print("   - **Bar Chart:** Clearly illustrates the dramatic difference in average petal length across the species, with *Iris-virginica* having the longest and *Iris-setosa* the shortest.")
print("   - **Line Chart:** Demonstrates how petal length tends to increase with sepal length within each species group, a trend that is not easily seen in the other plots.")
