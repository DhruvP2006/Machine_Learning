import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the training data
train_df = pd.read_csv('train.csv')

# Set up the visualization style
sns.set_theme(style="whitegrid")

# 1. Tire Degradation Rates by Compound
# Using a line plot to show the average cumulative degradation over tyre life for each compound
plt.figure(figsize=(10, 6))
sns.lineplot(data=train_df, x='TyreLife', y='Cumulative_Degradation', hue='Compound', errorbar=None)
plt.title('Average Cumulative Degradation over Tyre Life by Compound')
plt.xlabel('Tyre Life (Laps)')
plt.ylabel('Cumulative Degradation')
plt.legend(title='Compound')
plt.tight_layout()
plt.savefig('degradation_by_compound.png')
plt.close()

# 2. TyreLife vs PitNextLap
plt.figure(figsize=(8, 5))
sns.boxplot(data=train_df, x='PitNextLap', y='TyreLife', palette='Set2')
plt.title('Distribution of Tyre Life for Pit vs No-Pit Laps')
plt.xlabel('Pit Next Lap (0 = No, 1 = Yes)')
plt.ylabel('Tyre Life (Laps)')
plt.tight_layout()
plt.savefig('tyrelife_vs_pit.png')
plt.close()

# 3. RaceProgress vs PitNextLap
plt.figure(figsize=(8, 5))
sns.boxplot(data=train_df, x='PitNextLap', y='RaceProgress', palette='Set2')
plt.title('Distribution of Race Progress for Pit vs No-Pit Laps')
plt.xlabel('Pit Next Lap (0 = No, 1 = Yes)')
plt.ylabel('Race Progress (Fraction Completed)')
plt.tight_layout()
plt.savefig('raceprogress_vs_pit.png')
plt.close()

# 4. Correlation Heatmap for key numeric features
cols_of_interest = ['TyreLife', 'RaceProgress', 'Cumulative_Degradation', 'LapTime (s)', 'PitNextLap']
plt.figure(figsize=(8, 6))
corr_matrix = train_df[cols_of_interest].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
plt.title('Correlation Matrix of Key Features')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
plt.close()