import pandas as pd

# 1. Load the files
# Replace '0.95419.csv' with the exact name of the anchor file from the Kaggle notebook
print("Loading submission files...")
anchor_df = pd.read_csv('0.95419.csv') 
ensemble_df = pd.read_csv('ultimate_stacking_submission.csv')

# 2. Sanity Check
# Ensure both files have the exact same rows in the exact same order
if not (anchor_df['id'] == ensemble_df['id']).all():
    raise ValueError("CRITICAL ERROR: The 'id' columns in the two files do not match. Check your sorting!")

# 3. Define the Blend Weights
# We use a conservative blend. The anchor is highly accurate, but the ensemble provides 
# a completely different mathematical perspective (GRU + Random Forest + Gradient Boosting).
ANCHOR_WEIGHT = 0.95
ENSEMBLE_WEIGHT = 0.05

print(f"Applying blend: {ANCHOR_WEIGHT*100}% Anchor + {ENSEMBLE_WEIGHT*100}% Custom Ensemble...")

# 4. Perform the Mathematical Blend
final_submission = anchor_df.copy()
final_submission['PitNextLap'] = (anchor_df['PitNextLap'] * ANCHOR_WEIGHT) + (ensemble_df['PitNextLap'] * ENSEMBLE_WEIGHT)

# Optional: Clip values to ensure probabilities stay strictly between 0 and 1
final_submission['PitNextLap'] = final_submission['PitNextLap'].clip(0, 1)

# 5. Save the Output
final_submission.to_csv('final_blended_submission_0954_plus.csv', index=False)
print("Success! File saved as 'final_blended_submission_0954_plus.csv'")