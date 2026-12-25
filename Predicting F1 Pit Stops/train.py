import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold, train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression

# Import the Triple-Threat Tree Models
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import optuna
import gc
import warnings
warnings.filterwarnings('ignore')

# =========================================================
# 1. FEATURE ENGINEERING & GLOBAL TRACK STATES
# =========================================================
def extract_hybrid_features(df):
    print("Extracting global and temporal features...")
    df = df.copy()
    
    # Global Race Conditions (Safety Car / Rain Detection)
    global_pace = df.groupby(['Year', 'Race', 'LapNumber'])['LapTime (s)'].mean().reset_index()
    global_pace.rename(columns={'LapTime (s)': 'Global_Avg_LapTime'}, inplace=True)
    df = df.merge(global_pace, on=['Year', 'Race', 'LapNumber'], how='left')
    
    global_pace_change = df.groupby(['Year', 'Race', 'LapNumber'])['Global_Avg_LapTime'].first().reset_index()
    global_pace_change['Prev_Global_Pace'] = global_pace_change.groupby(['Year', 'Race'])['Global_Avg_LapTime'].shift(1)
    global_pace_change['Global_Pace_Drop'] = global_pace_change['Global_Avg_LapTime'] - global_pace_change['Prev_Global_Pace']
    df = df.merge(global_pace_change[['Year', 'Race', 'LapNumber', 'Global_Pace_Drop']], on=['Year', 'Race', 'LapNumber'], how='left')
    
    # Personal Pace Metrics
    df = df.sort_values(by=['Year', 'Race', 'Driver', 'LapNumber']).reset_index(drop=True)
    df['Prev_LapTime'] = df.groupby(['Year', 'Race', 'Driver'])['LapTime (s)'].shift(1)
    df['Personal_Pace_Drop'] = df['LapTime (s)'] - df['Prev_LapTime']
    df['Pace_vs_Grid'] = df['LapTime (s)'] - df['Global_Avg_LapTime']
    
    # Stint & Wear Context
    df['Degradation_Rate'] = df['Cumulative_Degradation'] / df['TyreLife'].replace(0, 1)
    df['Laps_Remaining'] = 1.0 - df['RaceProgress']
    
    # Unique IDs
    df['Stint_ID'] = df['Year'].astype(str) + "_" + df['Race'] + "_" + df['Driver'] + "_" + df['Stint'].astype(str)
    df['Race_ID'] = df['Year'].astype(str) + "_" + df['Race']
    
    # Categorical Encoding
    df = pd.get_dummies(df, columns=['Compound'], drop_first=False)
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)
    
    return df.fillna(0)

# =========================================================
# 2. DEEP LEARNING SEQUENCE PREP
# =========================================================
def create_padded_sequences(df, feature_cols, window_size=5):
    X_seq, indices = [], []
    grouped = df.groupby('Stint_ID')
    
    for _, group in grouped:
        vals = group[feature_cols].values
        group_indices = group.index.values
        
        for i in range(len(group)):
            start_idx = max(0, i - window_size + 1)
            seq = vals[start_idx : i + 1]
            if len(seq) < window_size:
                padding = np.zeros((window_size - len(seq), vals.shape[1]))
                seq = np.vstack([padding, seq])
            X_seq.append(seq)
            indices.append(group_indices[i])
            
    X_seq = np.array(X_seq)
    sort_idx = np.argsort(np.array(indices))
    return X_seq[sort_idx]

# =========================================================
# 3. PYTORCH GRU ARCHITECTURE
# =========================================================
class TemporalPitPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=2):
        super(TemporalPitPredictor, self).__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        gru_out, _ = self.gru(x)
        return self.fc(gru_out[:, -1, :])

def train_gru(X_tr, y_tr, X_va, y_va, input_dim, device, epochs=8):
    model = TemporalPitPredictor(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr)), batch_size=1024, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_va)), batch_size=1024, shuffle=False)
    
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X).squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            
    model.eval()
    preds = []
    with torch.no_grad():
        for batch_X in val_loader:
            batch_X = batch_X[0].to(device)
            preds.extend(model(batch_X).squeeze().cpu().numpy())
            
    # Free up PyTorch GPU memory
    del model, optimizer, train_loader, val_loader
    torch.cuda.empty_cache()
    
    return np.array(preds)

# =========================================================
# 4. MAIN PIPELINE (OOM-SAFE OPTUNA STACKING)
# =========================================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Starting Advanced Kaggle Pipeline on {device} ---")
    
    # 1. Load Data
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')
    
    # 2. Extract Features
    train_df = extract_hybrid_features(train)
    test_df = extract_hybrid_features(test)
    
    cols_to_drop = ['id', 'Driver', 'Race', 'Year', 'Stint_ID', 'Race_ID']
    features = [c for c in train_df.columns if c not in cols_to_drop and c != 'PitNextLap']
    for c in features:
        if c not in test_df.columns: test_df[c] = 0
    
    # 3. Scale
    scaler = StandardScaler()
    train_df[features] = scaler.fit_transform(train_df[features])
    test_df[features] = scaler.transform(test_df[features])
    
    # 4. Sequences
    WINDOW = 5
    X_train_seq = create_padded_sequences(train_df, features, window_size=WINDOW)
    X_test_seq = create_padded_sequences(test_df, features, window_size=WINDOW)
    y_train_all = train_df['PitNextLap'].values
    
    # =========================================================
    # STAGE 1: GRU OOF PREDICTIONS
    # =========================================================
    print("\n[Stage 1] Generating GRU Temporal Confidences (3-Fold OOF)...")
    gru_train_preds = np.zeros(len(train_df))
    gkf = GroupKFold(n_splits=3)
    
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train_seq, y_train_all, groups=train_df['Race_ID'])):
        print(f"  -> GRU Fold {fold+1}/3")
        gru_train_preds[va_idx] = train_gru(
            X_train_seq[tr_idx], y_train_all[tr_idx], 
            X_train_seq[va_idx], y_train_all[va_idx], 
            input_dim=len(features), device=device
        )
        
    print("  -> Training Final Full-Data GRU for Test Set...")
    gru_test_preds = train_gru(
        X_train_seq, y_train_all, X_test_seq, np.zeros(len(X_test_seq)), 
        input_dim=len(features), device=device, epochs=10
    )

    # Prepare Meta-Features
    train_df['GRU_Confidence'] = gru_train_preds
    test_df['GRU_Confidence'] = gru_test_preds
    meta_features = features + ['GRU_Confidence']
    
    X_meta = train_df[meta_features]
    y_meta = train_df['PitNextLap']
    X_test_meta = test_df[meta_features]

    # Free up RAM before heavy Optuna loop
    del X_train_seq, X_test_seq, train_df
    gc.collect()

    # =========================================================
    # STAGE 2: OOM-SAFE OPTUNA & TRIPLE GPU STACKING
    # =========================================================
    print("\n[Stage 2] Optuna Optimizing Level-2 Stacking (LGBM + XGB + CAT)...")
    
    def objective(trial):
        # Hyperparameters for LightGBM
        lgb_params = {
            'n_estimators': trial.suggest_int('lgb_trees', 300, 700),
            'learning_rate': trial.suggest_float('lgb_lr', 0.01, 0.1, log=True),
            'max_depth': trial.suggest_int('lgb_depth', 5, 12),
            'device_type': 'gpu', # Use GPU
            'random_state': 42,
            'verbose': -1
        }
        
        # Hyperparameters for XGBoost
        xgb_params = {
            'n_estimators': trial.suggest_int('xgb_trees', 300, 700),
            'learning_rate': trial.suggest_float('xgb_lr', 0.01, 0.1, log=True),
            'max_depth': trial.suggest_int('xgb_depth', 5, 10),
            'tree_method': 'hist',
            'device': 'cuda', # Use GPU
            'random_state': 42,
            'verbosity': 0
        }
        
        # Hyperparameters for CatBoost
        cat_params = {
            'iterations': trial.suggest_int('cat_iters', 300, 700),
            'learning_rate': trial.suggest_float('cat_lr', 0.01, 0.1, log=True),
            'depth': trial.suggest_int('cat_depth', 4, 10),
            'task_type': 'GPU', # Use GPU
            'random_seed': 42,
            'verbose': 0
        }

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_lgb = np.zeros(len(X_meta))
        oof_xgb = np.zeros(len(X_meta))
        oof_cat = np.zeros(len(X_meta))
        
        # --- THE OOM-SAFE FOLD LOOP ---
        for train_idx, val_idx in skf.split(X_meta, y_meta):
            X_tr, y_tr = X_meta.iloc[train_idx], y_meta.iloc[train_idx]
            X_vl, y_vl = X_meta.iloc[val_idx], y_meta.iloc[val_idx]
            
            # 1. LightGBM
            model_lgb = LGBMClassifier(**lgb_params)
            model_lgb.fit(X_tr, y_tr)
            oof_lgb[val_idx] = model_lgb.predict_proba(X_vl)[:, 1]
            
            # 2. XGBoost
            model_xgb = XGBClassifier(**xgb_params)
            model_xgb.fit(X_tr, y_tr)
            oof_xgb[val_idx] = model_xgb.predict_proba(X_vl)[:, 1]
            
            # 3. CatBoost
            model_cat = CatBoostClassifier(**cat_params)
            model_cat.fit(X_tr, y_tr)
            oof_cat[val_idx] = model_cat.predict_proba(X_vl)[:, 1]
            
            # THE FIX: Aggressive Memory Management
            del X_tr, y_tr, X_vl, y_vl
            del model_lgb, model_xgb, model_cat
            gc.collect()
            torch.cuda.empty_cache() # Clear VRAM explicitly

        # Level 2 Meta-Learner Data
        X_level2 = pd.DataFrame({
            'lgb': oof_lgb, 'xgb': oof_xgb, 'cat': oof_cat
        })
        
        meta_model = LogisticRegression()
        
        # Internal CV for Meta-Learner
        meta_score = np.mean([
            accuracy_score(y_meta.iloc[val_idx], 
                           meta_model.fit(X_level2.iloc[train_idx], y_meta.iloc[train_idx])
                                     .predict(X_level2.iloc[val_idx]))
            for train_idx, val_idx in StratifiedKFold(n_splits=3).split(X_level2, y_meta)
        ])
        
        del X_level2, meta_model
        gc.collect()
        
        return meta_score

    # Optuna Execution
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize')
    print("Hunting for optimal parameters (running 15 trials)...")
    # study.optimize(objective, n_trials=15, show_progress_bar=True)
    
    best_p = study.best_params
    print(f"\nBest Optuna Parameters Found:\n{best_p}")

# =========================================================
    # STAGE 3: FINAL TRAINING & PREDICTION (CORRECTED)
    # =========================================================
    print("\n[Stage 3] Retraining optimal models on 100% of data...")
    
    # Hardcoding the best parameters so you don't have to wait 40 minutes again!
    best_p = {
        'lgb_trees': 454, 'lgb_lr': 0.09921063615399268, 'lgb_depth': 6, 
        'xgb_trees': 621, 'xgb_lr': 0.06793046188151877, 'xgb_depth': 8, 
        'cat_iters': 545, 'cat_lr': 0.05863395819877157, 'cat_depth': 5
    }
    
    # Explicitly mapping to the correct kwargs to prevent TypeError
    best_lgb = {
        'n_estimators': best_p['lgb_trees'],
        'learning_rate': best_p['lgb_lr'],
        'max_depth': best_p['lgb_depth'],
        'device_type': 'gpu', 
        'random_state': 42, 
        'verbose': -1
    }
    
    best_xgb = {
        'n_estimators': best_p['xgb_trees'],
        'learning_rate': best_p['xgb_lr'],
        'max_depth': best_p['xgb_depth'],
        'tree_method': 'hist', 
        'device': 'cuda', 
        'random_state': 42, 
        'verbosity': 0
    }
    
    best_cat = {
        'iterations': best_p['cat_iters'],
        'learning_rate': best_p['cat_lr'],
        'depth': best_p['cat_depth'],
        'task_type': 'GPU', 
        'random_seed': 42, 
        'verbose': 0
    }
    
    # Train Base Models on ALL training meta-data
    print("Training final LightGBM...")
    model_lgb = LGBMClassifier(**best_lgb).fit(X_meta, y_meta)
    
    print("Training final XGBoost...")
    model_xgb = XGBClassifier(**best_xgb).fit(X_meta, y_meta)
    
    print("Training final CatBoost...")
    model_cat = CatBoostClassifier(**best_cat).fit(X_meta, y_meta)
    
    # Generate Training Level-2 Features to fit the Meta-Learner
    print("Training Level-2 Meta Learner...")
    train_level2 = pd.DataFrame({
        'lgb': model_lgb.predict_proba(X_meta)[:, 1],
        'xgb': model_xgb.predict_proba(X_meta)[:, 1],
        'cat': model_cat.predict_proba(X_meta)[:, 1]
    })
    
    meta_model = LogisticRegression().fit(train_level2, y_meta)
    
    # Generate Test Level-2 Features
    test_level2 = pd.DataFrame({
        'lgb': model_lgb.predict_proba(X_test_meta)[:, 1],
        'xgb': model_xgb.predict_proba(X_test_meta)[:, 1],
        'cat': model_cat.predict_proba(X_test_meta)[:, 1]
    })
    
    # Final Meta-Predictions
    print("Generating Final Test Predictions...")
    final_test_probs = meta_model.predict_proba(test_level2)[:, 1]
    
    submission = pd.DataFrame({
        'id': test['id'],
        'PitNextLap': final_test_probs
    })
    submission.to_csv('ultimate_oom_stacking_submission.csv', index=False)
    print("Success! Predictions saved to 'ultimate_oom_stacking_submission.csv'!")