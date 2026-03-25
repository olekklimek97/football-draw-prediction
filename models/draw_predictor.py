"""
Draw Predictor - ML Model
v2: 28 model features (odds_implied_draw_prob deliberately excluded —
    it lives in the confidence score, not the model, to avoid market bias)
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix
)
import joblib
from pathlib import Path
from datetime import datetime
import shutil


class DrawPredictor:
    """
    Gradient Boosting model for predicting football draws.

    Uses 28 features. Feature engineering (create_features_real.py) produces
    29 columns including odds_implied_draw_prob, but that feature is kept
    OUT of the model on purpose — feeding bookmaker odds into the model
    made it lazy (40%+ feature importance) and reduced accuracy.
    odds_implied_draw_prob is used only in the confidence score at
    prediction time.
    """

    ALLOWED_FEATURES = [
        # Home team (5)
        'home_recent_draws',
        'home_draw_rate',
        'home_avg_goals_scored',
        'home_avg_goals_conceded',
        'home_has_full_history',
        # Away team (5)
        'away_recent_draws',
        'away_draw_rate',
        'away_avg_goals_scored',
        'away_avg_goals_conceded',
        'away_has_full_history',
        # Combined (3)
        'combined_draw_rate',
        'goal_difference_balance',
        'defensive_strength',
        # H2H (4)
        'h2h_matches',
        'h2h_draws',
        'h2h_draw_rate',
        'h2h_recent_draws',
        # League (2)
        'league_draw_rate',
        'league_recent_draw_rate',
        # ELO (3)
        'home_elo',
        'away_elo',
        'elo_difference',
        # Date (3)
        'month',
        'day_of_week',
        'is_weekend',
        # Rest & season (3) — odds_implied_draw_prob deliberately excluded
        'home_rest_days',
        'away_rest_days',
        'season_progress',
    ]

    def __init__(self, model_dir='models'):
        self.model_dir      = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model          = None
        self.feature_columns = None
        print("✓ Draw Predictor initialized")

    def validate_dataframe(self, df, require_target=True):
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame!")
        if require_target and 'is_draw' not in df.columns:
            raise ValueError("Missing target column 'is_draw'!")

        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if df[numeric_cols].isnull().any().any():
            print("⚠️ Found NaN values - filling with smart defaults")
            rate_features = [
                'home_draw_rate', 'away_draw_rate', 'combined_draw_rate',
                'league_draw_rate', 'league_recent_draw_rate', 'h2h_draw_rate',
                'odds_implied_draw_prob'
            ]
            for col in numeric_cols:
                if col in rate_features:
                    df[col] = df[col].fillna(0.25)
                elif col == 'home_rest_days' or col == 'away_rest_days':
                    df[col] = df[col].fillna(7)
                elif col == 'season_progress':
                    df[col] = df[col].fillna(0.5)
                else:
                    df[col] = df[col].fillna(0)

        if np.isinf(df[numeric_cols]).any().any():
            print("⚠️ Found infinite values - clipping")
            df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0)

        return df

    def select_features(self, df):
        available_features = [f for f in self.ALLOWED_FEATURES if f in df.columns]

        if len(available_features) == 0:
            raise ValueError(f"No allowed features found in dataframe!")

        missing_features = set(self.ALLOWED_FEATURES) - set(available_features)
        if missing_features:
            print(f"⚠️ Missing {len(missing_features)} features: {list(missing_features)[:5]}...")

        print(f"✓ Using {len(available_features)} features")
        return available_features

    def prepare_data(self, df, test_size=0.2):
        df = self.validate_dataframe(df, require_target=True)
        if 'date' not in df.columns:
            raise ValueError("DataFrame must have 'date' column!")
        df        = df.sort_values('date').reset_index(drop=True)
        split_idx = int(len(df) * (1 - test_size))
        train_df  = df.iloc[:split_idx].copy()
        test_df   = df.iloc[split_idx:].copy()
        print(f"\n📊 Data Split:")
        print(f"  Train: {len(train_df)} matches ({train_df['is_draw'].mean():.1%} draws)")
        print(f"  Test:  {len(test_df)} matches ({test_df['is_draw'].mean():.1%} draws)")
        return train_df, test_df

    def train_model(self, train_df):
        train_df = self.validate_dataframe(train_df, require_target=True)
        self.feature_columns = self.select_features(train_df)

        X_train    = train_df[self.feature_columns]
        y_train    = train_df['is_draw']
        draw_rate  = y_train.mean()
        not_draw_rate = 1 - draw_rate

        print(f"\n🎯 Class Distribution:")
        print(f"  Draws:     {draw_rate:.1%}")
        print(f"  Not Draws: {not_draw_rate:.1%}")

        sample_weights = np.where(
            y_train == 1,
            not_draw_rate / draw_rate,
            1.0
        )

        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            min_samples_split=50,
            min_samples_leaf=20,
            subsample=0.8,
            n_iter_no_change=10,
            validation_fraction=0.1,
            random_state=42
        )

        print("\n🤖 Training model...")
        self.model.fit(X_train, y_train, sample_weight=sample_weights)
        print("✓ Model trained!")
        self.print_feature_importance()
        return self.model

    def print_feature_importance(self):
        if self.model is None or not hasattr(self.model, 'feature_importances_'):
            return
        importances = pd.DataFrame({
            'feature':    self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print("\n📊 Top 15 Most Important Features:")
        for _, row in importances.head(15).iterrows():
            bar = '█' * int(row['importance'] * 60)
            print(f"  {row['feature']:30s} {row['importance']:.4f} {bar}")

    def evaluate(self, test_df, threshold=0.35):
        if self.model is None:
            raise ValueError("Model not trained!")

        test_df  = self.validate_dataframe(test_df, require_target=True)
        missing  = set(self.feature_columns) - set(test_df.columns)
        if missing:
            raise ValueError(f"Test set missing features: {missing}")

        X_test   = test_df[self.feature_columns]
        y_test   = test_df['is_draw']
        y_proba  = self.model.predict_proba(X_test)[:, 1]
        y_pred   = (y_proba >= threshold).astype(int)

        print("\n" + "="*70)
        print("MODEL EVALUATION")
        print("="*70)
        print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.3f}")
        print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
        print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.3f}")
        try:
            print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.3f}")
        except:
            print(f"ROC-AUC:   N/A")

        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0,0]:3d}")
        print(f"  False Positives: {cm[0,1]:3d}")
        print(f"  False Negatives: {cm[1,0]:3d}")
        print(f"  True Positives:  {cm[1,1]:3d}")
        print("="*70)

        return {
            'accuracy':  accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall':    recall_score(y_test, y_pred, zero_division=0),
            'roc_auc':   roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0
        }

    def predict_draw_probability(self, match_features):
        if self.model is None:
            raise ValueError("Model not trained or loaded!")

        if isinstance(match_features, dict):
            match_features = pd.DataFrame([match_features])

        missing = set(self.feature_columns) - set(match_features.columns)
        if missing:
            raise ValueError(f"Missing features: {missing}")

        rate_features = [
            'home_draw_rate', 'away_draw_rate', 'combined_draw_rate',
            'league_draw_rate', 'league_recent_draw_rate', 'h2h_draw_rate',
            'odds_implied_draw_prob'
        ]
        for col in match_features.columns:
            if col in rate_features:
                match_features[col] = match_features[col].fillna(0.25)
            elif col in ('home_rest_days', 'away_rest_days'):
                match_features[col] = match_features[col].fillna(7)
            elif col == 'season_progress':
                match_features[col] = match_features[col].fillna(0.5)
            else:
                match_features[col] = match_features[col].fillna(0)

        X     = match_features[self.feature_columns]
        proba = self.model.predict_proba(X)[:, 1]
        return proba

    def save_model(self, name='draw_predictor'):
        """
        Save model with timestamped backup.

        Creates:
          - {name}_model.pkl         (active model — always overwritten)
          - {name}_features.pkl      (active feature list)
          - {name}_meta.json         (metadata)
          - backups/{name}_model_{timestamp}.pkl   (safety copy)
          - backups/{name}_features_{timestamp}.pkl
        """
        if self.model is None:
            raise ValueError("No model to save!")

        model_path    = self.model_dir / f'{name}_model.pkl'
        features_path = self.model_dir / f'{name}_features.pkl'
        meta_path     = self.model_dir / f'{name}_meta.json'

        # ── Backup existing model before overwriting ────────────────────
        backup_dir = self.model_dir / 'backups'
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')

        if model_path.exists():
            backup_model = backup_dir / f'{name}_model_{ts}.pkl'
            backup_feat  = backup_dir / f'{name}_features_{ts}.pkl'
            shutil.copy2(model_path, backup_model)
            if features_path.exists():
                shutil.copy2(features_path, backup_feat)
            print(f"\n📦 Previous model backed up → backups/{name}_*_{ts}.pkl")

        # ── Save active model ───────────────────────────────────────────
        joblib.dump(self.model, model_path)
        joblib.dump(self.feature_columns, features_path)

        import json
        metadata = {
            'created':       datetime.now().isoformat(),
            'n_features':    len(self.feature_columns),
            'features':      self.feature_columns,
            'model_type':    'GradientBoosting',
            'version':       'v2',
            'note':          'odds_implied_draw_prob excluded from model; used in confidence score only',
        }
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"✓ Model saved to {model_path}")
        print(f"✓ Features saved to {features_path}")
        print(f"✓ Metadata saved to {meta_path}")

    def load_model(self, name='draw_predictor'):
        model_path    = self.model_dir / f'{name}_model.pkl'
        features_path = self.model_dir / f'{name}_features.pkl'

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not features_path.exists():
            raise FileNotFoundError(f"Features file not found: {features_path}")

        try:
            self.model           = joblib.load(model_path)
            self.feature_columns = joblib.load(features_path)
            print(f"✓ Model loaded from {model_path}")
            print(f"✓ Using {len(self.feature_columns)} features")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")