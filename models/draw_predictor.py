"""
Draw Predictor - ML Model with All Improvements
FINAL VERSION with Smart Defaults + Early Stopping
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    roc_auc_score,
    classification_report,
    confusion_matrix
)
import joblib
from pathlib import Path
from datetime import datetime


class DrawPredictor:
    """
    ML model for predicting draws with production improvements
    """
    
    # WHITELIST approach - safer! (Fix #1)
    ALLOWED_FEATURES = [
        'home_recent_draws',
        'home_draw_rate',
        'home_avg_goals_scored',
        'home_avg_goals_conceded',
        'home_has_full_history',
        'away_recent_draws',
        'away_draw_rate',
        'away_avg_goals_scored',
        'away_avg_goals_conceded',
        'away_has_full_history',
        'combined_draw_rate',
        'goal_difference_balance',
        'defensive_strength',
        'h2h_matches',
        'h2h_draws',
        'h2h_draw_rate',
        'h2h_recent_draws',
        'league_draw_rate',
        'league_recent_draw_rate',
        'home_elo',        
        'away_elo',        
        'elo_difference',
        'month',
        'day_of_week',
        'is_weekend'
    ]
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.feature_columns = None
        
        print("✓ Draw Predictor initialized")
    
    def validate_dataframe(self, df, require_target=True):
        """
        Validate input dataframe (Fix #4)
        
        Args:
            df: Input dataframe
            require_target: If True, checks for 'is_draw' column
        """
        # Check if dataframe
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame!")
        
        # Check for required columns
        if require_target and 'is_draw' not in df.columns:
            raise ValueError("Missing target column 'is_draw'!")
        
        # Check for NaN/inf in numeric columns (Smart defaults!)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if df[numeric_cols].isnull().any().any():
            print("⚠️ Found NaN values - filling with smart defaults")
            
            # Smart defaults for rate statistics (0.25 = league average)
            rate_features = [
                'home_draw_rate', 'away_draw_rate', 'combined_draw_rate',
                'league_draw_rate', 'league_recent_draw_rate', 'h2h_draw_rate'
            ]
            
            for col in numeric_cols:
                if col in rate_features:
                    df[col] = df[col].fillna(0.25)  # Realistic average
                else:
                    df[col] = df[col].fillna(0)  # Zero for counts/other stats
        
        if np.isinf(df[numeric_cols]).any().any():
            print("⚠️ Found infinite values - clipping")
            df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0)
        
        return df
    
    def select_features(self, df):
        """
        Select features using WHITELIST approach (Fix #1)
        Only uses explicitly defined safe features
        """
        available_features = [f for f in self.ALLOWED_FEATURES if f in df.columns]
        
        if len(available_features) == 0:
            raise ValueError(
                f"No allowed features found in dataframe! "
                f"Expected: {self.ALLOWED_FEATURES[:5]}..."
            )
        
        missing_features = set(self.ALLOWED_FEATURES) - set(available_features)
        if missing_features:
            print(f"⚠️ Missing {len(missing_features)} features: {list(missing_features)[:3]}...")
        
        print(f"✓ Using {len(available_features)} features")
        return available_features
    
    def prepare_data(self, df, test_size=0.2):
        """
        Time-series split for train/test (Fix #3, #8)
        
        Args:
            df: Full dataframe with 'date' column
            test_size: Proportion for test set (default 20%)
        
        Returns:
            train_df, test_df
        """
        # Validate
        df = self.validate_dataframe(df, require_target=True)
        
        # Sort by date (time-series split)
        if 'date' not in df.columns:
            raise ValueError("DataFrame must have 'date' column for time-series split!")
        
        df = df.sort_values('date').reset_index(drop=True)
        
        # Split point
        split_idx = int(len(df) * (1 - test_size))
        
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        print(f"\n📊 Data Split:")
        print(f"  Train: {len(train_df)} matches ({train_df['is_draw'].mean():.1%} draws)")
        print(f"  Test:  {len(test_df)} matches ({test_df['is_draw'].mean():.1%} draws)")
        
        return train_df, test_df
    
    def train_model(self, train_df):
        """
        Train model with class imbalance handling (Fix #2)
        No scaling needed for tree models (Fix #7 from scaling discussion)
        """
        # Validate
        train_df = self.validate_dataframe(train_df, require_target=True)
        
        # Select features
        self.feature_columns = self.select_features(train_df)
        
        X_train = train_df[self.feature_columns]
        y_train = train_df['is_draw']
        
        # Calculate class imbalance
        draw_rate = y_train.mean()
        not_draw_rate = 1 - draw_rate
        
        print(f"\n🎯 Class Distribution:")
        print(f"  Draws: {draw_rate:.1%}")
        print(f"  Not Draws: {not_draw_rate:.1%}")
        
        # Calculate sample weights (Fix #2 - class imbalance)
        sample_weights = np.where(
            y_train == 1,
            not_draw_rate / draw_rate,  # Boost draws
            1.0  # Normal weight for non-draws
        )
        
        # Train GradientBoosting (Fix #11 - with regularization + early stopping)
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,      # Slower learning
            max_depth=4,              # Shallower trees
            min_samples_split=50,     # More samples required
            min_samples_leaf=20,      # Prevent overfitting
            subsample=0.8,            # Use 80% of data per tree
            n_iter_no_change=10,     # Early stopping! Stops if no improvement
            validation_fraction=0.1,  # Use 10% for validation
            random_state=42
        )
        
        print("\n🤖 Training model...")
        self.model.fit(X_train, y_train, sample_weight=sample_weights)
        print("✓ Model trained!")
        
        # Show feature importance (Fix #19)
        self.print_feature_importance()
        
        return self.model
    
    def print_feature_importance(self):
        """Show most important features (Fix #19)"""
        if self.model is None or not hasattr(self.model, 'feature_importances_'):
            return
        
        importances = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📊 Top 10 Most Important Features:")
        for idx, row in importances.head(10).iterrows():
            print(f"  {row['feature']:30s} {row['importance']:.4f}")
    
    def evaluate(self, test_df, threshold=0.35):
        """
        Evaluate model on test set (Fix #7)
        
        Args:
            test_df: Test dataframe
            threshold: Probability threshold for classification
        """
        if self.model is None:
            raise ValueError("Model not trained! Call train_model() first.")
        
        # Validate (Fix #12 - feature mismatch check)
        test_df = self.validate_dataframe(test_df, require_target=True)
        
        # Check features match
        missing_features = set(self.feature_columns) - set(test_df.columns)
        if missing_features:
            raise ValueError(f"Test set missing features: {missing_features}")
        
        X_test = test_df[self.feature_columns]
        y_test = test_df['is_draw']
        
        # Predictions
        y_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        
        print("\n" + "="*70)
        print("MODEL EVALUATION")
        print("="*70)
        
        # Metrics (Fix #8 - better metrics for imbalanced data)
        print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.3f}")
        print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
        print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.3f}")
        
        try:
            print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.3f}")
        except:
            print(f"ROC-AUC:   N/A (need both classes in test set)")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0,0]:3d} (correctly predicted non-draws)")
        print(f"  False Positives: {cm[0,1]:3d} (predicted draw, wasn't)")
        print(f"  False Negatives: {cm[1,0]:3d} (missed draws)")
        print(f"  True Positives:  {cm[1,1]:3d} (correctly predicted draws)")
        
        print("="*70)
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0
        }
    
    def predict_draw_probability(self, match_features):
        """
        Predict draw probability for new matches
        
        Args:
            match_features: Dict or DataFrame with match features
        
        Returns:
            Array of probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained! Call train_model() or load_model() first.")
        
        # Convert dict to DataFrame if needed
        if isinstance(match_features, dict):
            match_features = pd.DataFrame([match_features])
        
        # Validate features match (Fix #12)
        missing_features = set(self.feature_columns) - set(match_features.columns)
        if missing_features:
            raise ValueError(
                f"Missing features for prediction: {missing_features}\n"
                f"Expected features: {self.feature_columns}"
            )
        
        # Handle NaN with smart defaults (Fix #13 - improved!)
        rate_features = [
            'home_draw_rate', 'away_draw_rate', 'combined_draw_rate',
            'league_draw_rate', 'league_recent_draw_rate', 'h2h_draw_rate'
        ]
        
        for col in match_features.columns:
            if col in rate_features:
                match_features[col] = match_features[col].fillna(0.25)
            else:
                match_features[col] = match_features[col].fillna(0)
        
        # Predict
        X = match_features[self.feature_columns]
        proba = self.model.predict_proba(X)[:, 1]
        
        return proba
    
    def save_model(self, name='draw_predictor'):
        """Save trained model"""
        if self.model is None:
            raise ValueError("No model to save! Train first.")
        
        model_path = self.model_dir / f'{name}_model.pkl'
        features_path = self.model_dir / f'{name}_features.pkl'
        meta_path = self.model_dir / f'{name}_meta.json'
        
        # Save model and features
        joblib.dump(self.model, model_path)
        joblib.dump(self.feature_columns, features_path)
        
        # Save metadata
        import json
        metadata = {
            'created': datetime.now().isoformat(),
            'n_features': len(self.feature_columns),
            'features': self.feature_columns,
            'model_type': 'GradientBoosting',
            'early_stopping': True,
            'smart_defaults': True
        }
        
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ Model saved to {model_path}")
        print(f"✓ Features saved to {features_path}")
        print(f"✓ Metadata saved to {meta_path}")
    
    def load_model(self, name='draw_predictor'):
        """Load trained model with error handling (Fix #14)"""
        model_path = self.model_dir / f'{name}_model.pkl'
        features_path = self.model_dir / f'{name}_features.pkl'
        
        # Check files exist
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Train a model first with: predictor.train_model()"
            )
        
        if not features_path.exists():
            raise FileNotFoundError(f"Features file not found: {features_path}")
        
        # Load
        try:
            self.model = joblib.load(model_path)
            self.feature_columns = joblib.load(features_path)
            
            print(f"✓ Model loaded from {model_path}")
            print(f"✓ Using {len(self.feature_columns)} features")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")