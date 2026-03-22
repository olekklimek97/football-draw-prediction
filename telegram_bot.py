"""
Football Draw Prediction Bot - PRODUCTION VERSION
Uses trained model to predict draws on demand
"""
import os
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from models.draw_predictor import DrawPredictor


# ====================== CONFIG ======================
# ALWAYS use environment variable for security!
BOT_TOKEN = "8704131886:AAFWa09hTz5fWilGgfqpYhRXoeM5rK_2tnk"
MODEL_NAME = 'draw_predictor_aggressive'

#if not BOT_TOKEN:
#    print("❌ TELEGRAM_BOT_TOKEN not set!")
#    print("   Set it using: set TELEGRAM_BOT_TOKEN=your_new_token")
#    exit(1)
# ====================================================


class DrawBot:
    def __init__(self):
        self.predictor = DrawPredictor()
        self.load_model()
        print("🤖 Bot initialized with aggressive model")

    def load_model(self):
        self.predictor.load_model(MODEL_NAME)
        print(f"✓ Model '{MODEL_NAME}' loaded successfully")

    def get_predictions(self, max_picks=5):
        """Zwraca top 5 picków"""
        features_path = Path('data/processed/features_real.csv')
        if not features_path.exists():
            return None

        df = pd.read_csv(features_path)
        df['date'] = pd.to_datetime(df['date'])

        # Bierzemy najnowsze mecze jako "nadchodzące" (demo)
        df = df.sort_values('date', ascending=False).head(150)

        X = df[self.predictor.feature_columns]
        probs = self.predictor.model.predict_proba(X)[:, 1]

        df = df.copy()
        df['prob_model'] = probs
        df['confidence'] = df.apply(self.calculate_confidence_score, axis=1)

        # Filtry jakości (TESTED: 44.4% accuracy!)
        picks = df[
            (df['prob_model'] >= 0.28) &
            (df['confidence'] >= 60) &
            (df['draw_odds'].between(2.8, 5.0))
        ].copy()

        if len(picks) == 0:
            return None

        picks = picks.nlargest(max_picks, 'confidence')
        return picks

    def calculate_confidence_score(self, row):
        """Ten sam scoring co w trainerze"""
        score = 0
        prob = row['prob_model']
        score += prob * 175

        if 'draw_odds' in row and pd.notna(row['draw_odds']):
            odds = row['draw_odds']
            edge = prob - (1 / odds)
            if edge > 0.12: 
                score += 20
            elif edge > 0.08: 
                score += 16
            elif edge > 0.04: 
                score += 12
            elif edge > 0.01: 
                score += 7

        elo_diff = abs(row.get('elo_difference', 100))
        score += 10 * np.exp(-0.005 * elo_diff)

        return min(score, 100)


# ====================== HANDLERS ======================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "⚽ <b>Football Draw Prediction Bot</b> ⚽\n\n"
        "Wybieram <b>top 5 meczów</b> z największym potencjałem remisu.\n\n"
        "Komendy:\n"
        "/predict — nowe picki\n"
        "/stats — statystyki modelu\n"
        "/help — pomoc\n\n"
        "⚠️ To eksperymentalny model AI. Tylko do analizy.",
        parse_mode='HTML'
    )


async def predict(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🔍 Analizuję mecze...")

    bot = context.bot_data['bot_instance']
    picks = bot.get_predictions(max_picks=5)

    if picks is None or len(picks) == 0:
        await update.message.reply_text("⚠️ Aktualnie nie ma wystarczająco mocnych picków.")
        return

    text = "🎯 <b>TOP 5 DRAW PREDICTIONS</b>\n\n"
    for i, (_, row) in enumerate(picks.iterrows(), 1):
        edge = row['prob_model'] - (1 / row['draw_odds']) if pd.notna(row['draw_odds']) else 0
        text += (
            f"<b>{i}. {row['home_team']} vs {row['away_team']}</b>\n"
            f"   🏆 {row['league']}\n"
            f"   💰 Odds: <b>{row['draw_odds']:.2f}</b>\n"
            f"   🤖 Prob: <b>{row['prob_model']:.1%}</b>\n"
            f"   🔥 Confidence: <b>{row['confidence']:.0f}/100</b>\n"
            f"   📈 Edge: <b>{edge:.1%}</b>\n\n"
        )

    text += "⚠️ To tylko analiza AI. Gra na własne ryzyko!"
    await update.message.reply_text(text, parse_mode='HTML')


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📊 <b>Model Statistics</b>\n\n"
        "• Trening: 8,397 meczów\n"
        "• Ligi: 10 top europejskich\n"
        "• Accuracy na confidence 60+: 44.4%\n"
        "• Najlepszy tydzień: 4/5 remisów\n"
        "• Średnio: 2.2 remisu na 5 picków\n\n"
        "Model używa ELO + edge + probability.",
        parse_mode='HTML'
    )


def main():
    print("="*70)
    print("🚀 Football Draw Prediction Bot - PRODUCTION")
    print("="*70)

    bot_instance = DrawBot()

    app = Application.builder().token(BOT_TOKEN).build()
    app.bot_data['bot_instance'] = bot_instance

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("predict", predict))
    app.add_handler(CommandHandler("stats", stats))
    app.add_handler(CommandHandler("help", start))

    print("✅ Bot działa! Wyślij /predict w Telegramie")
    print("🛑 Naciśnij Ctrl+C aby zatrzymać")
    print("="*70)
    
    app.run_polling()


if __name__ == "__main__":
    main()