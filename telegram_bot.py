"""
DRAW PREDICTION TELEGRAM BOT
Simple bot that sends predictions on demand
Send /predict to get top 5 draw opportunities!
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import time

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from models.draw_predictor import DrawPredictor
from agents.betting_agent_v2 import EnhancedDrawBettingAgent


class DrawPredictionBot:
    """
    Telegram bot for draw predictions
    """
    
    def __init__(self, bot_token, chat_id):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.api_url = f"https://api.telegram.org/bot{bot_token}"
        
        # Load AI model
        print("🤖 Loading AI model...")
        self.predictor = None
        self.agent = None
        
        try:
            self.predictor = DrawPredictor()
            self.predictor.load_model('draw_predictor')
            print("✓ Model loaded successfully!")
            
            # Create betting agent
            self.agent = EnhancedDrawBettingAgent(
                predictor=self.predictor,
                initial_bankroll=1000,
                kelly_fraction=0.25,
                min_confidence=0.35,
                min_ev=0.05,
                min_odds=2.8,
                max_odds=4.0
            )
            print("✓ Agent ready!")
            
        except FileNotFoundError:
            print("⚠️  Model not found! You need to train it first.")
            print("   Run: python main_enhanced.py")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
    
    def send_message(self, text):
        """Send message to Telegram"""
        try:
            import requests
            
            url = f"{self.api_url}/sendMessage"
            data = {
                'chat_id': self.chat_id,
                'text': text,
                'parse_mode': 'HTML'
            }
            
            response = requests.post(url, data=data, timeout=10)
            
            if response.status_code == 200:
                return True
            else:
                print(f"⚠️  Telegram error: {response.status_code}")
                print(f"   Response: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Error sending message: {e}")
            return False
    
    def get_updates(self, offset=None):
        """Get new messages from Telegram"""
        try:
            import requests
            
            url = f"{self.api_url}/getUpdates"
            params = {
                'timeout': 30,
                'offset': offset
            }
            
            response = requests.get(url, params=params, timeout=35)
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"⚠️  Error getting updates: {response.status_code}")
                return None
                
        except requests.exceptions.Timeout:
            # Timeout is normal for long polling
            return None
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def load_upcoming_matches(self):
        """
        Load upcoming matches for analysis
        In production: fetch from API
        For now: use recent historical data
        """
        try:
            # Load feature data
            features_file = Path('data/processed/features.csv')
            
            if not features_file.exists():
                return None, "❌ No match data found! Run: python main_enhanced.py first"
            
            features = pd.read_csv(features_file)
            features['date'] = pd.to_datetime(features['date'])
            
            # For demo: use most recent matches as "upcoming"
            # TODO: Replace with actual upcoming matches from API
            upcoming = features.tail(100)
            
            # Validate we have required columns
            required_cols = ['home_team', 'away_team', 'league', 'draw_odds']
            missing_cols = [col for col in required_cols if col not in upcoming.columns]
            
            if missing_cols:
                return None, f"❌ Missing columns in data: {missing_cols}"
            
            return upcoming, None
            
        except FileNotFoundError:
            return None, "❌ Data file not found! Run data collection first."
        except Exception as e:
            return None, f"❌ Error loading data: {str(e)}"
    
    def generate_predictions(self):
        """Generate top 5 draw predictions"""
        
        # Check if model is loaded
        if not self.predictor or not self.agent:
            return (
                "❌ <b>Model not loaded!</b>\n\n"
                "Please run: <code>python main_enhanced.py</code>\n"
                "This will train the AI model first."
            )
        
        print("\n🔍 Analyzing matches...")
        
        # Load matches
        upcoming, error = self.load_upcoming_matches()
        if error:
            return error
        
        # Analyze all matches
        opportunities = []
        analyzed = 0
        
        for idx, match in upcoming.iterrows():
            # Skip if missing odds
            if pd.isna(match.get('draw_odds')):
                continue
            
            try:
                # Prepare features
                feature_cols = self.predictor.feature_columns
                match_features = {col: match.get(col, 0) for col in feature_cols}
                
                # Evaluate with agent
                decision = self.agent.evaluate_opportunity(
                    match_features,
                    match['draw_odds'],
                    match_info={
                        'home_team': match['home_team'],
                        'away_team': match['away_team'],
                        'league': match['league']
                    }
                )
                
                opportunities.append({
                    'home_team': match['home_team'],
                    'away_team': match['away_team'],
                    'league': match['league'],
                    'odds': match['draw_odds'],
                    'model_prob': decision['model_probability'],
                    'edge': decision['edge'],
                    'composite_score': decision['composite_score'],
                    'passes_filters': decision['bet'],
                    'stake_units': decision.get('stake_units', 0)
                })
                
                analyzed += 1
                
            except Exception as e:
                print(f"⚠️  Error analyzing match: {e}")
                continue
        
        print(f"✓ Analyzed {analyzed} matches")
        
        if len(opportunities) == 0:
            return "❌ No valid opportunities found. Check your data!"
        
        # Select top 5 by composite score
        opps_df = pd.DataFrame(opportunities)
        opps_df = opps_df.sort_values('composite_score', ascending=False)
        top5 = opps_df.head(5)
        
        print(f"✓ Selected top 5 from {len(opps_df)} opportunities")
        
        # Format and return
        return self.format_predictions(top5)
    
    def format_predictions(self, top5_df):
        """Format predictions nicely for Telegram"""
        
        lines = []
        
        # Header
        lines.append("⚽ <b>TOP 5 DRAW PREDICTIONS</b> ⚽")
        lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━")
        lines.append(f"📅 {datetime.now().strftime('%A, %B %d, %Y')}")
        lines.append(f"🤖 AI Analysis Complete")
        lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━")
        lines.append("")
        
        # Each pick
        for idx, (_, match) in enumerate(top5_df.iterrows(), 1):
            lines.append(f"🎲 <b>PICK #{idx}</b>")
            lines.append(f"   {match['home_team']} vs {match['away_team']}")
            lines.append(f"   🏆 {match['league']}")
            lines.append(f"   💰 Odds: <b>{match['odds']:.2f}</b>")
            lines.append(f"   🤖 AI Probability: <b>{match['model_prob']:.1%}</b>")
            lines.append(f"   📈 Edge: {match['edge']:.1%}")
            lines.append(f"   ⭐ Quality: {match['composite_score']:.3f}")
            
            if match['passes_filters']:
                lines.append(f"   ✅ <b>Recommended</b>: {match['stake_units']:.1f} units")
            else:
                lines.append(f"   ℹ️ Informational only")
            
            lines.append("")
        
        # Summary
        lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━")
        lines.append(f"📊 <b>Summary</b>")
        lines.append(f"   Average Odds: {top5_df['odds'].mean():.2f}")
        lines.append(f"   Average AI Prob: {top5_df['model_prob'].mean():.1%}")
        lines.append(f"   Recommended Bets: {top5_df['passes_filters'].sum()}/5")
        lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━")
        lines.append("")
        lines.append("⚠️ <i>Bet responsibly! Educational purposes only.</i>")
        lines.append("🍀 Good luck!")
        
        return "\n".join(lines)
    
    def handle_command(self, message):
        """Handle incoming commands from user"""
        
        text = message.get('text', '').strip().lower()
        
        if text == '/start':
            return (
                "👋 <b>Welcome to Draw Predictions Bot!</b>\n\n"
                "I analyze football matches using AI to find the best draw opportunities.\n\n"
                "<b>Commands:</b>\n"
                "• /predict - Get top 5 draw predictions\n"
                "• /help - Show this help message\n\n"
                "Send <code>/predict</code> to get started! ⚽"
            )
        
        elif text == '/help':
            return (
                "🤖 <b>How to use this bot:</b>\n\n"
                "📊 <code>/predict</code> - Generate predictions\n"
                "   • Analyzes upcoming matches\n"
                "   • Shows AI probability & odds\n"
                "   • Recommends stake sizes\n\n"
                "💡 <b>How it works:</b>\n"
                "   • AI model trained on historical data\n"
                "   • Evaluates draw probability\n"
                "   • Uses Kelly Criterion for stakes\n"
                "   • Applies strict risk management\n\n"
                "⚠️ <i>For educational purposes only.\i>\n"
                "Always bet responsibly!"
            )
        
        elif text == '/predict':
            # Send "analyzing" message
            self.send_message("⏳ <b>Analyzing matches...</b>\n\nPlease wait 10-30 seconds...")
            
            # Generate predictions
            return self.generate_predictions()
        
        else:
            return (
                "❓ Unknown command.\n\n"
                "Available commands:\n"
                "• /predict - Get predictions\n"
                "• /help - Show help"
            )
    
    def run(self):
        """Start the bot and listen for messages"""
        
        print("\n" + "="*60)
        print("🤖 DRAW PREDICTION BOT IS RUNNING!")
        print("="*60)
        print("\n✓ Bot is listening for commands")
        print("✓ Open Telegram and find your bot")
        print("✓ Send /start to begin")
        print("✓ Send /predict to get predictions")
        print("\n💡 Press Ctrl+C to stop the bot\n")
        
        offset = None
        error_count = 0
        
        try:
            while True:
                # Get updates from Telegram
                updates = self.get_updates(offset)
                
                if updates and updates.get('ok'):
                    error_count = 0  # Reset error counter on success
                    
                    for update in updates.get('result', []):
                        # Update offset
                        offset = update['update_id'] + 1
                        
                        # Get message
                        message = update.get('message', {})
                        chat_id = str(message.get('chat', {}).get('id', ''))
                        
                        # Only respond to YOUR messages
                        if chat_id == str(self.chat_id):
                            print(f"\n📨 Message from you: {message.get('text', '')}")
                            
                            # Handle command
                            response = self.handle_command(message)
                            
                            # Send response
                            print("📤 Sending response...")
                            success = self.send_message(response)
                            
                            if success:
                                print("✓ Response sent!")
                            else:
                                print("❌ Failed to send response")
                
                elif updates is None:
                    # Timeout or network error
                    error_count += 1
                    if error_count > 5:
                        print("⚠️  Multiple errors, waiting 10 seconds...")
                        time.sleep(10)
                        error_count = 0
                
                # Small delay between checks
                time.sleep(1)
                
        except KeyboardInterrupt:
            print("\n\n⏹️  Bot stopped by user")
            print("Goodbye! 👋\n")
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            print("Bot stopped.\n")


def main():
    """
    Main function - Configure and run the bot
    """
    
    print("\n" + "="*60)
    print("🤖 DRAW PREDICTION TELEGRAM BOT")
    print("="*60)
    
    # ============================================
    # 🔧 CONFIGURATION
    # ============================================
    
    # Option 1: Use environment variables (recommended for deployment)
    # BOT_TOKEN = os.getenv('BOT_TOKEN')
    # CHAT_ID = os.getenv('CHAT_ID')
    
    # Option 2: Hardcode for personal use (simpler for testing)
    BOT_TOKEN = "8704131886:AAFjTRh_jt_r1HpU9ZmMrCgg8z39yV0eSBI"  # ← Paste your bot token here
    CHAT_ID = "5099695688"      # ← Paste your chat ID here
    
    # ============================================
    
    # Validate configuration
    if not BOT_TOKEN or "YOUR_BOT_TOKEN_HERE" in BOT_TOKEN:
        print("\n❌ BOT_TOKEN not configured!")
        print("\nPlease edit this file and set:")
        print('   BOT_TOKEN = "your_actual_token"')
        print("\nGet your token from @BotFather on Telegram")
        return
    
    if not CHAT_ID or "YOUR_CHAT_ID_HERE" in CHAT_ID:
        print("\n❌ CHAT_ID not configured!")
        print("\nPlease edit this file and set:")
        print('   CHAT_ID = "your_actual_chat_id"')
        print("\nGet your chat ID from @userinfobot on Telegram")
        return
    
    # Create and run bot
    try:
        bot = DrawPredictionBot(BOT_TOKEN, CHAT_ID)
        bot.run()
    except Exception as e:
        print(f"\n❌ Failed to start bot: {e}")
        print("\nMake sure:")
        print("  1. Your BOT_TOKEN is correct")
        print("  2. Your CHAT_ID is correct")
        print("  3. You have internet connection")
        print("  4. You ran: pip install requests pandas")


if __name__ == "__main__":
    main()