"""
Model Comparison Script for XAUUSD AI Trading Bot
Tests different models to find the best performing one
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import warnings
import sys
import os
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from data.data_fetcher import data_fetcher
from features.feature_engineer import feature_engineer
from models.ml_model import ml_model
from models.ensemble_model import ensemble_model
from backtesting.backtest_engine import backtest_engine

logger = logging.getLogger(__name__)

class ModelComparison:
    def __init__(self):
        self.results = {}
        self.models_to_test = [
            'xgboost',
            'random_forest', 
            'gradient_boosting',
            'logistic_regression',
            'lstm',
            'ensemble'
        ]
    
    def run_comparison(self):
        """Run comparison of all models"""
        logger.info("Starting model comparison for XAUUSD...")
        
        # Fetch and prepare data
        df = data_fetcher.fetch_historical_data()
        if df is None:
            logger.error("Failed to fetch data for comparison")
            return None
        
        # Engineer features
        df = feature_engineer.engineer_features(df)
        
        # Test each model
        for model_name in self.models_to_test:
            try:
                logger.info(f"Testing {model_name.upper()} model...")
                result = self.test_model(model_name, df)
                if result:
                    self.results[model_name] = result
                    logger.info(f"{model_name.upper()} completed successfully")
                else:
                    logger.warning(f"{model_name.upper()} failed or skipped")
            except Exception as e:
                logger.error(f"Error testing {model_name}: {e}")
                continue
        
        # Generate comparison report
        self.generate_comparison_report()
        
        return self.results
    
    def test_model(self, model_name, df):
        """Test a specific model"""
        try:
            # Create backtest engine for this model
            bt_engine = backtest_engine
            
            if model_name == 'ensemble':
                # Train ensemble model
                ensemble_model.train_ensemble(df)
                # Run backtest
                results = bt_engine.run_backtest(df, ensemble_model, use_ml_predictions=True)
            else:
                # Set model type
                ml_model.model_type = model_name
                # Train single model
                ml_model.train_model(df)
                # Run backtest
                results = bt_engine.run_backtest(df, ml_model, use_ml_predictions=True)
            
            return results
            
        except Exception as e:
            logger.error(f"Error testing {model_name}: {e}")
            return None
    
    def generate_comparison_report(self):
        """Generate comprehensive comparison report"""
        if not self.results:
            logger.warning("No results to compare")
            return
        
        logger.info("=== MODEL COMPARISON RESULTS ===")
        
        # Create comparison DataFrame
        comparison_data = []
        
        for model_name, metrics in self.results.items():
            comparison_data.append({
                'Model': model_name.upper(),
                'Total Trades': metrics.get('total_trades', 0),
                'Win Rate': f"{metrics.get('win_rate', 0):.2%}",
                'Total P&L': f"${metrics.get('total_pnl', 0):,.2f}",
                'Profit Factor': f"{metrics.get('profit_factor', 0):.2f}",
                'Max Drawdown': f"{metrics.get('max_drawdown', 0):.2%}",
                'Sharpe Ratio': f"{metrics.get('sharpe_ratio', 0):.2f}",
                'Total Return': f"{metrics.get('total_return', 0):.2%}",
                'Annualized Return': f"{metrics.get('annualized_return', 0):.2%}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Print comparison table
        print("\n" + "="*100)
        print("XAUUSD AI TRADING BOT - MODEL COMPARISON RESULTS")
        print("="*100)
        print(comparison_df.to_string(index=False))
        print("="*100)
        
        # Find best models by different metrics
        self.find_best_models()
        
        # Create visualizations
        self.create_comparison_charts()
        
        # Save detailed report
        self.save_detailed_report(comparison_df)
    
    def find_best_models(self):
        """Find best performing models by different metrics"""
        print("\n" + "="*60)
        print("BEST PERFORMING MODELS BY METRIC")
        print("="*60)
        
        # Best by Win Rate
        best_win_rate = max(self.results.items(), 
                           key=lambda x: x[1].get('win_rate', 0))
        print(f"Best Win Rate: {best_win_rate[0].upper()} ({best_win_rate[1].get('win_rate', 0):.2%})")
        
        # Best by Profit Factor
        best_profit_factor = max(self.results.items(), 
                                key=lambda x: x[1].get('profit_factor', 0))
        print(f"Best Profit Factor: {best_profit_factor[0].upper()} ({best_profit_factor[1].get('profit_factor', 0):.2f})")
        
        # Best by Total P&L
        best_pnl = max(self.results.items(), 
                      key=lambda x: x[1].get('total_pnl', 0))
        print(f"Best Total P&L: {best_pnl[0].upper()} (${best_pnl[1].get('total_pnl', 0):,.2f})")
        
        # Best by Sharpe Ratio
        best_sharpe = max(self.results.items(), 
                         key=lambda x: x[1].get('sharpe_ratio', 0))
        print(f"Best Sharpe Ratio: {best_sharpe[0].upper()} ({best_sharpe[1].get('sharpe_ratio', 0):.2f})")
        
        # Best by Max Drawdown (lowest is best)
        best_drawdown = min(self.results.items(), 
                           key=lambda x: x[1].get('max_drawdown', 1))
        print(f"Best Max Drawdown: {best_drawdown[0].upper()} ({best_drawdown[1].get('max_drawdown', 0):.2%})")
        
        # Best by Total Return
        best_return = max(self.results.items(), 
                         key=lambda x: x[1].get('total_return', 0))
        print(f"Best Total Return: {best_return[0].upper()} ({best_return[1].get('total_return', 0):.2%})")
        
        print("="*60)
    
    def create_comparison_charts(self):
        """Create comparison charts"""
        try:
            # Prepare data for plotting
            models = list(self.results.keys())
            metrics = ['win_rate', 'profit_factor', 'sharpe_ratio', 'total_return']
            
            # Create subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('XAUUSD AI Trading Bot - Model Comparison', fontsize=16)
            
            # Win Rate comparison
            win_rates = [self.results[model].get('win_rate', 0) for model in models]
            axes[0, 0].bar(models, win_rates, color='skyblue', alpha=0.7)
            axes[0, 0].set_title('Win Rate Comparison')
            axes[0, 0].set_ylabel('Win Rate')
            axes[0, 0].tick_params(axis='x', rotation=45)
            
            # Profit Factor comparison
            profit_factors = [self.results[model].get('profit_factor', 0) for model in models]
            axes[0, 1].bar(models, profit_factors, color='lightgreen', alpha=0.7)
            axes[0, 1].set_title('Profit Factor Comparison')
            axes[0, 1].set_ylabel('Profit Factor')
            axes[0, 1].tick_params(axis='x', rotation=45)
            
            # Sharpe Ratio comparison
            sharpe_ratios = [self.results[model].get('sharpe_ratio', 0) for model in models]
            axes[1, 0].bar(models, sharpe_ratios, color='orange', alpha=0.7)
            axes[1, 0].set_title('Sharpe Ratio Comparison')
            axes[1, 0].set_ylabel('Sharpe Ratio')
            axes[1, 0].tick_params(axis='x', rotation=45)
            
            # Total Return comparison
            total_returns = [self.results[model].get('total_return', 0) for model in models]
            axes[1, 1].bar(models, total_returns, color='purple', alpha=0.7)
            axes[1, 1].set_title('Total Return Comparison')
            axes[1, 1].set_ylabel('Total Return')
            axes[1, 1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig('model_comparison_results.png', dpi=300, bbox_inches='tight')
            logger.info("Model comparison charts saved to model_comparison_results.png")
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating comparison charts: {e}")
    
    def save_detailed_report(self, comparison_df):
        """Save detailed comparison report"""
        try:
            report = f"""
XAUUSD AI Trading Bot - Model Comparison Report
===============================================

Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Test Period: {BACKTEST_START_DATE} to {BACKTEST_END_DATE}
Initial Balance: ${BACKTEST_INITIAL_BALANCE:,.2f}

MODEL COMPARISON SUMMARY:
========================

{comparison_df.to_string(index=False)}

DETAILED RESULTS:
================

"""
            
            # Add detailed results for each model
            for model_name, metrics in self.results.items():
                report += f"""
{model_name.upper()} MODEL:
-------------------------
Total Trades: {metrics.get('total_trades', 0)}
Winning Trades: {metrics.get('winning_trades', 0)}
Losing Trades: {metrics.get('losing_trades', 0)}
Win Rate: {metrics.get('win_rate', 0):.2%}

P&L Analysis:
Total P&L: ${metrics.get('total_pnl', 0):,.2f}
Gross Profit: ${metrics.get('gross_profit', 0):,.2f}
Gross Loss: ${metrics.get('gross_loss', 0):,.2f}
Profit Factor: {metrics.get('profit_factor', 0):.2f}

Risk Metrics:
Max Drawdown: {metrics.get('max_drawdown', 0):.2%}
Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}

Return Metrics:
Total Return: {metrics.get('total_return', 0):.2%}
Annualized Return: {metrics.get('annualized_return', 0):.2%}

"""
            
            # Add recommendations
            report += """
RECOMMENDATIONS:
===============

Based on the comparison results, here are the recommendations:

1. BEST OVERALL PERFORMANCE: Choose the model with the highest combination of:
   - Profit Factor > 1.5
   - Sharpe Ratio > 1.0
   - Win Rate > 55%
   - Low Max Drawdown < 15%

2. CONSERVATIVE TRADING: Use models with:
   - High Win Rate (>60%)
   - Low Max Drawdown (<10%)
   - Stable Profit Factor

3. AGGRESSIVE TRADING: Use models with:
   - High Profit Factor (>2.0)
   - High Total Return
   - Acceptable risk levels

4. ENSEMBLE APPROACH: Consider using the ensemble model which combines
   multiple models for more stable performance.

CONFIGURATION:
=============

To use the best performing model, update config.py:

MODEL_TYPE = "best_model_name"  # Replace with best model from results
PREDICTION_THRESHOLD = 0.65     # Adjust based on model performance

"""
            
            # Save report
            with open('model_comparison_report.txt', 'w') as f:
                f.write(report)
            
            logger.info("Detailed comparison report saved to model_comparison_report.txt")
            
        except Exception as e:
            logger.error(f"Error saving detailed report: {e}")

def main():
    """Main function for model comparison"""
    logger.info("Starting XAUUSD model comparison...")
    
    # Create comparison instance
    comparison = ModelComparison()
    
    # Run comparison
    results = comparison.run_comparison()
    
    if results:
        logger.info("Model comparison completed successfully")
        print("\nModel comparison completed! Check the generated files:")
        print("- model_comparison_results.png (charts)")
        print("- model_comparison_report.txt (detailed report)")
    else:
        logger.error("Model comparison failed")

if __name__ == "__main__":
    main() 