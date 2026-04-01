#!/usr/bin/env python3
"""
Model Comparison Runner for XAUUSD AI Trading Bot
Run this script from the root directory to compare all models
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_comparison import main

if __name__ == "__main__":
    print("Starting XAUUSD Model Comparison...")
    print("This will test all models and find the best one for your data.")
    print("=" * 60)
    
    main() 