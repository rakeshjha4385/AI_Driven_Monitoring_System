"""
conftest.py — pytest root configuration
Adds project root to sys.path so `from src.xxx import ...` works
without requiring PYTHONPATH=. to be set manually.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
