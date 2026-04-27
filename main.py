#!/usr/bin/env python3
import pickle
import numpy as np
import os
import sys

# ── Load model files ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_pkl(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        print(f"❌ Error: '{filename}' not found in {BASE_DIR}")
        sys.exit(1)
    return pickle.load(open(path, "rb"))

model   = load_pkl("model.pkl")
scaler  = load_pkl("scaler.pkl")
encoder = load_pkl("encoder.pkl")

VALID_STATES = list(encoder.classes_)

# ── Prediction function ───────────────────────────────────────────
def predict_startup(rd, admin, marketing, state):
    # Fix: validate state before encoding to avoid LabelEncoder unseen label error
    state = state.strip().title()
    if state not in VALID_STATES:
        return (f"❌ Invalid state '{state}'.\n"
                f"   Valid options: {', '.join(VALID_STATES)}")

    # Encode state safely
    state_encoded = encoder.transform([state])[0]

    # Build feature array with named columns to match scaler
    import pandas as pd
    data = pd.DataFrame([[rd, admin, marketing, state_encoded]],
                        columns=["R&D Spend", "Administration",
                                 "Marketing Spend", "State"])

    # Scale & predict
    data_scaled = scaler.transform(data)
    result = model.predict(data_scaled)[0]

    return "Safe to Invest ✅" if result == 1 else "Not Safe ❌"

# ── Interactive CLI ───────────────────────────────────────────────
def interactive():
    print("=" * 45)
    print("   🚀 Startup Investment Safety Predictor")
    print("=" * 45)
    print(f"   Valid States: {', '.join(VALID_STATES)}\n")

    try:
        rd        = float(input("  R&D Spend        : $"))
        admin     = float(input("  Administration   : $"))
        marketing = float(input("  Marketing Spend  : $"))
        state     = input(      "  State            : ")
    except (ValueError, KeyboardInterrupt):
        print("\n❌ Invalid input. Please enter numeric values for spend fields.")
        sys.exit(1)

    print("\n  Predicting...")
    result = predict_startup(rd, admin, marketing, state)
    print(f"\n  Result → {result}\n")
    print("=" * 45)

# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    # If args passed: main.py <rd> <admin> <marketing> <state>
    if len(sys.argv) == 5:
        try:
            rd, admin, marketing = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
            state = sys.argv[4]
            print(predict_startup(rd, admin, marketing, state))
        except ValueError:
            print("❌ Usage: python main.py <rd_spend> <admin> <marketing> <state>")
    else:
        interactive()
