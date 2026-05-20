"""
Student Productivity Analyzer
setup.py – Run once to train models and generate plots.

Usage:
    python setup.py --data <path_to_csv>
    python setup.py          # uses default path in data/
"""

import argparse
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run(csv_path: str):
    # ── Copy CSV into data/ folder so train_models.py can find it
    data_dir  = os.path.join(BASE_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)
    target    = os.path.join(
        data_dir,
        "Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv",
    )
    if not os.path.exists(target):
        print(f"Copying dataset → {target}")
        shutil.copy2(csv_path, target)
    else:
        print(f"Dataset already present at {target}")

    # ── Run training pipeline
    import importlib.util
    spec   = importlib.util.spec_from_file_location(
                "train_models",
                os.path.join(BASE_DIR, "train_models.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Set up Student Productivity Analyzer")
    parser.add_argument(
        "--data", default=None,
        help="Path to the CSV dataset (optional if already in data/ folder)")
    args = parser.parse_args()

    csv_path = args.data or "/mnt/user-data/uploads/Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv"

    if not os.path.exists(csv_path):
        print(f"ERROR: CSV not found at {csv_path}")
        print("Usage: python setup.py --data /path/to/your_dataset.csv")
        sys.exit(1)

    run(csv_path)
    print("\n✅ Setup complete!")
    print("   Run the app with:  streamlit run app.py")
