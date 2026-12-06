"""
=============================================================================
Main Launcher: Machine Learning Project (v2.0 - Easy User Mode)
Course: Machine Learning 2026 — Assoc. Prof. Mohamed Abd Elfattah (MET CS)
Project: Iris Botanical Species Classification, Benchmarking & Economic ROI
=============================================================================
"""

import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)


def run_benchmarking():
    from ml_engine import IrisMLEngine
    engine = IrisMLEngine()
    print("\n" + "=" * 88)
    print("   🌿 MACHINE LEARNING BENCHMARKING & ECONOMIC ROI SUMMARY")
    print("=" * 88)
    print(f"{'Model Architecture':<22} | {'Accuracy':<9} | {'F1-Score':<9} | {'ROC-AUC':<9} | {'5-Fold CV (Mean ± Std)':<20}")
    print("-" * 88)
    for name, res in engine.evaluation_results.items():
        print(
            f"{name:<22} | {res['accuracy']*100:6.2f}%  | {res['f1_score']*100:6.2f}%  | "
            f"{res['roc_auc']*100:6.2f}%  | {res['cv_mean']*100:6.2f}% ±{res['cv_std']*100:4.2f}%"
        )
    print("-" * 88)

    econ = engine.calculate_economic_impact()
    print("\n[💰 Economic & Investment Simulation — 50,000 Specimens/Year]")
    print(f"  • Manual Sorting + Error Cost : ${econ['total_manual_cost_usd']:,.2f}/yr")
    print(f"  • AI Automated Sorting Cost   : ${econ['total_ai_cost_usd']:,.2f}/yr")
    print(f"  • Net Annual Cost Savings     : ${econ['annual_savings_usd']:,.2f}/yr ({econ['cost_reduction_pct']}% reduction)")
    print(f"  • First-Year Investment ROI   : {econ['roi_percent']:,.1f}% (Payback: {econ['payback_months']:.2f} months)")
    return engine


def main():
    parser = argparse.ArgumentParser(description="Iris Machine Learning Project Launcher")
    parser.add_argument("--gui", action="store_true", help="Launch the Desktop GUI application (default)")
    parser.add_argument("--train", "--cli", dest="train", action="store_true", help="Run training, metrics & ROI summary")
    parser.add_argument("--report", action="store_true", help="Generate the Word academic report (.docx)")
    parser.add_argument("--plots", action="store_true", help="Generate all 8 high-resolution diagrams")
    parser.add_argument("--test", action="store_true", help="Run the automated unit testing suite")

    args = parser.parse_args()

    if args.train:
        engine = run_benchmarking()
        plots = engine.generate_all_plots()
        print(f"\n[+] Exported {len(plots)} diagrams + CSV/JSON metrics in 'visualizations/'")
    elif args.report:
        from generate_ml_report import create_report
        create_report()
    elif args.plots:
        from ml_engine import IrisMLEngine
        engine = IrisMLEngine()
        plots = engine.generate_all_plots()
        print("[+] Generated all 8 diagrams successfully:")
        for k, v in plots.items():
            print(f"  - {k}: {v}")
    elif args.test:
        import unittest
        import test_ml
        suite = unittest.TestLoader().loadTestsFromModule(test_ml)
        unittest.TextTestRunner(verbosity=2).run(suite)
    else:
        # Default easy behavior: launch the interactive Desktop GUI immediately!
        from ml_gui import launch_gui
        launch_gui()


if __name__ == "__main__":
    main()
