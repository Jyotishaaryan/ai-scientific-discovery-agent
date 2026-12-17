"""Run Experiment A and B from the command line (no Streamlit needed).

Usage (works the same in PowerShell, CMD, macOS, Linux and Colab):
    python run_experiments.py

It uses the plan saved by page 5 of the app (results/experiment_plan.json) if it exists,
otherwise the default plan. By running it you are approving the experiments.
Results are written to the results/ folder.
"""
import config
from agents.experiment_planner import default_plan, load_plan
from experiment.runner import run_experiments

if __name__ == "__main__":
    plan = load_plan() or default_plan()
    print("Using plan:", "saved plan" if config.PLAN_JSON.exists() else "default plan")
    run_experiments(plan, approved=True, progress_cb=print)
    print("Finished. Open the app and go to page 6, or look in the results/ folder.")
