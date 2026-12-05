
from prefect import flow, task
import subprocess
import sys


@task
def run_preprocessing():
    print("Starting preprocessing...")
    subprocess.run(
        [sys.executable, "src/preprocessing.py"],
        check=True
    )
    print("Preprocessing completed")


@task
def run_training():
    print("Starting model training...")
    subprocess.run(
        [sys.executable, "src/train.py"],
        check=True
    )
    print("Model training completed")


@task
def run_evaluation():
    print("Starting model evaluation...")
    subprocess.run(
        [sys.executable, "src/evaluate.py"],
        check=True
    )
    print("Model evaluation completed")


@flow(name="Agricultural-Irrigation-MLOps")
def irrigation_workflow():

    run_preprocessing()
    run_training()
    run_evaluation()

    print("COMPLETE MLOPS WORKFLOW EXECUTED SUCCESSFULLY")


if __name__ == "__main__":
    irrigation_workflow()
