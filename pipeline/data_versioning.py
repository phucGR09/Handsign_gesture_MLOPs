import subprocess
from prefect import task

@task
def dvc_add_new_data():
    subprocess.run(["dvc", "add", "data/datasets/"])
    subprocess.run(["dvc", "push"])

@task
def git_commit_data_changes():
    subprocess.run(["git", "add", "data/datasets.dvc", ".gitignore"])
    subprocess.run(["git", "commit", "-m", "Update data"])
    subprocess.run(["git", "push"])
