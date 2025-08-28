# pipeline/scheduled_training.py
from prefect import flow
from prefect.schedules import CronSchedule

schedule = CronSchedule(cron="0 2 * * 0")  # Every Sunday 2 AM

@flow(name="Weekly Retraining", schedule=schedule)
def weekly_retrain():
    """Scheduled retraining hàng tuần"""
    if data_update_flow():
        return trigger_training_pipeline()
    return "No new data, skipping training"