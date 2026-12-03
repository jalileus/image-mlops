"""
Airflow DAG: получение новых данных каждые 5 минут, обучение и сравнение моделей
только после накопления достаточного количества новых изображений
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


# Код проекта выполняется в отдельном окружении /opt/ml-venv из корня проекта
ML_PYTHON = "cd /opt/project && PYTHONPATH=src /opt/ml-venv/bin/python"

with DAG(
    dag_id="cifar10_mlops_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="*/5 * * * *",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    tags=["cifar10", "mlops"],
) as dag:

    bootstrap = BashOperator(
        task_id="bootstrap",
        bash_command=f'{ML_PYTHON} -c "from fetch_data import bootstrap; bootstrap()"',
    )

    fetch_new_batch = BashOperator(
        task_id="fetch_new_batch",
        bash_command=f'{ML_PYTHON} -c "from fetch_data import collect_new_batches; collect_new_batches()"',
    )

    # Задача пропускается, обучение не запускается
    check_threshold = BashOperator(
        task_id="check_threshold",
        bash_command=(
            f'{ML_PYTHON} -c "import sys; from fetch_data import should_train; '
            f'sys.exit(0 if should_train() else 99)"'
        ),
        skip_on_exit_code=99,
    )

    train_compare_promote = BashOperator(
        task_id="train_compare_promote",
        bash_command=f'{ML_PYTHON} -c "from pipeline import run_pipeline; run_pipeline()"',
        execution_timeout=timedelta(hours=4),
    )

    mark_batches_used = BashOperator(
        task_id="mark_batches_used",
        bash_command=f'{ML_PYTHON} -c "from fetch_data import mark_batches_used; mark_batches_used()"',
    )

    bootstrap >> fetch_new_batch >> check_threshold >> train_compare_promote >> mark_batches_used