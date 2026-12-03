FROM apache/airflow:2.10.5-python3.10

USER root
RUN mkdir -p /opt/ml-venv && chown airflow: /opt/ml-venv

USER airflow
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN python -m venv /opt/ml-venv \
    && /opt/ml-venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/ml-venv/bin/pip install --no-cache-dir -r /tmp/requirements-ml.txt