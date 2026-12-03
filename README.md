# MLOps-пайплайн для классификации изображений CIFAR-10

**Студент:** Алхажали Жалал

**Группа:** М05-607в

Домашнее задание №5 по MLOps — автоматический пайплайн, который каждые 5 минут получает новые
изображения, проверяет их качество, при накоплении достаточного количества данных обучает
новую модель, сравнивает её с текущей production-моделью и переводит в production, только если
она лучше. Всё запускается одной командой: `docker compose up -d`.

## Технологии

- **Модель:** PyTorch, ResNet18 (адаптирована под 32×32), 10 классов
- **Оркестрация:** Apache Airflow (DAG каждые 5 минут)
- **Эксперименты и реестр моделей:** MLflow
- **База данных качества:** SQLite + SQLAlchemy ORM
- **Дашборды:** Grafana
- **API:** FastAPI
- **Запуск:** Docker Compose

## Данные

Датасет **CIFAR-10**:

- **Train (45 000)** — разбит на 90 батчей по 500 изображений. Поступление новых данных
  имитируется: при каждом запуске DAG «приходит» следующий батч.
- **Validation (5 000)** — фиксированная выборка, на ней сравниваются кандидат и production-модель.
- **Test (10 000)** — только для финального тестирования (`src/test.py`), в выборе моделей не участвует.

## Схема пайплайна

![Схема пайплайна](docs/pipeline.png)

| Шаг | Что делает |
|---|---|
| `bootstrap` | Создаёт таблицы БД, при необходимости скачивает CIFAR-10 и готовит выборки |
| `fetch_new_batch` | Получает следующий батч (500 изображений), проверяет качество (открывается ли файл, размер 32×32, RGB, дубликаты по SHA-256) и записывает метрики в БД |
| `check_threshold` | Если новых изображений меньше 2500 — обучение пропускается |
| `train_compare_promote` | Обучает модель-кандидата, сравнивает с production по **accuracy** на validation, продвигает в production, только если кандидат лучше |
| `mark_batches_used` | Помечает батчи как использованные, счётчик новых данных обнуляется |

При первом обучении production-модели ещё нет, поэтому первая модель сразу становится production.

## База данных качества

Отдельная база `mlops_quality.db`, работа через SQLAlchemy ORM (`database.py`, `db_orm.py`,
`db_logging.py`; сессии открываются через контекст-менеджер и закрываются автоматически).

| Таблица | Что хранит |
|---|---|
| `pipeline_runs` | История запусков: статус, версии моделей, решение (`INITIALIZED` / `PROMOTED` / `REJECTED`), длительность |
| `data_quality_metrics` | Для каждого батча: получено, валидных, невалидных, дубликатов |
| `model_evaluations` | Accuracy, macro precision / recall / F1 кандидата и production на validation |

## Запуск

Нужен Docker с Docker Compose (на Windows — Docker Desktop + WSL 2, желательно ≥ 5 ГБ памяти для Docker).

```bash
cp .env.example .env
docker compose up -d
```

Первый запуск занимает время: собирается образ (~3 ГБ) и скачивается датасет.
Первая модель обучается примерно через 25 минут (после 5 батчей), дальше — после каждых
следующих 5 батчей.

| Сервис | Адрес | Логин / пароль |
|---|---|---|
| Airflow | http://localhost:8080 | `admin` / `admin` |
| MLflow | http://localhost:5000 | — |
| Grafana | http://localhost:3000 | `admin` / `admin` |
| API | http://localhost:8000/docs | — |

- **MLflow:** эксперимент `CIFAR10-Image-Classification`, модель `cifar10-resnet18`
  с алиасами `production` и `candidate`.
- **Grafana:** дашборд **MLOps → CIFAR-10 MLOps Pipeline** (подключается автоматически):
  количество батчей, текущая версия модели, качество данных, accuracy кандидата и production,
  история запусков.

## API

| Метод | Путь | Описание |
|---|---|---|
| `GET` | `/health` | Версия загруженной модели |
| `POST` | `/predict` | Предсказание класса для загруженного изображения |
| `POST` | `/reload` | Загрузить новую production-модель, если она появилась |

Перед каждым `/predict` API проверяет, не сменилась ли production-версия в MLflow, и при
необходимости сам загружает новую модель.

```bash
curl -X POST -F "file=@data/processed/images/test/test_00000.png" http://localhost:8000/predict
```

Удобнее через браузер: http://localhost:8000/docs → `/predict` → **Try it out**.

## Остановка и сброс

```bash
docker compose down
```

Полный сброс (история и модели удаляются, изображения остаются):

```bash
docker compose down -v
rm -rf mlflow.db mlruns mlops_quality.db models reports data/batches/arrival_state.csv data/processed/train_available.csv
```

## Структура проекта

```
image-mlops/
├── dags/cifar10_pipeline_dag.py   # Airflow DAG
├── docs/pipeline.png              # схема пайплайна
├── docker/airflow/Dockerfile      # образ Airflow + окружение для ML-кода
├── grafana/                       # источник данных и дашборд
├── src/
│   ├── download_data.py           # скачивание CIFAR-10
│   ├── prepare_dataset.py         # разбиение на выборки и батчи
│   ├── preprocessing.py           # проверка качества изображений
│   ├── fetch_data.py              # поступление батчей и порог обучения
│   ├── dataset.py, model.py       # DataLoader и ResNet18
│   ├── train.py, evaluate.py      # обучение и метрики (MLflow)
│   ├── model_comparison.py        # сравнение и продвижение модели
│   ├── pipeline.py                # обучение → сравнение → продвижение
│   ├── database.py, db_orm.py, db_logging.py   # БД качества (ORM)
│   ├── api.py                     # API для предсказаний
│   └── test.py                    # финальное тестирование
├── docker-compose.yml
├── requirements-ml.txt
└── .env.example
```

## Источники

- **Датасет CIFAR-10:** A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 —
  https://www.cs.toronto.edu/~kriz/cifar.html
- **Модель ResNet18:** K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image Recognition*, 2015 —
  https://arxiv.org/abs/1512.03385 (реализация из `torchvision.models`, обучение с нуля, без предобученных весов)
- **PyTorch / torchvision:** https://pytorch.org
- **MLflow:** https://mlflow.org
- **Apache Airflow:** https://airflow.apache.org
- **Grafana** и плагин SQLite: https://grafana.com, https://grafana.com/grafana/plugins/frser-sqlite-datasource/
- **FastAPI:** https://fastapi.tiangolo.com
