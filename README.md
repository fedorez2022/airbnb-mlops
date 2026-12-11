# Airbnb London: предсказание цены за ночь

## Задача
Регрессия: предсказать цену за ночь (`price`) объявления Airbnb в Лондоне.

## Данные
Снимок Inside Airbnb (Лондон), файл `s3://mlops26-course-bucket/prepared/listings.csv`
в Yandex Object Storage. Признаки: `latitude`, `longitude`, `accommodates`, `bedrooms`,
`beds` (числовые), `neighbourhood_cleansed`, `room_type` (категориальные).
Объявления с ценой выше 1000 исключены как выбросы.

## Модель и метрики
sklearn Pipeline: ColumnTransformer (медиана + StandardScaler для чисел,
most_frequent + OneHotEncoder для категорий) и Ridge(alpha=1.0). Разбиение 80/20.

| Модель | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (среднее) | 122.5 | 165.79 | 0.000 |
| Ridge | 75.5 | 112.03 | 0.542 |

## Структура
```
notebooks/01_training.ipynb   обучение и метрики
notebooks/02_pipeline.ipynb   Pipeline, сохранение и загрузка model.pkl
notebooks/03_mlflow.ipynb     эксперименты MLflow
tests/                        pytest-тесты данных, Pipeline и API
src/data.py                   чтение из S3, очистка
src/pipeline.py               сборка Pipeline, метрики
src/train.py                  batch-скрипт обучения
src/make_predictions.py       подготовка CSV с предсказаниями
data/                         CSV с предсказаниями
api/main.py                   FastAPI-сервис
docker/                       Dockerfile для train и api
compose.yaml                  запуск обоих сервисов
pytest.ini                    настройки pytest
app.py                        Streamlit-приложение
```

## Настройка S3
Скопируйте `.env.example` в `.env` и заполните:
- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` — ключи доступа
- `AWS_DEFAULT_REGION` — `ru-central1`
- `S3_ENDPOINT_URL` — `https://storage.yandexcloud.net`
- `S3_BUCKET`, `S3_KEY` — бакет и путь к CSV

Файл `.env` в Git не коммитится.

## Запуск ноутбуков
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```
Откройте ноутбуки из папки `notebooks/` и выполните ячейки по порядку.

## Запуск в Docker
```bash
docker compose up --build
```
Сервис `train` обучает модель и сохраняет `model.pkl` в volume `model-data`,
затем стартует `api` на порту 8000. Документация: http://localhost:8000/docs

## Пример запроса
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude":51.5,"longitude":0.2,"accommodates":1,"bedrooms":1,"beds":1,"neighbourhood_cleansed":"Westminster","room_type":"Entire home/apt"}'
```
Ответ: `{"price": 388.3}`

## Эксперименты (MLflow)
Ноутбук `notebooks/03_mlflow.ipynb` обучает Pipeline с разными параметрами
(Ridge с alpha 0.1, 1, 10, 100 и RandomForest), логирует гиперпараметры, метрики
на test и сам Pipeline как артефакт в локальную папку `mlruns/`.
Сравнение выводится через `mlflow.search_runs()`.

| Запуск | MAE | RMSE | R2 |
|---|---|---|---|
| Ridge с alpha 0.1 | 75.531 | 112.009 | 0.543 |
| Ridge с alpha 1 | 75.486 | 112.030 | 0.543 |
| Ridge с alpha 10 | 75.308 | 112.225 | 0.542 |
| Ridge с alpha 100 | 74.956 | 112.852 | 0.536 |
| Random forest | 60.014 | 92.356 | 0.690 |

UI (необязательно): `mlflow ui --backend-store-uri mlruns`, затем http://localhost:5000

## Тесты
```bash
pip install -r requirements-dev.txt
pytest -v
```
Тесты не требуют S3, Docker и полного обучения: данные синтетические (`tests/conftest.py`),
boto3 подменяется mock-объектом, API проверяется через FastAPI TestClient.

## CI
GitHub Actions (`.github/workflows/tests.yml`) при каждом push и pull_request
устанавливает Python 3.11 и зависимости и запускает pytest. Результаты на вкладке Actions.
git add .
git commit -m "Add GitHub Actions workflow for pytest"
git push -u origin feature/ci

## Streamlit: анализ предсказаний
Подготовка CSV (нужен `.env` и обученная модель):
```bash
python -m src.train
python -m src.make_predictions
```
Скрипт сохраняет `data/predictions_base.csv` (половина test) и `data/predictions_new.csv`
(вторая половина, только объявления от 3 гостей: имитация сдвига данных).
Готовые CSV уже лежат в репозитории, поэтому приложение можно запустить сразу:
```bash
streamlit run app.py
```
Приложение показывает число объектов, статистики и MAE, гистограмму и boxplot
предсказаний, среднюю цену по типу жилья и сравнение выборок (сдвиг среднего, KS-тест).
Можно загрузить свои CSV с колонкой `prediction`.
