Автоматический роутинг жалоб клиентов по категориям из датасета Banking77

## Что было сделано

- TF-IDF + логистическая регрессия
- 84.5% accuracy на валидационной выборке
- FastAPI REST API
- Упаковано в Docker

## Тренировка

Запускайте по порядку:

```bash
jupyter notebook src/01_data_preparation.ipynb

jupyter notebook src/02_train_model.ipynb

jupyter notebook src/03_threshold_selection.ipynb
```

## Поднятие API

### локально

```bash
python -m uvicorn src.api:app --reload
```

### через Docker

```bash
docker build -t ticket-classifier .

docker run -p 8000:8000 ticket-classifier
```

## API эндпоинты

### Health Check

```bash
curl http://localhost:8000/health
```

Response:

```json
{"status": "ok"}
```

### Получение предсказания

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I cant activate my new card",
    "top_k": 3
  }'
```

Response:

```json
{
  "category": "activate_my_card",
  "confidence": 0.914,
  "needs_human_review": false,
  "top_k": [
    ["activate_my_card", 0.914],
    ["card_arrival", 0.030],
    ["card_linking", 0.008]
  ],
  "threshold": 0.30
}
```

## License

MIT
