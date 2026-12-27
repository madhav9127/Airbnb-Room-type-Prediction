# NYC Airbnb Room Type Predictor

A machine learning web app that predicts whether a New York City Airbnb listing is an **entire home/apt**, a **private room** or a **shared room**, based on its location, price, availability and review activity.

**Live demo:** https://nyc-airbnb-room-type.onrender.com
**API docs:** https://nyc-airbnb-room-type.onrender.com/docs

> The demo runs on a free Render instance that sleeps when idle, so the first load can take about a minute.

## Features

- Web form with ready-made example listings
- Probability shown for each of the three room types
- REST API with input validation
- One service hosts both the web page and the API

## Tech stack

| Part | Tools |
| --- | --- |
| Model | scikit-learn, pandas, joblib |
| API | FastAPI, Pydantic, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Hosting | Render |

## Model

- **Data:** [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) from Kaggle (48,895 listings)
- **Cleaning:** drops identifier columns, fills missing `reviews_per_month` with 0, and caps `price` and `minimum_nights` at the 99th percentile
- **Preprocessing:** median imputation and scaling for numeric features; one-hot encoding for borough and neighbourhood
- **Final model:** Random Forest with balanced class weights, tuned with `RandomizedSearchCV`

Models compared with 3-fold cross-validation on the training set:

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Logistic Regression | 0.659 | 0.522 |
| Decision Tree | 0.782 | 0.647 |
| **Random Forest** | **0.851** | **0.715** |
| Gradient Boosting | 0.850 | 0.705 |

After tuning, the Random Forest scored **85.6% accuracy** and **0.741 macro F1** on the held-out 33% test set. Shared rooms are a small minority of the data, which is why macro F1 is reported alongside accuracy.

## Run locally

Requires Python 3.12 (the deployed version is 3.12.7). From the project folder:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://localhost:8000.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Web page |
| GET | `/health` | Health check |
| POST | `/predict` | Predict the room type |

Example body for `POST /predict`:

```json
{
  "latitude": 40.7484,
  "longitude": -73.9857,
  "price": 120,
  "minimum_nights": 2,
  "number_of_reviews": 84,
  "reviews_per_month": 2.3,
  "calculated_host_listings_count": 1,
  "availability_365": 210,
  "neighbourhood_group": "Manhattan",
  "neighbourhood": "Midtown"
}
```

Response (probabilities rounded here), in the order entire home/apt, private room, shared room:

```json
{
  "Predicted_room_type": "Entire home/apt",
  "Probability": [0.599, 0.369, 0.031]
}
```

## Project structure

```text
main.py                                    FastAPI app
Model_Pipeline.pkl                         Trained preprocessing and model pipeline
index.html, style.css, script.js           Frontend
nyc_airbnb_room_type_classification.ipynb  Data analysis and model training
the_build_line_guide.html                  Visual guide from data to deployment
requirements.txt, runtime.txt              Python dependencies and version
render.yaml                                Render deployment settings
```

## Deployment

`render.yaml` describes the service. In Render, choose **New > Blueprint** and select this repository.

## Credits

Based on the original project by [tanishq-latent](https://github.com/tanishq-latent/NYC-Airbnb-Room-Type-Predictor).
