"""
Simple test script for the prediction API.
Run this AFTER the API is already running (either via uvicorn or via Docker).

Usage:
    python test_api.py
"""

import requests

URL = "http://127.0.0.1:8000/predict"

# Customer 1: an unremarkable, first-time contact - not very promising
customer_1 = {
    "age": 41, "job": "admin.", "marital": "married", "education": "university.degree",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "duration": 300, "campaign": 1,
    "pdays": 999, "previous": 0, "poutcome": "nonexistent",
    "emp.var.rate": 1.1, "cons.price.idx": 93.99, "cons.conf.idx": -36.4,
    "euribor3m": 4.86, "nr.employed": 5191.0,
}

# Customer 2: engaged on a long call, succeeded before - much more promising
customer_2 = {
    "age": 30, "job": "student", "marital": "single", "education": "university.degree",
    "default": "no", "housing": "no", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "duration": 600, "campaign": 1,
    "pdays": 3, "previous": 1, "poutcome": "success",
    "emp.var.rate": -1.8, "cons.price.idx": 92.89, "cons.conf.idx": -46.2,
    "euribor3m": 1.3, "nr.employed": 5099.1,
}

for name, customer in [("Customer 1 (unpromising)", customer_1), ("Customer 2 (promising)", customer_2)]:
    response = requests.post(URL, json=customer)
    print(f"\n{name}")
    print("Status code:", response.status_code)
    print("Response:", response.json())
