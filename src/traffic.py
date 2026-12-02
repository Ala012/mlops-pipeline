"""Simule des clients: envoie des échantillons réels du jeu de données à l'API.

Usage: python -m src.traffic http://localhost:8000 [shift]
`shift` (en écarts-types) décale les features pour simuler une dérive (projet 4).
"""
import json
import random
import sys
import time
import urllib.request

from sklearn.datasets import load_breast_cancer

base = sys.argv[1]
shift = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

X = load_breast_cancer(as_frame=True).frame.drop(columns="target")
std = X.std()

while True:
    row = X.iloc[random.randrange(len(X))] + shift * std * random.random()
    body = json.dumps({"features": row.to_dict()}).encode()
    req = urllib.request.Request(base + "/predict", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except Exception as e:  # noqa: BLE001 - l API peut redémarrer
        print("erreur:", e, flush=True)
    time.sleep(random.uniform(0.05, 0.3))
