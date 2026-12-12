import requests
import json

BASE_URL = "https://muranyimate.10be.de/api/v1"

url = BASE_URL + "/devicestatus.json"

params = {
    "count": 3
}

response = requests.get(
    url,
    params=params,
    timeout=60
)

response.raise_for_status()

devices = response.json()

for d in devices:
    print("=" * 60)

    print(
        json.dumps(
            d.get("openaps", {}),
            indent=2,
            ensure_ascii=False
        )
    )
