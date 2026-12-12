import json

for d in devices[:3]:

    print(
        json.dumps(
            d.get("openaps", {}),
            indent=2,
            ensure_ascii=False
        )
    )
