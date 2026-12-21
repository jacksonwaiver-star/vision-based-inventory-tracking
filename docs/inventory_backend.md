# Clean and dirty inventory backend

This first version stores inventory in local SQLite. Each registered classifier label represents one physical shirt. Use the exact same label as its training folder (for example, `blue_stripes`). Register actual items and their initial status manually; there is no fake seed inventory.

## Architecture

- `backend/models.py`: statuses, movement and inventory records, domain errors.
- `backend/database.py`: storage protocol and SQLite implementation.
- `backend/inventory.py`: inventory rules and prediction review.
- `backend/api.py`: FastAPI HTTP interface, separate from persistence logic.
- `backend/requirements.txt`: backend-only dependencies (no PyTorch).
- `backend/requirements-dev.txt`: dependencies for the API tests.

The database lives at `local_images/inventory.db` by default, under the existing Git-ignored directory. The `shirts` table holds current status (`clean`, `dirty`, `in_use`); `inventory_events` holds each accepted movement, previous and new status, event ID, server-generated UTC timestamp and optional image source/confidence. Registration establishes the initial state, rather than creating a movement event. Counts are derived from current shirt states instead of maintaining separate counters.

## Start locally (PowerShell)

From the repository root:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive API or [http://127.0.0.1:8000/inventory/summary](http://127.0.0.1:8000/inventory/summary) to read counts. The database is created automatically on server startup. Keep the server bound to loopback: the prototype does not include authentication, TLS, user accounts or remote access.

## Register and move a shirt

In a separate PowerShell terminal, register one real item:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/shirts' -Method Post -ContentType 'application/json' -Body (@{
    shirt_id = 'blue_stripes'
    name = 'Blue with white stripes'
    status = 'clean'
} | ConvertTo-Json)
```

Repeat for each shirt, with the appropriate initial status. Use `in_use` for a shirt outside the bins.

When taking the shirt out of the clean bin:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/movements' -Method Post -ContentType 'application/json' -Body (@{
    event_id = 'clean-camera:clean_0001:remove'
    shirt_id = 'blue_stripes'
    bin_name = 'clean'
    action = 'remove'
    source = 'clean_0001.jpg'
} | ConvertTo-Json)
```

When placing it in the dirty bin:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/movements' -Method Post -ContentType 'application/json' -Body (@{
    event_id = 'dirty-camera:dirty_0001:place'
    shirt_id = 'blue_stripes'
    bin_name = 'dirty'
    action = 'place'
    source = 'dirty_0001.jpg'
} | ConvertTo-Json)
```

`place` sets the current bin; `remove` changes the shirt to `in_use` and is rejected if the shirt is not in the indicated bin. Placing a shirt in the bin it is already in records an unchanged-status event instead of incrementing a count. Placing a dirty shirt in the clean bin (after laundering) also works.

A stable event ID must be generated for each physical movement, e.g. from a globally unique capture identifier. Retry with the same ID and identical content to get the original accepted event without updating the shirt again. Reusing an ID for a different movement returns HTTP 409. Updating status and inserting its event use one SQLite transaction, including when concurrent requests arrive.

## Model integration

The existing classifier returns `predicted_class`, `probability`, `source` and a classification status. Send those fields (not the entire record, which also has a `probabilities` mapping) along with the physical bin, action, event ID and confirmation to `POST /predictions`. For example:

```json
{
  "event_id": "dirty-camera:dirty_0002:place",
  "predicted_class": "blue_stripes",
  "probability": 0.95,
  "source": "dirty_0002.jpg",
  "status": "classified",
  "bin_name": "dirty",
  "action": "place",
  "confirmed": true
}
```

By default unconfirmed predictions return HTTP 409 with no inventory change, even with high softmax scores. Only confirm an inspected, correct label and physical movement. Use `/movements` with the corrected registered label if the prediction is wrong. The backend rejects unknown labels and failed classifications.

Once the model is validated, automatic updates can be enabled locally by setting the following environment variables **before** starting the server:

```powershell
$env:INVENTORY_AUTO_APPLY_PREDICTIONS = '1'
$env:INVENTORY_MIN_CONFIDENCE = '0.90'
```

The threshold is an illustrative review rule, not a calibrated accuracy guarantee or an unknown-shirt detector. Unconfirmed predictions below the configured threshold still require confirmation. Use a validated threshold and review failure cases before enabling automatic updates.

The existing camera and classification scripts do not call this API automatically yet. A photo identifies the garment but does not establish whether it is being placed or removed; the caller must supply that action explicitly. Process captures in physical movement order: this initial backend applies accepted requests in arrival order and does not reconcile late-arriving events. It does not yet support multiple physically indistinguishable shirts under one classifier label.

## API reference

| Method | Route | Purpose |
| --- | --- | --- |
| GET | /health | Local readiness |
| POST | /shirts | Register a shirt and initial status |
| GET | /shirts | List all shirts |
| GET | /shirts/{shirt_id} | Current shirt state |
| GET | /inventory/summary | Clean, dirty, in-use and total counts |
| POST | /movements | Record a known shirt movement |
| POST | /predictions | Apply a verified or explicitly enabled prediction |
| GET | /events | Newest-first event history; optional shirt_id and limit (1–500) |

## Tests

```powershell
python -m pip install -r backend/requirements-dev.txt
python -m unittest discover -s tests -p "test_inventory*.py" -v
```

Tests use temporary SQLite databases and FastAPI's test client; they do not change real inventory. They cover status transitions, persistence, wrong-bin removal, duplicate and concurrent events, prediction confirmation, threshold gating and API validation.

## Future DynamoDB migration

Implement the `InventoryStore` protocol in a DynamoDB adapter. For movement writes, use transactional conditional writes so the current shirt and immutable event are committed together and conflicting event IDs are rejected. The business rules and HTTP routes can stay unchanged. DynamoDB provisioning, deployment, authentication and phone app integration are separate future work.
