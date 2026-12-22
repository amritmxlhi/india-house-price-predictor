# API reference

Base URL (local): `http://127.0.0.1:5000`. All responses are JSON except `/`. Prices are integers in Indian rupees.

## `POST /api/predict`

Estimate a price.

**Request body** (`Content-Type: application/json`)

| Field | Type | Required | Rules |
|---|---|---|---|
| `city` | string | yes | Mumbai, Delhi, Gurugram, Noida, Bengaluru, Hyderabad, Pune, Chennai, Kolkata, Ahmedabad, Chandigarh, Ludhiana, Jaipur, Lucknow, Kochi |
| `locality_tier` | string | yes | `Premium`, `Mid-range`, `Budget` |
| `property_type` | string | yes | `Apartment`, `Builder Floor`, `Independent House`, `Villa` |
| `area_sqft` | integer | yes | Built-up area, 250–10,000 |
| `bhk` | integer | yes | 1–7 |
| `bathrooms` | integer | yes | 1–8, and at most BHK + 3 |
| `floor` | integer | yes | 0–80; 0 is the ground floor; not above `total_floors` |
| `total_floors` | integer | yes | 0–80; a G+10 building is 10 |
| `age_years` | integer | no | 0–60; blank is filled in by the model |
| `furnishing` | string | yes | `Unfurnished`, `Semi-Furnished`, `Furnished` |
| `parking` | integer | no | 0–5 car spots; blank is filled in by the model |
| `has_lift`, `gated_society`, `near_metro` | boolean | no | default `false` |

Numbers may be sent as strings (`"1,500"` is accepted).

**Example**

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"city":"Ludhiana","locality_tier":"Mid-range","property_type":"Independent House",
       "area_sqft":1800,"bhk":3,"bathrooms":3,"floor":0,"total_floors":1,"age_years":8,
       "furnishing":"Semi-Furnished","parking":2,
       "has_lift":false,"gated_society":false,"near_metro":false}'
```

**200 OK** (values from the model shipped with this project; a retrained model differs slightly)

```json
{
  "price": 7730000,
  "low": 6720000,
  "high": 8900000,
  "price_per_sqft": 4300,
  "interval_level": 0.8,
  "what_if": [
    {"label": "Furnished instead of semi-furnished", "delta": 480000, "percent": 6.2},
    {"label": "One more parking spot", "delta": 330000, "percent": 4.3}
  ],
  "city_comparison": [
    {"city": "Mumbai", "price": 36860000, "selected": false},
    {"city": "Ludhiana", "price": 7730000, "selected": true}
  ],
  "warnings": [],
  "model": {"name": "Gradient boosting (tuned)", "rows": 15000, "median_error_pct": 7.3,
            "r2": 0.965, "interval_level": 0.8, "data_source": "synthetic",
            "sklearn_version": "1.10.0", "trained_at": "…"}
}
```

`what_if` holds up to four changes with the largest effect (rupee difference and percent). `city_comparison` lists all 15 cities (shortened above), most expensive first. `warnings` has plain-language notes about unusual inputs.

**422 Unprocessable Entity**: validation failed. Keys are field names; `_` means the body wasn’t a JSON object.

```json
{ "error": "validation_failed", "fields": { "floor": "Floor can't be higher than the floors in the building (ground floor is 0)." } }
```

**503**: no trained model. **500**: unexpected failure (details are logged server-side only). **413**: body larger than 16 KB.

## `GET /api/metadata`

Field specifications, the allowed choices for each category, and the model summary (or `null` if no model).

## `GET /health`

`200 {"status":"ok","model_loaded":true}` or `503 {"status":"model_missing","model_loaded":false}`. Use for load balancer or container health checks.

## `GET /`

The web UI (HTML).
