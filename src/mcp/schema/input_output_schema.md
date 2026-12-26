## get_latest_quote

```python
Input Schema:
{
  "properties": {
    "asset": {
      "title": "Asset",
      "type": "string"
    },
    "market": {
      "anyOf": [
        {
          "enum": [
            "gold",
            "currency"
          ],
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Market"
    }
  },
  "required": [
    "asset"
  ],
  "type": "object",
  "title": "get_latest_quoteArguments"
}
```

```python
Output Schema:
{
  "properties": {
    "status": {
      "title": "Status",
      "type": "string"
    },
    "quote": {
      "anyOf": [
        {
          "additionalProperties": true,
          "type": "object"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Quote"
    },
    "error_code": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Error Code"
    },
    "message": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Message"
    },
    "trace_id": {
      "default": "",
      "title": "Trace Id",
      "type": "string"
    },
    "execution_time_ms": {
      "default": 0.0,
      "title": "Execution Time Ms",
      "type": "number"
    }
  },
  "required": [
    "status"
  ],
  "type": "object",
  "title": "QuoteOutput"
}
```

## calculate_market_value

```python
Input Schema:
{
  "properties": {
    "asset": {
      "title": "Asset",
      "type": "string"
    },
    "quantity": {
      "title": "Quantity",
      "type": "string"
    },
    "market": {
      "anyOf": [
        {
          "enum": [
            "gold",
            "currency"
          ],
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Market"
    },
    "allow_stale": {
      "default": false,
      "title": "Allow Stale",
      "type": "boolean"
    }
  },
  "required": [
    "asset",
    "quantity"
  ],
  "type": "object",
  "title": "calculate_market_valueArguments"
}
```

```python
Output Schema:
{
  "properties": {
    "status": {
      "title": "Status",
      "type": "string"
    },
    "calculation": {
      "anyOf": [
        {
          "additionalProperties": true,
          "type": "object"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Calculation"
    },
    "quote_metadata": {
      "anyOf": [
        {
          "additionalProperties": true,
          "type": "object"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Quote Metadata"
    },
    "disclaimer": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Disclaimer"
    },
    "message": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Message"
    },
    "error_code": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Error Code"
    },
    "quote": {
      "anyOf": [
        {
          "additionalProperties": true,
          "type": "object"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Quote"
    },
    "trace_id": {
      "default": "",
      "title": "Trace Id",
      "type": "string"
    },
    "execution_time_ms": {
      "default": 0.0,
      "title": "Execution Time Ms",
      "type": "number"
    }
  },
  "required": [
    "status"
  ],
  "type": "object",
  "title": "CalculationOutput"
}
```

## get_rate_service_health

```python
Input Schema:
{
  "properties": {},
  "type": "object",
  "title": "get_rate_service_healthArguments"
}
```

```python
Output Schema:
{
  "properties": {
    "status": {
      "title": "Status",
      "type": "string"
    },
    "checked_at": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Checked At"
    },
    "markets": {
      "additionalProperties": {
        "$ref": "#/$defs/MarketHealth"
      },
      "title": "Markets",
      "type": "object"
    },
    "error_code": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Error Code"
    },
    "message": {
      "anyOf": [
        {
          "type": "string"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Message"
    },
    "trace_id": {
      "default": "",
      "title": "Trace Id",
      "type": "string"
    },
    "execution_time_ms": {
      "default": 0.0,
      "title": "Execution Time Ms",
      "type": "number"
    }
  },
  "required": [
    "status"
  ],
  "type": "object",
  "$defs": {
    "MarketHealth": {
      "properties": {
        "available": {
          "title": "Available",
          "type": "boolean"
        },
        "records": {
          "title": "Records",
          "type": "integer"
        },
        "retrieved_at": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "null"
            }
          ],
          "title": "Retrieved At"
        },
        "is_stale": {
          "title": "Is Stale",
          "type": "boolean"
        },
        "status": {
          "title": "Status",
          "type": "string"
        }
      },
      "required": [
        "available",
        "records",
        "retrieved_at",
        "is_stale",
        "status"
      ],
      "title": "MarketHealth",
      "type": "object"
    }
  },
  "title": "HealthOutput"
}
```