# Rate Limit Policy — Zarvan AI

## TGJU
- Official rate limit: Unknown / Not documented
- Request delay used: 2 seconds
- Concurrent requests: 1
- Policy status: Conservative client-side delay
- Evidence: Previous crawl implementation

## ESTJT
- Official rate limit: Unknown / Not documented
- Request delay used: 2 seconds
- Concurrent requests: 1
- Policy status: Conservative client-side delay
- Evidence: Previous crawl implementation

## Operational Rules
- Do not increase request frequency without checking source policies.
- Respect HTTP 429 responses.
- Respect Retry-After headers when provided.
- Avoid unnecessary repeated requests.
- Record request timestamps and response status codes.

## Important Note
The 2-second delay is our own conservative setting.
It is NOT a verified official rate limit of either source.
