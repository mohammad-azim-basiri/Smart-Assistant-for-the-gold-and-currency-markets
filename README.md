# Smart-Assistant-for-the-gold-and-currency-markets

Smart Assistant for the gold and currency markets project is a Persian-language intelligent assistant for the gold and foreign exchange market, powered by RAG, MCP, and LLMs. It combines knowledge retrieval, real-time price extraction, financial calculations, and tool-based search to deliver reliable, source-grounded answers.

Being Developed Ended in 2 weeks

## Run with Docker

```bash
cp .env.example .env        # fill in API keys
docker compose up -d --build
```

- UI: http://localhost:8000
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

Full guide (secrets, persistent storage, health checks, failure tests): [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
