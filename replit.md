# Replit.md

## Overview

This is a Telegram bot for stock analysis and forecasting using machine learning. The bot allows users to input a stock ticker and investment amount, then receives price predictions, trading recommendations, and potential profit calculations. The system uses three different ML approaches (Random Forest, Prophet, and LSTM) to forecast stock prices 30 days ahead, automatically selecting the best-performing model.

The backend is built with Mastra, a TypeScript framework for AI-powered applications, using Inngest for durable workflow execution. The project combines Python scripts for ML/data analysis with a TypeScript agent orchestration layer.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Core Framework
- **Mastra**: TypeScript framework for building AI agents and workflows
- **Inngest**: Provides durable execution for workflows - if a workflow fails, it can resume from where it left off
- **AI SDK**: Uses Vercel AI SDK for model integration (supports OpenAI, Anthropic, and 40+ providers)

### Agent Architecture
The system uses Mastra agents defined in `src/mastra/agents/`. Agents have:
- System instructions defining behavior
- Model configuration (e.g., OpenAI GPT-4)
- Optional memory for conversation history
- Tools for external API calls and computations

### Workflow Orchestration
Workflows in `src/mastra/workflows/` define multi-step processes:
- Steps have typed input/output schemas using Zod
- Steps can call agents, tools, or external APIs
- Support for branching, parallel execution, and human-in-the-loop patterns
- Suspend/resume capability for long-running operations

### Trigger System
Located in `src/triggers/`:
- **Telegram triggers**: Handle incoming bot messages via webhook
- **Cron triggers**: Time-based scheduled workflows
- **Webhook triggers**: Generic connector support (Slack, Linear, etc.)

Triggers are registered in `src/mastra/index.ts` before Mastra initialization.

### Stock Analysis Pipeline (Python)
Located in `python_scripts/stock_analyzer.py`:
- Fetches 2 years of stock data via yfinance
- Trains 3 model types: Random Forest, Prophet (statistical), LSTM (neural network)
- Compares models using MAPE/RMSE metrics
- Generates 30-day forecasts and trading recommendations
- Outputs investment strategy with buy/sell signals

### Storage Layer
- **PostgreSQL**: Primary storage via `@mastra/pg` for workflow state and memory
- **LibSQL**: Alternative lightweight storage option via `@mastra/libsql`
- Both support vector embeddings for semantic memory recall

### Memory System
Agents can have:
- **Conversation history**: Recent messages (configurable limit)
- **Semantic recall**: Vector-based retrieval of relevant past messages
- **Working memory**: Persistent user preferences/data across sessions

## External Dependencies

### AI/ML Services
- **OpenAI API**: Primary LLM provider (requires `OPENAI_API_KEY`)
- **OpenRouter**: Alternative model routing (requires `OPENROUTER_API_KEY`)
- **yfinance**: Stock data API (Python, no key required)

### Messaging/Bots
- **Telegram Bot API**: Webhook-based bot integration (requires `TELEGRAM_BOT_TOKEN`)
- **Slack Web API**: Optional Slack integration (requires `SLACK_BOT_TOKEN`)

### Infrastructure
- **Inngest**: Workflow durability and orchestration (local dev server or Inngest Cloud)
- **PostgreSQL**: Database with pgvector extension for embeddings
- **Pino**: Structured logging

### Development Tools
- **Mastra CLI**: `npm run dev` starts development server with hot reload
- **Inngest CLI**: `npx inngest dev` for local workflow debugging
- **TypeScript/TSX**: Runtime with ES modules

### Key Environment Variables
```
OPENAI_API_KEY=<required>
TELEGRAM_BOT_TOKEN=<required for bot>
DATABASE_URL=<postgres connection string>
```