# Telegram-бот для анализа акций с машинным обучением

Telegram-бот для прогнозирования цен акций с использованием трёх моделей машинного обучения: Random Forest, Prophet и LSTM.

## Возможности

- Прогноз цены акций на 30 дней вперёд
- Автоматический выбор лучшей модели по метрике MAPE
- Торговые рекомендации (сигналы покупки/продажи)
- Расчёт потенциальной прибыли
- Генерация графиков прогноза
- Логирование всех запросов в CSV

## Используемые модели

1. **Random Forest** — ансамблевый метод с лаговыми признаками
2. **Prophet** — статистическая модель от Meta для временных рядов
3. **LSTM** — рекуррентная нейронная сеть для последовательностей

## Технологии

- **Backend**: Mastra (TypeScript) + Inngest
- **ML**: Python (scikit-learn, Prophet, TensorFlow/Keras)
- **Данные**: Yahoo Finance API (yfinance)
- **LLM**: OpenAI GPT-4 через Replit AI Integrations

## Установка

### Требования

- Node.js 18+
- Python 3.10+
- PostgreSQL

### Шаги

1. Клонируйте репозиторий:
```bash
git clone https://github.com/YOUR_USERNAME/stock-analysis-bot.git
cd stock-analysis-bot
```

2. Установите зависимости Node.js:
```bash
npm install
```

3. Установите зависимости Python:
```bash
pip install yfinance pandas numpy scikit-learn prophet tensorflow matplotlib
```

4. Настройте переменные окружения:
```bash
cp .env.example .env
# Отредактируйте .env и добавьте:
# TELEGRAM_BOT_TOKEN=ваш_токен_бота
# DATABASE_URL=postgresql://...
# AI_INTEGRATIONS_OPENAI_API_KEY=ваш_ключ (или используйте Replit AI Integrations)
```

5. Запустите сервер:
```bash
npm run dev
```

6. В отдельном терминале запустите Inngest:
```bash
./scripts/inngest.sh
```

## Использование

1. Найдите вашего бота в Telegram
2. Отправьте сообщение в формате: `ТИКЕР СУММА`
   - Пример: `AAPL 1000`
   - Пример: `TSLA 5000`
3. Бот ответит прогнозом с графиком и рекомендациями

## Структура проекта

```
├── src/
│   ├── mastra/
│   │   ├── agents/          # AI агенты
│   │   ├── tools/           # Инструменты для агентов
│   │   ├── workflows/       # Рабочие процессы
│   │   └── index.ts         # Главный файл Mastra
│   └── triggers/            # Триггеры (Telegram webhook)
├── python_scripts/
│   └── stock_analyzer.py    # ML модели и анализ
├── docs/                    # Документация
└── scripts/                 # Скрипты запуска
```

## API эндпоинты

- `GET /telegram/register-webhook` — регистрация webhook для Telegram
- `GET /telegram/webhook-info` — информация о текущем webhook
- `POST /api/webhooks/telegram/action` — обработка сообщений от Telegram

## Лицензия

MIT
