import { createTool } from "@mastra/core/tools";
import { z } from "zod";
import { spawn } from "child_process";
import * as fs from "fs";
import * as path from "path";

const TradingSignalSchema = z.object({
  day: z.number(),
  date: z.string(),
  price: z.number(),
});

const TradeSchema = z.object({
  action: z.string(),
  day: z.number(),
  date: z.string(),
  price: z.number(),
  shares: z.number(),
  value: z.number(),
});

const ProfitAnalysisSchema = z.object({
  strategy: z.string(),
  initial_investment: z.number().optional(),
  final_value: z.number().optional(),
  profit: z.number(),
  profit_percent: z.number(),
  trades: z.array(TradeSchema).optional(),
});

const StockAnalysisResultSchema = z.object({
  ticker: z.string(),
  investment_amount: z.number(),
  current_price: z.number(),
  forecast_end_price: z.number(),
  price_change: z.number(),
  price_change_percent: z.number(),
  best_model: z.string(),
  best_mape: z.number(),
  all_model_mapes: z.record(z.string(), z.number()),
  forecast_days: z.number(),
  forecast_dates: z.array(z.string()),
  forecast_prices: z.array(z.number()),
  trading_signals: z.object({
    buy_days: z.array(TradingSignalSchema),
    sell_days: z.array(TradingSignalSchema),
  }),
  profit_analysis: ProfitAnalysisSchema,
  chart_path: z.string(),
  data_period: z.string(),
  data_points: z.number(),
  analysis_timestamp: z.string(),
});

const ErrorResultSchema = z.object({
  error: z.literal(true),
  message: z.string(),
  ticker: z.string(),
  investment_amount: z.number(),
});

function runPythonScript(
  ticker: string,
  investmentAmount: number,
  userId: string
): Promise<string> {
  return new Promise((resolve, reject) => {
    const workspaceRoot = process.env.REPL_HOME || "/home/runner/workspace";
    const scriptPath = path.join(
      workspaceRoot,
      "python_scripts",
      "stock_analyzer.py"
    );

    const python = spawn("python", [
      scriptPath,
      ticker,
      investmentAmount.toString(),
      userId,
    ], {
      cwd: workspaceRoot,
    });

    let stdout = "";
    let stderr = "";

    python.stdout.on("data", (data) => {
      stdout += data.toString();
    });

    python.stderr.on("data", (data) => {
      stderr += data.toString();
    });

    python.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(`Python script error: ${stderr || stdout}`));
      } else {
        resolve(stdout);
      }
    });

    python.on("error", (error) => {
      reject(new Error(`Failed to start Python script: ${error.message}`));
    });
  });
}

function extractJsonFromOutput(output: string): string {
  const lines = output.split("\n");
  let jsonStartIndex = -1;

  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim().startsWith("{")) {
      jsonStartIndex = i;
      break;
    }
  }

  if (jsonStartIndex === -1) {
    throw new Error("No JSON found in Python output");
  }

  return lines.slice(jsonStartIndex).join("\n");
}

export const stockAnalysisTool = createTool({
  id: "stock-analysis-tool",

  description: `Analyzes stock prices using three ML models (Random Forest, Prophet, LSTM), 
    compares them, selects the best one, creates a 30-day forecast, generates trading recommendations 
    (buy/sell signals), calculates potential profit, and creates a forecast chart. 
    Use this tool when the user provides a stock ticker (like AAPL, MSFT, TSLA) and an investment amount.`,

  inputSchema: z.object({
    ticker: z
      .string()
      .describe(
        "Stock ticker symbol (e.g., AAPL, MSFT, GOOGL, TSLA). Must be a valid Yahoo Finance ticker."
      ),
    investmentAmount: z
      .number()
      .positive()
      .describe("Investment amount in USD for profit calculation"),
    userId: z
      .string()
      .describe("User ID for logging purposes (e.g., Telegram username)"),
  }),

  outputSchema: z.object({
    success: z.boolean(),
    error: z.string().optional(),
    ticker: z.string().optional(),
    currentPrice: z.number().optional(),
    forecastEndPrice: z.number().optional(),
    priceChangePercent: z.number().optional(),
    bestModel: z.string().optional(),
    bestMape: z.number().optional(),
    allModelMapes: z.record(z.string(), z.number()).optional(),
    buyRecommendations: z
      .array(
        z.object({
          day: z.number(),
          date: z.string(),
          price: z.number(),
        })
      )
      .optional(),
    sellRecommendations: z
      .array(
        z.object({
          day: z.number(),
          date: z.string(),
          price: z.number(),
        })
      )
      .optional(),
    profitAmount: z.number().optional(),
    profitPercent: z.number().optional(),
    chartPath: z.string().optional(),
    investmentAmount: z.number().optional(),
    forecastSummary: z.string().optional(),
  }),

  execute: async ({ context, mastra }) => {
    const logger = mastra?.getLogger();
    const { ticker, investmentAmount, userId } = context;

    logger?.info("📊 [StockAnalysisTool] Starting analysis", {
      ticker,
      investmentAmount,
      userId,
    });

    try {
      logger?.info("🐍 [StockAnalysisTool] Running Python ML script...");
      const output = await runPythonScript(ticker, investmentAmount, userId);

      logger?.info("📝 [StockAnalysisTool] Python output received, parsing...");
      const jsonStr = extractJsonFromOutput(output);
      const result = JSON.parse(jsonStr);

      if (result.error) {
        logger?.error("❌ [StockAnalysisTool] Analysis failed", {
          error: result.message,
        });
        return {
          success: false,
          error: result.message,
          ticker: ticker,
        };
      }

      const priceDirection =
        result.price_change_percent >= 0 ? "вырастет" : "упадет";
      const profitDirection = result.profit_analysis.profit >= 0 ? "+" : "";

      const forecastSummary = `
📈 **Прогноз для ${result.ticker}** (${result.best_model})

💰 **Текущая цена:** $${result.current_price.toFixed(2)}
🎯 **Прогноз через 30 дней:** $${result.forecast_end_price.toFixed(2)} (${result.price_change_percent >= 0 ? "+" : ""}${result.price_change_percent.toFixed(2)}%)

📊 **Сравнение моделей (MAPE - чем меньше, тем лучше):**
• Random Forest: ${result.all_model_mapes["Random Forest"].toFixed(2)}%
• Prophet: ${result.all_model_mapes["Prophet"].toFixed(2)}%
• LSTM: ${result.all_model_mapes["LSTM"].toFixed(2)}%

✅ **Лучшая модель:** ${result.best_model} (MAPE: ${result.best_mape.toFixed(2)}%)

🛒 **Дни для покупки (локальные минимумы):**
${result.trading_signals.buy_days.map((b: any) => `• День ${b.day} (${b.date}): $${b.price.toFixed(2)}`).join("\n")}

💵 **Дни для продажи (локальные максимумы):**
${result.trading_signals.sell_days.map((s: any) => `• День ${s.day} (${s.date}): $${s.price.toFixed(2)}`).join("\n")}

💼 **Инвестиция:** $${investmentAmount.toFixed(2)}
📈 **Потенциальная прибыль:** ${profitDirection}$${result.profit_analysis.profit.toFixed(2)} (${profitDirection}${result.profit_analysis.profit_percent.toFixed(2)}%)

⚠️ *Это учебный прогноз. Не является финансовой рекомендацией.*
      `.trim();

      logger?.info("✅ [StockAnalysisTool] Analysis completed successfully", {
        ticker: result.ticker,
        bestModel: result.best_model,
        priceChange: result.price_change_percent,
      });

      return {
        success: true,
        ticker: result.ticker,
        currentPrice: result.current_price,
        forecastEndPrice: result.forecast_end_price,
        priceChangePercent: result.price_change_percent,
        bestModel: result.best_model,
        bestMape: result.best_mape,
        allModelMapes: result.all_model_mapes,
        buyRecommendations: result.trading_signals.buy_days,
        sellRecommendations: result.trading_signals.sell_days,
        profitAmount: result.profit_analysis.profit,
        profitPercent: result.profit_analysis.profit_percent,
        chartPath: result.chart_path,
        investmentAmount: investmentAmount,
        forecastSummary: forecastSummary,
      };
    } catch (error) {
      const errorMessage =
        error instanceof Error ? error.message : String(error);
      logger?.error("❌ [StockAnalysisTool] Error during analysis", {
        error: errorMessage,
      });

      return {
        success: false,
        error: `Ошибка анализа: ${errorMessage}`,
        ticker: ticker,
      };
    }
  },
});
