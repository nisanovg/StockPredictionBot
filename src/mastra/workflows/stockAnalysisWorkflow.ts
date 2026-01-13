import { createStep, createWorkflow } from "../inngest";
import { z } from "zod";
import { stockAnalysisAgent } from "../agents/stockAnalysisAgent";
import * as fs from "fs";

const processWithAgentStep = createStep({
  id: "process-with-agent",
  description:
    "Processes the user message using the Stock Analysis Agent to generate forecast and recommendations",

  inputSchema: z.object({
    message: z.string().describe("User message from Telegram"),
    chatId: z.string().describe("Telegram chat ID for response"),
    userId: z.string().describe("Telegram user ID or username"),
    threadId: z.string().optional().describe("Memory thread ID for conversation context"),
  }),

  outputSchema: z.object({
    agentResponse: z.string(),
    chartPath: z.string().optional(),
    chatId: z.string(),
  }),

  execute: async ({ inputData, mastra }) => {
    const logger = mastra?.getLogger();
    logger?.info("🚀 [Step 1] Processing message with Stock Analysis Agent", {
      message: inputData.message,
      userId: inputData.userId,
    });

    const response = await stockAnalysisAgent.generateLegacy(
      [{ role: "user", content: inputData.message }],
      {
        resourceId: inputData.userId,
        threadId: inputData.threadId,
        maxSteps: 5,
      }
    );

    let chartPath: string | undefined;
    if (response.toolResults && Array.isArray(response.toolResults)) {
      for (const result of response.toolResults) {
        if (result.result?.chartPath) {
          chartPath = result.result.chartPath;
          break;
        }
      }
    }

    logger?.info("✅ [Step 1] Agent response generated", {
      responseLength: response.text.length,
      hasChart: !!chartPath,
    });

    return {
      agentResponse: response.text,
      chartPath: chartPath,
      chatId: inputData.chatId,
    };
  },
});

const sendToTelegramStep = createStep({
  id: "send-to-telegram",
  description: "Sends the agent response and chart to Telegram",

  inputSchema: z.object({
    agentResponse: z.string(),
    chartPath: z.string().optional(),
    chatId: z.string(),
  }),

  outputSchema: z.object({
    success: z.boolean(),
    messageId: z.number().optional(),
    error: z.string().optional(),
  }),

  execute: async ({ inputData, mastra }) => {
    const logger = mastra?.getLogger();
    logger?.info("📤 [Step 2] Sending response to Telegram", {
      chatId: inputData.chatId,
      hasChart: !!inputData.chartPath,
    });

    const botToken = process.env.TELEGRAM_BOT_TOKEN;
    if (!botToken) {
      logger?.error("❌ [Step 2] TELEGRAM_BOT_TOKEN not configured");
      return {
        success: false,
        error: "Telegram bot token not configured",
      };
    }

    try {
      if (inputData.chartPath && fs.existsSync(inputData.chartPath)) {
        logger?.info("📊 [Step 2] Sending chart image...");

        const FormData = (await import("form-data")).default;
        const formData = new FormData();
        formData.append("chat_id", inputData.chatId);
        formData.append("photo", fs.createReadStream(inputData.chartPath));
        formData.append("caption", "📈 График прогноза цен акций");

        const photoResponse = await fetch(
          `https://api.telegram.org/bot${botToken}/sendPhoto`,
          {
            method: "POST",
            body: formData as any,
          }
        );

        if (!photoResponse.ok) {
          logger?.warn("⚠️ [Step 2] Failed to send chart, continuing with text only");
        } else {
          logger?.info("✅ [Step 2] Chart sent successfully");
        }
      }

      const response = await fetch(
        `https://api.telegram.org/bot${botToken}/sendMessage`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            chat_id: inputData.chatId,
            text: inputData.agentResponse,
            parse_mode: "Markdown",
          }),
        }
      );

      const result = await response.json();

      if (!response.ok || !result.ok) {
        const textResponse = await fetch(
          `https://api.telegram.org/bot${botToken}/sendMessage`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              chat_id: inputData.chatId,
              text: inputData.agentResponse.replace(/[*_`\[\]]/g, ""),
            }),
          }
        );
        const textResult = await textResponse.json();

        if (!textResponse.ok || !textResult.ok) {
          logger?.error("❌ [Step 2] Failed to send message to Telegram", {
            error: textResult,
          });
          return {
            success: false,
            error: `Telegram API error: ${JSON.stringify(textResult)}`,
          };
        }

        logger?.info("✅ [Step 2] Message sent (plain text fallback)");
        return {
          success: true,
          messageId: textResult.result?.message_id,
        };
      }

      logger?.info("✅ [Step 2] Message sent successfully to Telegram", {
        messageId: result.result?.message_id,
      });

      return {
        success: true,
        messageId: result.result?.message_id,
      };
    } catch (error) {
      const errorMessage =
        error instanceof Error ? error.message : String(error);
      logger?.error("❌ [Step 2] Error sending to Telegram", {
        error: errorMessage,
      });

      return {
        success: false,
        error: errorMessage,
      };
    }
  },
});

export const stockAnalysisWorkflow = createWorkflow({
  id: "stock-analysis-workflow",

  inputSchema: z.object({
    message: z.string().describe("User message from Telegram"),
    chatId: z.string().describe("Telegram chat ID"),
    userId: z.string().describe("Telegram user ID or username"),
    threadId: z.string().optional().describe("Memory thread ID"),
  }) as any,

  outputSchema: z.object({
    success: z.boolean(),
    messageId: z.number().optional(),
    error: z.string().optional(),
  }),
})
  .then(processWithAgentStep as any)
  .then(sendToTelegramStep as any)
  .commit();
