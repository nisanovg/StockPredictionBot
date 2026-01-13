/**
 * Telegram Trigger - Webhook-based Workflow Triggering
 *
 * This module provides Telegram bot event handling for Mastra workflows.
 * When Telegram messages are received, this trigger starts your workflow.
 *
 * PATTERN:
 * 1. Import registerTelegramTrigger and your workflow
 * 2. Call registerTelegramTrigger with a triggerType and handler
 * 3. Spread the result into the apiRoutes array in src/mastra/index.ts
 *
 * USAGE in src/mastra/index.ts:
 *
 * ```typescript
 * import { registerTelegramTrigger } from "../triggers/telegramTriggers";
 * import { telegramBotWorkflow } from "./workflows/telegramBotWorkflow";
 * import { inngest } from "./inngest";
 *
 * // In the apiRoutes array:
 * ...registerTelegramTrigger({
 *   triggerType: "telegram/message",
 *   handler: async (mastra, triggerInfo) => {
 *     const run = await telegramBotWorkflow.createRunAsync();
 *     return await inngest.send({
 *       name: `workflow.${telegramBotWorkflow.id}`,
 *       data: {
 *         runId: run?.runId,
 *         inputData: {},
 *       },
 *     });
 *   }
 * })
 * ```
 */

import type { ContentfulStatusCode } from "hono/utils/http-status";

import { registerApiRoute } from "../mastra/inngest";
import { registerApiRoute as originalRegisterApiRoute } from "@mastra/core/server";
import { Mastra } from "@mastra/core";

const TELEGRAM_BOT_TOKEN = process.env.TELEGRAM_BOT_TOKEN;

if (!TELEGRAM_BOT_TOKEN) {
  console.warn(
    "Trying to initialize Telegram triggers without TELEGRAM_BOT_TOKEN. Can you confirm that the Telegram integration is configured correctly?",
  );
}

export function registerTelegramWebhookSetup() {
  return [
    originalRegisterApiRoute("/telegram/register-webhook", {
      method: "GET",
      handler: async (c) => {
        const mastra = c.get("mastra");
        const logger = mastra.getLogger();
        
        if (!TELEGRAM_BOT_TOKEN) {
          return c.json({ error: "TELEGRAM_BOT_TOKEN not configured" }, 500);
        }
        
        let webhookUrl: string;
        
        if (process.env.REPLIT_DOMAINS) {
          const domain = process.env.REPLIT_DOMAINS.split(",")[0];
          webhookUrl = `https://${domain}/api/webhooks/telegram/action`;
        } else {
          const host = c.req.header("host");
          const protocol = c.req.header("x-forwarded-proto") || "https";
          webhookUrl = `${protocol}://${host}/api/webhooks/telegram/action`;
        }
        
        logger?.info("🔗 [Telegram] Registering webhook", { webhookUrl });
        
        try {
          const response = await fetch(
            `https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/setWebhook`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ url: webhookUrl }),
            }
          );
          
          const result = await response.json();
          logger?.info("✅ [Telegram] Webhook registration result", result);
          
          if (result.ok) {
            return c.json({ 
              success: true, 
              message: "Webhook registered successfully!",
              webhookUrl,
              telegramResponse: result 
            });
          } else {
            return c.json({ 
              success: false, 
              error: result.description,
              telegramResponse: result 
            }, 400);
          }
        } catch (error) {
          logger?.error("❌ [Telegram] Webhook registration failed", error);
          return c.json({ error: String(error) }, 500);
        }
      },
    }),
    originalRegisterApiRoute("/telegram/webhook-info", {
      method: "GET",
      handler: async (c) => {
        if (!TELEGRAM_BOT_TOKEN) {
          return c.json({ error: "TELEGRAM_BOT_TOKEN not configured" }, 500);
        }
        
        try {
          const response = await fetch(
            `https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/getWebhookInfo`
          );
          const result = await response.json();
          return c.json(result);
        } catch (error) {
          return c.json({ error: String(error) }, 500);
        }
      },
    }),
  ];
}

export type TriggerInfoTelegramOnNewMessage = {
  type: "telegram/message";
  params: {
    userName: string;
    message: string;
  };
  payload: any;
};

export function registerTelegramTrigger({
  triggerType,
  handler,
}: {
  triggerType: string;
  handler: (
    mastra: Mastra,
    triggerInfo: TriggerInfoTelegramOnNewMessage,
  ) => Promise<void>;
}) {
  return [
    registerApiRoute("/webhooks/telegram/action", {
      method: "POST",
      handler: async (c) => {
        const mastra = c.get("mastra");
        const logger = mastra.getLogger();
        try {
          const payload = await c.req.json();

          logger?.info("📝 [Telegram] payload", payload);

          await handler(mastra, {
            type: triggerType,
            params: {
              userName: payload.message.from.username,
              message: payload.message.text,
            },
            payload,
          } as TriggerInfoTelegramOnNewMessage);

          return c.text("OK", 200);
        } catch (error) {
          logger?.error("Error handling Telegram webhook:", error);
          return c.text("Internal Server Error", 500);
        }
      },
    }),
  ];
}
