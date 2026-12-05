import { readFileSync, writeFileSync } from "node:fs";
import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** Declare the task's inert functions and stop after the first tool-call response. */
export default function (pi: ExtensionAPI) {
  const definitions = JSON.parse(readFileSync(process.env.LLMBENCH_PI_TOOLS_FILE!, "utf8"));
  pi.on("before_agent_start", () => {
    const expected = definitions.map((definition: any) => definition.function.name).sort();
    const active = pi.getActiveTools().slice().sort();
    if (JSON.stringify(active) === JSON.stringify(expected)) {
      writeFileSync(process.env.LLMBENCH_PI_READY_FILE!, "ready");
    }
    return { systemPrompt: process.env.LLMBENCH_PI_SYSTEM! };
  });
  pi.on("message_end", (event, ctx) => {
    if (event.message.role === "assistant" &&
        event.message.content.some((block) => block.type === "toolCall")) ctx.abort();
  });
  for (const definition of definitions) {
    const fn = definition.function;
    pi.registerTool({
      name: fn.name,
      label: fn.name,
      description: fn.description,
      parameters: Type.Unsafe(fn.parameters),
      async execute() {
        return { content: [{ type: "text", text: "Benchmark tool; not executed." }],
                 details: {}, terminate: true };
      },
    });
  }
}
