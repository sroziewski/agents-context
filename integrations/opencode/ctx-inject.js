/**
 * ctx-inject (OpenCode 2 server plugin): before OpenCode turns a user prompt into a message,
 * ask the agents-context daemon for relevant past-session context and append it to the prompt.
 *
 * The daemon decides whether OpenCode injection is on (CTX_INJECT_OPENCODE / CTX_INJECT), so
 * this plugin never reads config itself. Installed by copying into ~/.config/opencode/plugins/.
 * Separate from ctx-index.js so either can be removed on its own.
 *
 * OpenCode 2 has no `chat.message` hook and no way to add a synthetic part to the user's
 * message; the `prompt` session hook can only rewrite the prompt. So the context goes into the
 * prompt text, inside the daemon's <past-sessions> block, which the ctx chunker strips before
 * indexing (strip_injected_context), so it is never re-indexed. Appended rather than prepended
 * so the person's own words stay first (OpenCode titles sessions from the first prompt).
 * `ctx.session.synthetic` was rejected: it queues a separate inbox item and can wake the
 * session, which is risky from inside the hook that is preparing the prompt.
 */
const DAEMON = process.env.CTX_EMBED_URL ?? "http://127.0.0.1:7997"

export function contextHook({ fetchImpl, cwd = "" } = {}) {
  return async (input) => {
    try {
      const prompt = input?.prompt
      if (!prompt || typeof prompt.text !== "string") return false
      const text = prompt.text.trim()
      if (!text || text.startsWith("/")) return false // slash commands and empty prompts: skip
      if (/<past-sessions>/i.test(text)) return false // already injected (re-sent prompt)

      const res = await (fetchImpl ?? fetch)(`${DAEMON}/context`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ prompt: text, cwd, session_id: input.sessionID ?? "", client: "opencode" }),
        signal: AbortSignal.timeout(3000),
      })
      if (!res.ok) return false
      const data = await res.json()
      if (typeof data?.context !== "string" || !data.context.trim()) return false

      prompt.text = `${prompt.text.trimEnd()}\n\n${data.context.trim()}`
      return true
    } catch {
      // A slow/absent daemon or an API shape change must never break the user's prompt.
      return false
    }
  }
}

export function createPlugin({ fetch: fetchImpl } = {}) {
  return {
    id: "ctx-inject",
    async setup(ctx) {
      // The plugin runs per location; its directory scopes the search to the project server-side.
      const cwd = typeof ctx.location?.directory === "string" ? ctx.location.directory : ""
      await ctx.session.hook("prompt", contextHook({ fetchImpl, cwd }))
    },
  }
}

export default createPlugin()
