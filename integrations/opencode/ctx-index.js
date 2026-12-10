/**
 * ctx-index (OpenCode 2 server plugin): when a session finishes a turn, ask the agents-context
 * daemon to re-index OpenCode sessions so they become searchable through the `ctx` MCP server.
 *
 * Installed by copying into ~/.config/opencode/plugins/. The daemon debounces and coalesces
 * requests and runs a periodic sync anyway, so a missed or failed request only delays indexing.
 *
 * OpenCode 2 loads only the default export ({ id, setup }) and never emits v1's `session.idle`;
 * a finished turn ends in one of the session.execution.* events below, whatever its outcome.
 */
const DAEMON = process.env.CTX_EMBED_URL ?? "http://127.0.0.1:7997"

export const TURN_END_EVENTS = [
  "session.execution.succeeded",
  "session.execution.failed",
  "session.execution.interrupted",
]

/** A request function that posts at most one index request per `minGapMs`. */
export function indexer(fetchImpl, minGapMs = 5000) {
  let last = -Infinity
  return async () => {
    // A DEEP run ends many subagent turns within seconds; one request covers them all.
    const now = Date.now()
    if (now - last < minGapMs) return false
    last = now
    try {
      await (fetchImpl ?? fetch)(`${DAEMON}/index`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ source: "opencode" }),
        signal: AbortSignal.timeout(2000),
      })
      return true
    } catch {
      // Daemon down or restarting: never break the session over indexing.
      return false
    }
  }
}

export function createPlugin({ fetch: fetchImpl, minGapMs } = {}) {
  return {
    id: "ctx-index",
    setup(ctx) {
      const request = indexer(fetchImpl, minGapMs)
      const stop = new AbortController()
      // Not awaited: setup must return, the subscription lives until OpenCode disposes the plugin.
      const done = (async () => {
        try {
          for await (const _ of ctx.event.subscribe({ types: TURN_END_EVENTS, signal: stop.signal })) {
            void request()
          }
        } catch {
          // Subscription torn down (shutdown, reload): nothing to clean up.
        }
      })()
      return () => {
        stop.abort()
        return done
      }
    },
  }
}

export default createPlugin()
