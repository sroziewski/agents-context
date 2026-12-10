// node --test integrations/opencode/ctx-inject.test.mjs
import { test } from "node:test"
import assert from "node:assert/strict"
import { createServer } from "node:http"

import plugin, { createPlugin } from "./ctx-inject.js"

const CONTEXT = "<past-sessions>\ngist\n</past-sessions>"

/** A fetch that returns the given /context response and records requests. */
const recorder = (context) => {
  const calls = []
  const fetchImpl = async (url, init) => {
    calls.push({ url, init })
    return new Response(JSON.stringify({ context, sessions: [], threads: [] }), { status: 200, headers: { "content-type": "application/json" } })
  }
  return { calls, fetchImpl }
}

/** Sets the plugin up against a fake ctx and returns the registered `prompt` hook. */
const promptHook = async (fetchImpl, location = { directory: "D:/dev/helpdesk" }) => {
  const hooks = []
  const ctx = { location, session: { hook: async (name, fn) => hooks.push({ name, fn }) } }
  await createPlugin({ fetch: fetchImpl }).setup(ctx)
  assert.deepEqual(hooks.map((h) => h.name), ["prompt"])
  return hooks[0].fn
}

/** The payload OpenCode's SessionPrompt.prepare passes to the `prompt` hook. */
const payload = (text, sessionID = "ses_1") => ({
  sessionID,
  messageID: "msg_1",
  prompt: { text, files: undefined, agents: undefined, skills: undefined },
  metadata: undefined,
  delivery: "steer",
})

test("default export is the v2 plugin definition the loader requires", () => {
  assert.equal(plugin.id, "ctx-inject")
  assert.equal(typeof plugin.setup, "function")
})

test("appends the context block after the user's own text", async () => {
  const { calls, fetchImpl } = recorder(CONTEXT)
  const hook = await promptHook(fetchImpl)
  const input = payload("how did we restore the prod database")
  assert.equal(await hook(input), true)

  assert.equal(input.prompt.text, `how did we restore the prod database\n\n${CONTEXT}`)
  assert.equal(calls.length, 1)
  assert.match(calls[0].url, /\/context$/)
  assert.deepEqual(JSON.parse(calls[0].init.body), {
    prompt: "how did we restore the prod database",
    cwd: "D:/dev/helpdesk",
    session_id: "ses_1",
    client: "opencode",
  })
})

test("leaves the rest of the payload untouched", async () => {
  const { fetchImpl } = recorder(CONTEXT)
  const hook = await promptHook(fetchImpl)
  const files = [{ uri: "file:///x.rs" }]
  const input = { ...payload("explain this file"), prompt: { text: "explain this file", files, agents: [], skills: [] } }
  await hook(input)
  assert.equal(input.prompt.files, files)
  assert.equal(input.delivery, "steer")
  assert.equal(input.sessionID, "ses_1")
})

test("adds nothing for an empty or whitespace context", async () => {
  for (const context of ["", "   \n", null]) {
    const { fetchImpl } = recorder(context)
    const hook = await promptHook(fetchImpl)
    const input = payload("some question here")
    assert.equal(await hook(input), false)
    assert.equal(input.prompt.text, "some question here")
  }
})

test("skips slash commands, empty prompts and prompts that already carry a block", async () => {
  const { calls, fetchImpl } = recorder(CONTEXT)
  const hook = await promptHook(fetchImpl)
  for (const text of ["/compact keep notes", "   ", "", `question\n\n${CONTEXT}`]) {
    const input = payload(text)
    assert.equal(await hook(input), false)
    assert.equal(input.prompt.text, text)
  }
  assert.equal(calls.length, 0, "no /context call for these prompts")
})

test("a payload without a prompt text is ignored", async () => {
  const { calls, fetchImpl } = recorder(CONTEXT)
  const hook = await promptHook(fetchImpl)
  for (const input of [undefined, {}, { prompt: {} }, { prompt: { text: 42 } }]) assert.equal(await hook(input), false)
  assert.equal(calls.length, 0)
})

test("without a location the search is sent with an empty cwd", async () => {
  const { calls, fetchImpl } = recorder("")
  const hook = await promptHook(fetchImpl, null)
  const { sessionID: _, ...withoutSession } = payload("a question")
  await hook(withoutSession)
  const body = JSON.parse(calls[0].init.body)
  assert.equal(body.cwd, "")
  assert.equal(body.session_id, "")
})

test("never throws when the daemon is down or the response is bad", async () => {
  const down = await promptHook(async () => {
    throw new TypeError("fetch failed")
  })
  const a = payload("a real question")
  assert.equal(await down(a), false)
  assert.equal(a.prompt.text, "a real question")

  const bad = await promptHook(async () => new Response("not json", { status: 200 }))
  const b = payload("another question")
  assert.equal(await bad(b), false)
  assert.equal(b.prompt.text, "another question")
})

test("a non-ok status is ignored", async () => {
  const hook = await promptHook(async () => new Response(JSON.stringify({ context: CONTEXT }), { status: 503 }))
  const input = payload("a real question")
  assert.equal(await hook(input), false)
  assert.equal(input.prompt.text, "a real question")
})

test("reaches a real HTTP endpoint and attaches its context", async () => {
  let body
  const server = createServer((req, res) => {
    let data = ""
    req.on("data", (c) => (data += c))
    req.on("end", () => {
      body = JSON.parse(data)
      res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ context: "<past-sessions>real</past-sessions>" }))
    })
  })
  await new Promise((r) => server.listen(0, "127.0.0.1", r))
  const { port } = server.address()
  const hook = await promptHook((url, init) => fetch(url.replace(/http:\/\/[^/]+/, `http://127.0.0.1:${port}`), init), { directory: "D:/dev/x" })
  const input = payload("real question", "ses_9")
  await hook(input)
  server.close()
  assert.equal(body.client, "opencode")
  assert.equal(body.cwd, "D:/dev/x")
  assert.equal(input.prompt.text, "real question\n\n<past-sessions>real</past-sessions>")
})
