// node --test integrations/opencode/ctx-index.test.mjs
import { test } from "node:test"
import assert from "node:assert/strict"
import { createServer } from "node:http"

import plugin, { createPlugin, indexer, TURN_END_EVENTS } from "./ctx-index.js"

const recorder = () => {
  const calls = []
  const fetchImpl = async (url, init) => {
    calls.push({ url, init })
    return new Response(null, { status: 202 })
  }
  return { calls, fetchImpl }
}

/** A ctx whose event.subscribe yields the pushed events, honouring types and signal like OpenCode's. */
const fakeCtx = () => {
  const queue = []
  let wake
  let subscribed
  const ctx = {
    event: {
      subscribe(options) {
        subscribed = options
        return {
          async *[Symbol.asyncIterator]() {
            while (!options.signal?.aborted) {
              if (queue.length === 0) {
                await new Promise((r) => {
                  wake = r
                  options.signal?.addEventListener("abort", r, { once: true })
                })
                continue
              }
              const ev = queue.shift()
              if (!options.types || options.types.includes(ev.type)) yield ev
            }
          },
        }
      },
    },
  }
  const emit = async (type) => {
    queue.push({ type, data: { sessionID: "ses_1" } })
    wake?.()
    await new Promise((r) => setTimeout(r, 10))
  }
  return { ctx, emit, subscribed: () => subscribed }
}

test("default export is the v2 plugin definition the loader requires", () => {
  assert.equal(plugin.id, "ctx-index")
  assert.equal(typeof plugin.setup, "function")
})

test("a finished turn posts an opencode index request", async () => {
  const { calls, fetchImpl } = recorder()
  const { ctx, emit, subscribed } = fakeCtx()
  const dispose = createPlugin({ fetch: fetchImpl }).setup(ctx)
  assert.deepEqual(subscribed().types, TURN_END_EVENTS)
  await emit("session.execution.succeeded")
  await dispose()
  assert.equal(calls.length, 1)
  assert.match(calls[0].url, /\/index$/)
  assert.equal(calls[0].init.method, "POST")
  assert.deepEqual(JSON.parse(calls[0].init.body), { source: "opencode" })
})

test("failed and interrupted turns are indexed too", async () => {
  for (const type of ["session.execution.failed", "session.execution.interrupted"]) {
    const { calls, fetchImpl } = recorder()
    const { ctx, emit } = fakeCtx()
    const dispose = createPlugin({ fetch: fetchImpl }).setup(ctx)
    await emit(type)
    await dispose()
    assert.equal(calls.length, 1, type)
  }
})

test("turn ends within the gap send a single request", async () => {
  const { calls, fetchImpl } = recorder()
  const { ctx, emit } = fakeCtx()
  const dispose = createPlugin({ fetch: fetchImpl }).setup(ctx)
  await emit("session.execution.succeeded")
  await emit("session.execution.succeeded")
  await dispose()
  assert.equal(calls.length, 1)
})

test("a request is sent again once the gap has passed", async () => {
  const { calls, fetchImpl } = recorder()
  const request = indexer(fetchImpl, 20)
  assert.equal(await request(), true)
  assert.equal(await request(), false)
  await new Promise((r) => setTimeout(r, 30))
  assert.equal(await request(), true)
  assert.equal(calls.length, 2)
})

test("unrelated events are ignored", async () => {
  const { calls, fetchImpl } = recorder()
  const { ctx, emit } = fakeCtx()
  const dispose = createPlugin({ fetch: fetchImpl }).setup(ctx)
  await emit("session.idle")
  await emit("message.updated")
  await dispose()
  assert.equal(calls.length, 0)
})

test("dispose ends the subscription", async () => {
  const { calls, fetchImpl } = recorder()
  const { ctx, emit, subscribed } = fakeCtx()
  const dispose = createPlugin({ fetch: fetchImpl }).setup(ctx)
  await dispose()
  assert.equal(subscribed().signal.aborted, true)
  await emit("session.execution.succeeded")
  assert.equal(calls.length, 0)
})

test("a subscription that throws never escapes setup", async () => {
  const ctx = { event: { subscribe: () => ({ [Symbol.asyncIterator]: () => ({ next: () => Promise.reject(new Error("gone")) }) }) } }
  const dispose = createPlugin({ fetch: async () => new Response(null) }).setup(ctx)
  await dispose()
})

test("without an injected fetch the global fetch is used", async () => {
  const original = globalThis.fetch
  let used = false
  globalThis.fetch = async () => {
    used = true
    return new Response(null, { status: 202 })
  }
  try {
    assert.equal(await indexer()(), true)
    assert.equal(used, true)
  } finally {
    globalThis.fetch = original
  }
})

test("a daemon that is down never throws", async () => {
  const request = indexer(async () => {
    throw new TypeError("fetch failed")
  })
  assert.equal(await request(), false)
})

test("reaches a real HTTP endpoint", async () => {
  let body
  const server = createServer((req, res) => {
    let data = ""
    req.on("data", (c) => (data += c))
    req.on("end", () => {
      body = JSON.parse(data)
      res.writeHead(202).end()
    })
  })
  await new Promise((r) => server.listen(0, "127.0.0.1", r))
  const { port } = server.address()
  const request = indexer((url, init) => fetch(url.replace(/http:\/\/[^/]+/, `http://127.0.0.1:${port}`), init))
  assert.equal(await request(), true)
  server.close()
  assert.deepEqual(body, { source: "opencode" })
})
