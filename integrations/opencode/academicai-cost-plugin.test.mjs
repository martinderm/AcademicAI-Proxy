// Tests for the AcademicAI opencode cost plugin.
//
// Run with: node --test "integrations/opencode/*.test.mjs"
// (or `node --test` from the repository root; default discovery finds this file)
//
// NOTE: `node --test integrations/opencode/` is intentionally NOT documented:
// since Node 21 positional arguments to `--test` are treated as glob patterns,
// so the directory form fails. Pass a quoted glob instead.
//
// The tests never touch the network or the real environment: every external
// dependency (fetch, env, warn) is injected through `createConfigHook`.

import test from "node:test";
import assert from "node:assert/strict";

import {
  createConfigHook,
  AcademicAiCostPlugin,
} from "./academicai-cost-plugin.js";

const API_KEY = "super-secret-key-do-not-leak";
const BASE_URL = "http://127.0.0.1:11435";

/** Build a minimal opencode-like config for the `academicai` provider. */
function makeConfig(models) {
  return {
    provider: {
      academicai: {
        npm: "@ai-sdk/openai-compatible",
        models,
      },
    },
  };
}

/** Two configured models carrying the fields the hook must preserve. */
function configuredModels() {
  return {
    "gpt-4o": {
      name: "GPT-4o",
      tool_call: true,
      reasoning: false,
      limit: { context: 128000, output: 16384 },
    },
    "gemini-2.5-pro": {
      name: "Gemini 2.5 Pro",
      tool_call: true,
      reasoning: false,
      limit: { context: 128000, output: 65535 },
    },
  };
}

/** A well-formed payload as returned by GET /internal/opencode-models. */
function pricingPayload() {
  return {
    currency: "EUR",
    models: {
      "gpt-4o": { input: 1.4, output: 4.4 },
      "gemini-2.5-pro": {
        input: 1.4,
        output: 4.4,
        context_over_200k: { input: 2.8, output: 8.8 },
      },
      // Present in the payload but NOT configured in opencode: must be ignored.
      "some-other-model": { input: 99.0, output: 99.0 },
    },
  };
}

/** Minimal fetch Response double. */
function jsonResponse(body, { status = 200 } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
  };
}

/** Capture warn calls as a single array of formatted strings. */
function makeWarn() {
  const calls = [];
  const warn = (...args) => calls.push(args.map(String).join(" "));
  return { warn, calls };
}

async function runHook({ config, fetchImpl, env, warn, timeoutMs } = {}) {
  const hook = createConfigHook({
    fetchImpl,
    env: env ?? {
      ACADEMICAI_PROXY_API_KEY: API_KEY,
      ACADEMICAI_PROXY_BASE_URL: BASE_URL,
    },
    warn: warn ?? (() => {}),
    ...(timeoutMs !== undefined ? { timeoutMs } : {}),
  });
  await hook(config);
  return config;
}

test("injects input/output cost and context_over_200k when present", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => jsonResponse(pricingPayload()),
  });

  assert.deepEqual(config.provider.academicai.models["gpt-4o"].cost, {
    input: 1.4,
    output: 4.4,
  });
  assert.deepEqual(config.provider.academicai.models["gemini-2.5-pro"].cost, {
    input: 1.4,
    output: 4.4,
    context_over_200k: { input: 2.8, output: 8.8 },
  });
  assert.equal(calls.length, 0, "successful run must not warn");
});

test("does not add payload models that are not configured and skips unconfigured", async () => {
  const config = makeConfig(configuredModels());

  await runHook({
    config,
    fetchImpl: async () =>
      jsonResponse({
        models: {
          // No overlap with configured models at all.
          "not-configured": { input: 1, output: 2 },
        },
      }),
  });

  const models = config.provider.academicai.models;
  assert.deepEqual(Object.keys(models).sort(), ["gemini-2.5-pro", "gpt-4o"]);
  assert.equal(models["not-configured"], undefined);
  assert.equal(models["gpt-4o"].cost, undefined);
  assert.equal(models["gemini-2.5-pro"].cost, undefined);
});

test("preserves existing model fields when injecting cost", async () => {
  const config = makeConfig(configuredModels());

  await runHook({
    config,
    fetchImpl: async () => jsonResponse(pricingPayload()),
  });

  const gpt4o = config.provider.academicai.models["gpt-4o"];
  assert.equal(gpt4o.name, "GPT-4o");
  assert.deepEqual(gpt4o.limit, { context: 128000, output: 16384 });
  assert.equal(gpt4o.tool_call, true);
  assert.equal(gpt4o.reasoning, false);
});

test("401 response -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => jsonResponse({ detail: "Unauthorized" }, { status: 401 }),
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
  assert.match(calls[0], /401/);
});

test("500 response -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => jsonResponse({}, { status: 500 }),
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
  assert.match(calls[0], /500/);
});

test("fetch throwing -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => {
      throw new TypeError("fetch failed");
    },
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
});

test("fetch aborting (timeout) -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    timeoutMs: 5,
    fetchImpl: async () => {
      const err = new Error("The operation was aborted due to timeout");
      err.name = "TimeoutError";
      throw err;
    },
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
});

test("missing API key -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    env: { ACADEMICAI_PROXY_BASE_URL: BASE_URL },
    fetchImpl: async () => {
      throw new Error("fetch must not be called without an API key");
    },
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
});

test("malformed payload without models object -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => jsonResponse({ currency: "EUR" }),
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
});

test("warnings never contain the API key or Authorization header", async () => {
  const scenarios = [
    async () => jsonResponse({}, { status: 401 }),
    async () => {
      throw new TypeError("fetch failed");
    },
    async () => jsonResponse({ currency: "EUR" }),
    async () => jsonResponse({ models: "not-an-object" }),
    // An error whose message embeds the key must still be redacted.
    async () => {
      throw new TypeError(`fetch failed for key ${API_KEY}`);
    },
  ];

  for (const fetchImpl of scenarios) {
    const config = makeConfig(configuredModels());
    const { warn, calls } = makeWarn();
    await runHook({ config, warn, fetchImpl });
    assert.ok(calls.length >= 1, "scenario should warn");
    for (const message of calls) {
      assert.ok(
        !message.includes(API_KEY),
        `warning leaked the API key: ${message}`,
      );
      assert.ok(
        !/authorization/i.test(message),
        `warning leaked the Authorization header: ${message}`,
      );
    }
  }
});

test("provider absent in config -> silent no-op without warning", async () => {
  const config = { provider: { other: { models: {} } } };
  const { warn, calls } = makeWarn();
  let fetchCalled = false;

  await runHook({
    config,
    warn,
    fetchImpl: async () => {
      fetchCalled = true;
      return jsonResponse(pricingPayload());
    },
  });

  assert.equal(calls.length, 0);
  assert.equal(fetchCalled, false);
});

test("honours custom provider id and base URL env vars (trailing slash stripped)", async () => {
  const config = { provider: { custom: { models: { "gpt-4o": {} } } } };
  const seen = [];
  const fetchImpl = async (url, options) => {
    seen.push({ url, options });
    return jsonResponse({ models: { "gpt-4o": { input: 1, output: 2 } } });
  };

  await runHook({
    config,
    fetchImpl,
    env: {
      ACADEMICAI_OPENCODE_PROVIDER: "custom",
      ACADEMICAI_PROXY_BASE_URL: "http://example.test:11435/",
      ACADEMICAI_PROXY_API_KEY: API_KEY,
    },
  });

  assert.equal(seen.length, 1);
  assert.equal(seen[0].url, "http://example.test:11435/internal/opencode-models");
  assert.equal(seen[0].options.headers.Authorization, `Bearer ${API_KEY}`);
  assert.equal(seen[0].options.headers.Accept, "application/json");
  assert.ok(seen[0].options.signal, "a timeout AbortSignal is passed");
  assert.deepEqual(config.provider.custom.models["gpt-4o"].cost, {
    input: 1,
    output: 2,
  });
});

test("plugin entry exposes a config hook", async () => {
  const plugin = await AcademicAiCostPlugin({});
  assert.equal(typeof plugin.config, "function");
});

test("non-object config (null, 42) -> no throw, no mutation, no fetch", async () => {
  for (const value of [null, 42]) {
    const { warn, calls } = makeWarn();
    let fetchCalled = false;
    const hook = createConfigHook({
      warn,
      env: { ACADEMICAI_PROXY_API_KEY: API_KEY },
      fetchImpl: async () => {
        fetchCalled = true;
        return jsonResponse(pricingPayload());
      },
    });

    const result = await hook(value);

    assert.equal(result, value, "returns the config unchanged");
    assert.equal(fetchCalled, false, "must not fetch for a non-object config");
    assert.equal(calls.length, 0, "must not warn for a non-object config");
  }
});

test("provider null or models not an object -> silent no-op", async () => {
  const scenarios = [
    { provider: null },
    { provider: { academicai: { models: "not-an-object" } } },
    { provider: { academicai: {} } },
  ];

  for (const config of scenarios) {
    const { warn, calls } = makeWarn();
    let fetchCalled = false;
    const hook = createConfigHook({
      warn,
      env: { ACADEMICAI_PROXY_API_KEY: API_KEY },
      fetchImpl: async () => {
        fetchCalled = true;
        return jsonResponse(pricingPayload());
      },
    });

    await hook(config);

    assert.equal(fetchCalled, false, "must not fetch without configured models");
    assert.equal(calls.length, 0, "must stay silent (no warn)");
  }

  // The malformed models field must remain untouched.
  assert.equal(scenarios[1].provider.academicai.models, "not-an-object");
  assert.equal(scenarios[0].provider, null);
});

test("fetch resolving a null response -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({ config, warn, fetchImpl: async () => null });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
});

test("JSON payload null -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({ config, warn, fetchImpl: async () => jsonResponse(null) });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
  assert.match(calls[0], /models/i);
});

test("non-JSON body (json() rejects) -> no mutation and warn", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      async json() {
        throw new SyntaxError("Unexpected token < in JSON at position 0");
      },
    }),
  });

  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  assert.equal(calls.length, 1);
  assert.match(calls[0], /valid JSON/i);
});

test("numeric-string rates are skipped without throwing", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () =>
      jsonResponse({
        models: {
          // Numeric strings are not numbers and must be ignored for this model.
          "gpt-4o": { input: "1.4", output: "4.4" },
          "gemini-2.5-pro": { input: 1.4, output: 4.4 },
        },
      }),
  });

  const models = config.provider.academicai.models;
  assert.equal(models["gpt-4o"].cost, undefined);
  assert.deepEqual(models["gemini-2.5-pro"].cost, { input: 1.4, output: 4.4 });
  assert.equal(calls.length, 0);
});

test("context_over_200k with only input -> cost without the partial tier key", async () => {
  const config = makeConfig({ "gpt-4o": { name: "GPT-4o" } });

  await runHook({
    config,
    fetchImpl: async () =>
      jsonResponse({
        models: {
          "gpt-4o": {
            input: 1.4,
            output: 4.4,
            context_over_200k: { input: 2.8 },
          },
        },
      }),
  });

  const cost = config.provider.academicai.models["gpt-4o"].cost;
  assert.deepEqual(cost, { input: 1.4, output: 4.4 });
  assert.equal("context_over_200k" in cost, false);
});

test("a throwing warn sink never propagates (hook never throws)", async () => {
  const scenarios = [
    // Warn reached before the fetch (missing API key).
    { env: { ACADEMICAI_PROXY_BASE_URL: BASE_URL }, fetchImpl: async () => jsonResponse({}) },
    // Warn reached after a non-2xx response.
    { env: { ACADEMICAI_PROXY_API_KEY: API_KEY }, fetchImpl: async () => jsonResponse({}, { status: 500 }) },
  ];

  for (const { env, fetchImpl } of scenarios) {
    const config = makeConfig(configuredModels());
    const hook = createConfigHook({
      env,
      fetchImpl,
      warn: () => {
        throw new Error("hostile warn sink");
      },
    });

    await assert.doesNotReject(() => hook(config));
    assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
  }
});

test("an error message containing the API key is redacted in warnings", async () => {
  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();

  await runHook({
    config,
    warn,
    fetchImpl: async () => {
      throw new Error(`connection to 127.0.0.1 using ${API_KEY} was refused`);
    },
  });

  assert.equal(calls.length, 1);
  assert.ok(
    !calls[0].includes(API_KEY),
    `warning leaked the API key: ${calls[0]}`,
  );
  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
});

test("a hostile throwable whose stringification throws never escapes the hook", async () => {
  // A non-Error value that throws from `Symbol.toPrimitive`/`toString`: if the
  // failure path rendered it without a guard, the throw would escape the outer
  // catch and break the documented "hook NEVER throws" invariant.
  const hostile = {
    [Symbol.toPrimitive]() {
      throw new Error("hostile toPrimitive");
    },
    toString() {
      throw new Error("hostile toString");
    },
  };

  // The `models` getter throws the hostile value before the fetch is reached.
  const config = {
    provider: {
      academicai: {
        get models() {
          throw hostile;
        },
      },
    },
  };
  const { warn, calls } = makeWarn();
  const hook = createConfigHook({
    env: { ACADEMICAI_PROXY_API_KEY: API_KEY },
    fetchImpl: async () => jsonResponse(pricingPayload()),
    warn,
  });

  await assert.doesNotReject(() => hook(config));
  assert.equal(calls.length, 1, "the hook degrades to a single warning");
  assert.ok(calls[0].length > 0);
});

test("a warning embedding the URL-encoded API key is redacted", async () => {
  // Some URL builders percent-encode credentials; the reversible encoded form
  // must be redacted too, not only the raw key.
  const key = "sk-a b/c+d=e";
  const encoded = encodeURIComponent(key);
  assert.notEqual(encoded, key, "the fixture key must actually encode");

  const config = makeConfig(configuredModels());
  const { warn, calls } = makeWarn();
  const hook = createConfigHook({
    env: { ACADEMICAI_PROXY_API_KEY: key },
    warn,
    fetchImpl: async () => {
      throw new TypeError(`request to https://user:${encoded}@host failed`);
    },
  });

  await hook(config);

  assert.equal(calls.length, 1);
  assert.ok(
    !calls[0].includes(encoded),
    `warning leaked the URL-encoded API key: ${calls[0]}`,
  );
  assert.ok(!calls[0].includes(key), `warning leaked the API key: ${calls[0]}`);
  assert.equal(config.provider.academicai.models["gpt-4o"].cost, undefined);
});
