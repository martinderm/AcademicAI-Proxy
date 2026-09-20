// AcademicAI opencode cost plugin.
//
// opencode does not know the per-token cost of the `academicai` provider's
// models, so the session `$ Spent` counter stays at zero. This plugin fetches
// the proxy's model pricing at startup and injects the `cost` field into every
// configured model so opencode can compute spend.
//
// Contract:
//   - The hook is created by `createConfigHook()` with all external
//     dependencies (fetch, env, warn, timeout) injectable for testing.
//   - The hook NEVER throws and never breaks opencode startup: every failure
//     path degrades to a warning and leaves the config unchanged.
//   - The API key is only ever sent in the Authorization header; it is never
//     logged and never included in warning messages.
//
// Runtime: Node 22+ built-ins only, no dependencies.

const DEFAULT_PROVIDER_ID = "academicai";
const DEFAULT_BASE_URL = "http://127.0.0.1:11435";
const DEFAULT_TIMEOUT_MS = 5000;
const WARN_PREFIX = "[academicai-cost]";

/**
 * Render an error for a warning without risking any secret leakage.
 *
 * Fail-safe by contract: rendering a hostile throwable (e.g. one whose
 * `toString`/`Symbol.toPrimitive` throws) must never propagate, so the hook's
 * "NEVER throws" guarantee holds. Any occurrence of the API key — both raw and
 * URL-encoded — is redacted as defense in depth, independent of whether the
 * upstream error message happened to embed it.
 *
 * @param {unknown} error
 * @param {string} [secret] API key to strip from the rendered message.
 * @returns {string}
 */
function describeError(error, secret) {
  try {
    const message =
      error instanceof Error ? `${error.name}: ${error.message}` : String(error);

    if (typeof secret === "string" && secret.length > 0) {
      const raw = message.split(secret).join("[redacted]");
      return raw.split(encodeURIComponent(secret)).join("[redacted]");
    }
    return message;
  } catch {
    return "[unrenderable error]";
  }
}

/**
 * True for a plain (non-array, non-null) object.
 *
 * @param {unknown} value
 * @returns {boolean}
 */
function isPlainObject(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Build the opencode `config` hook that injects AcademicAI model costs.
 *
 * @param {object} [deps]
 * @param {typeof fetch} [deps.fetchImpl] Fetch implementation (defaults to global fetch).
 * @param {NodeJS.ProcessEnv} [deps.env] Environment lookup (defaults to process.env).
 * @param {(...args: unknown[]) => void} [deps.warn] Warning sink (defaults to console.warn).
 * @param {number} [deps.timeoutMs] Request timeout in milliseconds.
 * @returns {(config: object) => Promise<object>} An opencode config hook.
 */
export function createConfigHook({
  fetchImpl = fetch,
  env = process.env,
  warn = console.warn,
  timeoutMs = DEFAULT_TIMEOUT_MS,
} = {}) {
  // A hostile or buggy warning sink must never break the "hook never throws"
  // contract, so every warning is emitted through this guarded wrapper.
  const safeWarn = (message) => {
    try {
      warn(message);
    } catch {
      // Warnings are best-effort; swallowing a sink failure is intentional.
    }
  };

  return async function academicAiCostConfigHook(config) {
    let apiKey;
    try {
      const providerId = env.ACADEMICAI_OPENCODE_PROVIDER || DEFAULT_PROVIDER_ID;
      const provider = config && isPlainObject(config.provider)
        ? config.provider[providerId]
        : undefined;

      // Provider not configured in opencode: this plugin is a silent no-op.
      if (!isPlainObject(provider)) {
        return config;
      }

      const models = provider.models;
      if (!isPlainObject(models)) {
        return config;
      }

      apiKey = env.ACADEMICAI_PROXY_API_KEY;
      if (!apiKey) {
        safeWarn(
          `${WARN_PREFIX} ACADEMICAI_PROXY_API_KEY is not set; skipping cost injection.`,
        );
        return config;
      }

      const baseUrl = (env.ACADEMICAI_PROXY_BASE_URL || DEFAULT_BASE_URL).replace(
        /\/+$/,
        "",
      );
      const url = `${baseUrl}/internal/opencode-models`;

      let response;
      try {
        response = await fetchImpl(url, {
          method: "GET",
          headers: {
            Authorization: `Bearer ${apiKey}`,
            Accept: "application/json",
          },
          signal: AbortSignal.timeout(timeoutMs),
        });
      } catch (error) {
        safeWarn(
          `${WARN_PREFIX} Failed to fetch model pricing from ${url}: ${describeError(error, apiKey)}`,
        );
        return config;
      }

      if (!response || response.ok !== true) {
        const status =
          response && typeof response.status === "number"
            ? response.status
            : "unknown";
        safeWarn(
          `${WARN_PREFIX} Pricing request to ${url} failed with status ${status}.`,
        );
        return config;
      }

      let payload;
      try {
        payload = await response.json();
      } catch (error) {
        safeWarn(
          `${WARN_PREFIX} Pricing response from ${url} was not valid JSON: ${describeError(error, apiKey)}`,
        );
        return config;
      }

      const payloadModels = isPlainObject(payload) ? payload.models : undefined;
      if (!isPlainObject(payloadModels)) {
        safeWarn(
          `${WARN_PREFIX} Pricing response from ${url} is missing a "models" object.`,
        );
        return config;
      }

      for (const [modelId, modelConfig] of Object.entries(models)) {
        const entry = payloadModels[modelId];
        if (!isPlainObject(entry) || !isPlainObject(modelConfig)) {
          continue;
        }
        if (typeof entry.input !== "number" || typeof entry.output !== "number") {
          continue;
        }

        const cost = { input: entry.input, output: entry.output };
        if (isPlainObject(entry.context_over_200k)) {
          const tier = entry.context_over_200k;
          if (typeof tier.input === "number" && typeof tier.output === "number") {
            cost.context_over_200k = { input: tier.input, output: tier.output };
          }
        }

        modelConfig.cost = cost;
      }

      return config;
    } catch (error) {
      // Defensive guard: the hook must never break opencode startup.
      safeWarn(
        `${WARN_PREFIX} Unexpected error while injecting costs: ${describeError(error, apiKey)}`,
      );
      return config;
    }
  };
}

/**
 * opencode plugin entry point.
 *
 * opencode calls this with its plugin context and expects an object of hooks.
 * The real fetch/env/warn are used by default.
 *
 * @param {object} [context]
 * @returns {Promise<{ config: (config: object) => Promise<object> }>}
 */
export const AcademicAiCostPlugin = async ({ client } = {}) => ({
  config: createConfigHook(),
});
