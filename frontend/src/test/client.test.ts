import { describe, expect, it } from "vitest";
import { ApiError, apiRequest, buildUrl } from "../api/client";
import { KEYS, mockFetch } from "./utils";

describe("api client", () => {
  it("sends the documented key headers", async () => {
    const fetch = mockFetch(() => ({ body: { total: 0, limit: 20, offset: 0, items: [] } }));
    await apiRequest(KEYS, "/predictions", { auth: "read", query: { limit: 20, decision: undefined } });
    const [url, init] = fetch.mock.calls[0];
    expect(String(url)).toBe("/api/predictions?limit=20");
    expect((init?.headers as Record<string, string>)["X-Trace-Read-Key"]).toBe("r-key");
  });

  it("fails early without a key", async () => {
    await expect(apiRequest({ ...KEYS, predictKey: "" }, "/predict", { auth: "predict" })).rejects.toThrow(/No predict key/);
  });

  it("turns 422 into a readable error with the validation detail", async () => {
    mockFetch(() => ({ status: 422, body: { detail: [{ loc: ["body", "records", 0, "age"], msg: "too big" }] } }));
    const error = await apiRequest<never>(KEYS, "/predict", { auth: "predict", method: "POST", body: {} }).catch((e: unknown) => e as ApiError);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(422);
    expect(error.message).toMatch(/validation/);
    expect(error.detail).toBe("records.0.age: too big");
    expect(error.requestId).toBe("req-test");
  });

  it.each([
    [401, /not authorised/i],
    [403, /forbidden/i],
    [429, /rate limit/i],
    [503, /unavailable/i],
  ])("maps HTTP %i", async (status, pattern) => {
    mockFetch(() => ({ status, body: { detail: "x" } }));
    await expect(apiRequest(KEYS, "/runs", { auth: "read" })).rejects.toThrow(pattern);
  });

  it("joins base URL and path", () => {
    expect(buildUrl("http://127.0.0.1:8000/", "/model/info")).toBe("http://127.0.0.1:8000/model/info");
  });
});
