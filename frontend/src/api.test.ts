import { afterEach, describe, expect, it, vi } from "vitest";
import { apiGet, apiPost } from "./api";

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("uses the proxied base path for GET requests", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ models: [] }) });
    vi.stubGlobal("fetch", fetchMock);
    await expect(apiGet("/v1/models")).resolves.toEqual({ models: [] });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/models",
      expect.objectContaining({ headers: expect.objectContaining({ "Content-Type": "application/json" }) }),
    );
  });

  it("serialises POST bodies", async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ answer: "ok" }) });
    vi.stubGlobal("fetch", fetchMock);
    await apiPost("/v1/ask", { question: "How many reviews?" });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/ask",
      expect.objectContaining({ method: "POST", body: '{"question":"How many reviews?"}' }),
    );
  });

  it("throws on an error response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: false, status: 503, statusText: "Service Unavailable" }),
    );
    await expect(apiGet("/v1/drift/latest")).rejects.toThrow("503");
  });
});
