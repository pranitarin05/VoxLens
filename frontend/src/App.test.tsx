import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { App } from "./App";

function mockFetch() {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockImplementation((url: string) => {
      const body = url.includes("sentiment-trend")
        ? { points: [] }
        : url.includes("top-aspects")
          ? { aspects: [] }
          : url.includes("model-comparison")
            ? { rows: [], path: "results/model_comparison.csv" }
            : url.includes("drift/latest")
              ? { report: null }
              : url.includes("/v1/models")
                ? { models: [], production: "distilbert" }
                : {};
      return Promise.resolve({ ok: true, status: 200, json: async () => body });
    }),
  );
}

function renderApp() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <App />
    </QueryClientProvider>,
  );
}

describe("App navigation", () => {
  beforeEach(mockFetch);
  afterEach(() => vi.unstubAllGlobals());

  it("renders the overview and switches to the Ask page", () => {
    renderApp();
    expect(screen.getByRole("heading", { name: "Overview" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(screen.getByRole("heading", { name: "Ask VoxLens" })).toBeTruthy();
    expect(screen.getByLabelText("Question")).toBeTruthy();
  });

  it("opens model comparison and monitoring pages", () => {
    renderApp();
    fireEvent.click(screen.getByRole("button", { name: "Models" }));
    expect(screen.getByRole("heading", { name: "Model comparison" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Monitoring" }));
    expect(screen.getByRole("heading", { name: "Latest drift report" })).toBeTruthy();
  });
});
