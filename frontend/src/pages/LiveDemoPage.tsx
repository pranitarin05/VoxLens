import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { apiGet, apiPost, type ModelsResponse, type Prediction } from "../api";
import { ErrorState, Panel } from "../components";

export function LiveDemoPage() {
  const [text, setText] = useState("");
  const [model, setModel] = useState("");
  const models = useQuery({
    queryKey: ["models"],
    queryFn: () => apiGet<ModelsResponse>("/v1/models"),
  });
  const mutation = useMutation({
    mutationFn: () =>
      apiPost<Prediction>("/v1/predict", model ? { text, model } : { text }),
  });
  const result = mutation.data;

  return (
    <div className="space-y-5">
      <h2 className="text-2xl font-bold">Live demo</h2>
      <Panel title="Score one review">
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (text.trim()) mutation.mutate();
          }}
        >
          <textarea
            aria-label="Review text"
            rows={4}
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="Type a customer review…"
            className="w-full rounded border px-3 py-2"
          />
          <select
            aria-label="Model"
            value={model}
            onChange={(event) => setModel(event.target.value)}
            className="rounded border px-3 py-2"
          >
            <option value="">Production model</option>
            {(models.data?.models ?? []).map((item) => (
              <option key={item.name} value={item.name}>
                {item.name} ({item.version})
              </option>
            ))}
          </select>
          <button
            type="submit"
            disabled={mutation.isPending || !text.trim()}
            className="rounded bg-sky-600 px-4 py-2 text-white disabled:opacity-50"
          >
            {mutation.isPending ? "Scoring…" : "Score"}
          </button>
        </form>
        <ErrorState error={mutation.error} />
      </Panel>
      {result && (
        <Panel title={`Prediction (${result.model_name}, ${result.latency_ms.toFixed(1)} ms)`}>
          <p className="text-xl font-semibold">{result.label}</p>
          <ul className="mt-2 text-sm">
            {Object.entries(result.probabilities).map(([label, probability]) => (
              <li key={label}>
                {label}: {(probability * 100).toFixed(1)}%
              </li>
            ))}
          </ul>
          <p className="mt-3 text-sm">
            Aspects:{" "}
            {result.aspects.length
              ? result.aspects.map((item) => `${item.aspect} (${item.sentiment})`).join(", ")
              : "none detected"}
          </p>
        </Panel>
      )}
    </div>
  );
}
