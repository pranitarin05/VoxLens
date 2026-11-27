import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { apiPost, type AskResponse } from "../api";
import { ErrorState, Panel } from "../components";

export function AskPage() {
  const [question, setQuestion] = useState("");
  const [category, setCategory] = useState("");
  const mutation = useMutation({
    mutationFn: () =>
      apiPost<AskResponse>("/v1/ask", {
        question,
        filters: category ? { category } : {},
      }),
  });
  const answer: AskResponse | undefined = mutation.data;

  return (
    <div className="space-y-5">
      <h2 className="text-2xl font-bold">Ask VoxLens</h2>
      <Panel title="Question">
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (question.trim()) mutation.mutate();
          }}
        >
          <textarea
            aria-label="Question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="What do customers say about battery life?"
            rows={3}
            className="w-full rounded border px-3 py-2"
          />
          <input
            aria-label="Category filter"
            value={category}
            onChange={(event) => setCategory(event.target.value)}
            placeholder="Category filter (optional)"
            className="w-full rounded border px-3 py-2"
          />
          <button
            type="submit"
            disabled={mutation.isPending || !question.trim()}
            className="rounded bg-sky-600 px-4 py-2 text-white disabled:opacity-50"
          >
            {mutation.isPending ? "Answering…" : "Ask"}
          </button>
        </form>
        <ErrorState error={mutation.error} />
      </Panel>
      {answer && (
        <Panel title={`Answer (${answer.route})`}>
          <p className="text-lg">{answer.answer}</p>
          <p className="mt-2 text-sm text-slate-600">
            {answer.abstained ? "Abstained" : "Grounded"} · {answer.latency_ms.toFixed(0)} ms · $
            {answer.cost_usd.toFixed(5)}
            {answer.parse_failed ? " · parse failed" : ""}
          </p>
          <h3 className="mt-4 font-semibold">Sources</h3>
          <ol className="mt-2 space-y-2">
            {answer.sources.map((source, index) => (
              <li key={source.review_id} className="rounded bg-slate-50 p-2 text-sm">
                <strong>[{index + 1}]</strong> {source.review_id} · {source.label} · score{" "}
                {source.score.toFixed(3)}
                <p>{source.snippet}</p>
              </li>
            ))}
          </ol>
        </Panel>
      )}
    </div>
  );
}
