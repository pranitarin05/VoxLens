import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiGet, type TopAspectsResponse } from "../api";
import { ErrorState, Loading, Panel } from "../components";

export function AspectsPage() {
  const [category, setCategory] = useState("");
  const [sentiment, setSentiment] = useState("");
  const query = new URLSearchParams({ limit: "10" });
  if (category) query.set("category", category);
  if (sentiment) query.set("sentiment", sentiment);
  const { data, isPending, error } = useQuery({
    queryKey: ["aspects", category, sentiment],
    queryFn: () => apiGet<TopAspectsResponse>(`/v1/stats/top-aspects?${query.toString()}`),
  });
  const aspects = data?.aspects ?? [];

  return (
    <div className="space-y-5">
      <h2 className="text-2xl font-bold">Aspect explorer</h2>
      <Panel title="Filters">
        <div className="flex flex-wrap gap-3">
          <input
            aria-label="Category"
            placeholder="Category (e.g. All_Beauty)"
            value={category}
            onChange={(event) => setCategory(event.target.value)}
            className="rounded border px-3 py-2"
          />
          <select
            aria-label="Sentiment"
            value={sentiment}
            onChange={(event) => setSentiment(event.target.value)}
            className="rounded border px-3 py-2"
          >
            <option value="">All sentiments</option>
            <option value="negative">Negative</option>
            <option value="neutral">Neutral</option>
            <option value="positive">Positive</option>
          </select>
        </div>
      </Panel>
      <Panel title="Top aspects">
        <Loading pending={isPending} />
        <ErrorState error={error} />
        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={aspects} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" />
              <YAxis type="category" dataKey="aspect" width={120} />
              <Tooltip />
              <Bar dataKey="count" fill="#6366f1" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>
    </div>
  );
}
