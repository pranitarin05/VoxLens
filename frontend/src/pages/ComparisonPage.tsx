import { useQuery } from "@tanstack/react-query";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { apiGet, type ComparisonResponse } from "../api";
import { ErrorState, Loading, Panel } from "../components";

export function ComparisonPage() {
  const { data, isPending, error } = useQuery({
    queryKey: ["comparison"],
    queryFn: () => apiGet<ComparisonResponse>("/v1/model-comparison?dataset=llm_test_1500"),
  });
  const rows = data?.rows ?? [];

  return (
    <div className="space-y-5">
      <h2 className="text-2xl font-bold">Model comparison</h2>
      <Panel title="Macro-F1 vs p95 latency (measured)">
        <Loading pending={isPending} />
        <ErrorState error={error} />
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart>
              <CartesianGrid />
              <XAxis type="number" dataKey="single_p95_ms" name="p95 ms" unit=" ms" />
              <YAxis type="number" dataKey="macro_f1" name="macro-F1" domain={[0, 1]} />
              <Tooltip />
              <Scatter data={rows} fill="#0ea5e9" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </Panel>
      <Panel title="Benchmark rows">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b">
              <th>Model</th>
              <th>Accuracy</th>
              <th>Macro-F1</th>
              <th>p95 ms</th>
              <th>Cost / 1k</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={`${row.model_name}-${row.dataset}`} className="border-b">
                <td>{row.model_name}</td>
                <td>{row.accuracy.toFixed(4)}</td>
                <td>{row.macro_f1.toFixed(4)}</td>
                <td>{row.single_p95_ms.toFixed(2)}</td>
                <td>${row.cost_per_1k_usd.toFixed(6)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}
