import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiGet, type TrendResponse } from "../api";
import { ErrorState, Loading, Panel } from "../components";

export function OverviewPage() {
  const { data, isPending, error } = useQuery({
    queryKey: ["trend"],
    queryFn: () => apiGet<TrendResponse>("/v1/stats/sentiment-trend?granularity=month"),
  });
  const points = data?.points ?? [];
  const total = points.reduce((sum, point) => sum + point.count, 0);
  const byLabel = Object.entries(
    points.reduce<Record<string, number>>((counts, point) => {
      counts[point.label] = (counts[point.label] ?? 0) + point.count;
      return counts;
    }, {}),
  );
  const charts = Object.values(
    points.reduce<Record<string, Record<string, number | string>>>((buckets, point) => {
      const row = (buckets[point.bucket] ??= { bucket: point.bucket });
      row[point.label] = point.count;
      return buckets;
    }, {}),
  );

  return (
    <div className="space-y-5">
      <h2 className="text-2xl font-bold">Overview</h2>
      <div className="grid gap-4 sm:grid-cols-3">
        <Panel title="Reviews in window">
          <p className="text-3xl font-semibold">{total.toLocaleString()}</p>
        </Panel>
        <Panel title="Sentiment mix">
          <ul className="space-y-1">
            {byLabel.map(([label, count]) => (
              <li key={label}>
                {label}: <strong>{total ? Math.round((100 * count) / total) : 0}%</strong>
              </li>
            ))}
          </ul>
        </Panel>
        <Panel title="Source">
          <p className="text-sm text-slate-600">Ground-truth labels from PostgreSQL via /v1/stats.</p>
        </Panel>
      </div>
      <Panel title="Monthly sentiment trend">
        <Loading pending={isPending} />
        <ErrorState error={error} />
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={charts}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="negative" fill="#ef4444" />
              <Bar dataKey="neutral" fill="#94a3b8" />
              <Bar dataKey="positive" fill="#0ea5e9" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>
    </div>
  );
}
