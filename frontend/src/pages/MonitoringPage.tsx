import { useQuery } from "@tanstack/react-query";
import { apiGet, type DriftResponse } from "../api";
import { ErrorState, Loading, Panel } from "../components";

export function MonitoringPage() {
  const { data, isPending, error } = useQuery({
    queryKey: ["drift"],
    queryFn: () => apiGet<DriftResponse>("/v1/drift/latest"),
  });
  const report = data?.report;

  return (
    <div className="space-y-5">
      <h2 className="text-2xl font-bold">Monitoring</h2>
      <Panel title="Latest drift report">
        <Loading pending={isPending} />
        <ErrorState error={error} />
        {!isPending && !report && <p>No drift report yet. Run the voc_daily DAG.</p>}
        {report && (
          <div className="space-y-2">
            <p>
              Status:{" "}
              <strong className={report.drift_detected ? "text-red-600" : "text-green-700"}>
                {report.drift_detected ? "DRIFT DETECTED" : "no drift"}
              </strong>
            </p>
            <p className="text-sm text-slate-600">
              Window: {report.window_start} to {report.window_end}
            </p>
            <p className="text-sm text-slate-600">HTML report: {report.report_path}</p>
          </div>
        )}
      </Panel>
    </div>
  );
}
