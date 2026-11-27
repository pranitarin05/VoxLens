-- PRD 12: a drift report is one event per (window_start, window_end).
CREATE UNIQUE INDEX IF NOT EXISTS idx_drift_reports_window
  ON drift_reports (window_start, window_end);
