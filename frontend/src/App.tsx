import { useState } from "react";
import { OverviewPage } from "./pages/OverviewPage";
import { AspectsPage } from "./pages/AspectsPage";
import { AskPage } from "./pages/AskPage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { MonitoringPage } from "./pages/MonitoringPage";
import { LiveDemoPage } from "./pages/LiveDemoPage";

const pages = [
  { id: "overview", label: "Overview", component: OverviewPage },
  { id: "aspects", label: "Aspects", component: AspectsPage },
  { id: "ask", label: "Ask", component: AskPage },
  { id: "comparison", label: "Models", component: ComparisonPage },
  { id: "monitoring", label: "Monitoring", component: MonitoringPage },
  { id: "demo", label: "Live demo", component: LiveDemoPage },
];

function initialPage(): string {
  const hash = window.location.hash.replace("#/", "");
  return pages.some((page) => page.id === hash) ? hash : "overview";
}

export function App() {
  const [active, setActive] = useState(initialPage);
  const page = pages.find((item) => item.id === active) ?? pages[0];
  const Page = page.component;

  return (
    <div className="min-h-screen">
      <header className="bg-slate-900 text-white shadow">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-4 px-4 py-3">
          <h1 className="text-xl font-bold tracking-tight">VoxLens</h1>
          <nav aria-label="Main navigation" className="flex flex-wrap gap-2">
            {pages.map((item) => (
              <button
                key={item.id}
                type="button"
                aria-current={active === item.id ? "page" : undefined}
                onClick={() => {
                  setActive(item.id);
                  window.location.hash = `/${item.id}`;
                }}
                className={`rounded px-3 py-1 text-sm ${
                  active === item.id ? "bg-sky-500 text-white" : "bg-slate-700 hover:bg-slate-600"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">
        <Page />
      </main>
    </div>
  );
}
