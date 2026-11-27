export function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
      <h2 className="mb-3 text-lg font-semibold">{title}</h2>
      {children}
    </section>
  );
}

export function ErrorState({ error }: { error: Error | null }) {
  if (!error) return null;
  return <p role="alert" className="rounded bg-red-50 p-3 text-red-700">{error.message}</p>;
}

export function Loading({ pending }: { pending: boolean }) {
  return pending ? <p className="text-slate-500">Loading…</p> : null;
}
