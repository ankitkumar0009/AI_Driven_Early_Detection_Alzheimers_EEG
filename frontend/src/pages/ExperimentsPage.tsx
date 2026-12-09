import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { api, apiUrl } from "../services/api";

export function ExperimentsPage() {
  const [experiments, setExperiments] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.experiments()
      .then((res) => setExperiments(res.experiments || []))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-2xl p-5">
        <h2 className="text-lg font-bold text-white">Experiment History &amp; PDF Reports</h2>
        <p className="mt-1 text-xs text-slate-400">
          Compare logged participant-level training runs and export structured PDF reports for academic review.
        </p>
      </div>

      {loading ? (
        <div className="glass-card rounded-2xl p-6 text-sm text-slate-400">Loading experiment records…</div>
      ) : experiments.length === 0 ? (
        <div className="glass-card rounded-2xl p-6 text-sm text-slate-400">
          No experiments logged yet. Trigger training from the ML &amp; Deep Learning page.
        </div>
      ) : (
        <div className="space-y-4">
          {experiments.map((exp) => {
            const selMetrics = exp.models?.[exp.selected_model]?.metrics;
            return (
              <div key={exp.experiment_id} className="glass-card rounded-2xl p-5">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-sm font-bold text-cyan-300">{exp.experiment_id}</span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
                        {exp.dataset_name}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-slate-400">
                      Date: {new Date(exp.timestamp_utc).toLocaleString()} · Split: {exp.split_strategy} · Config Hash:{" "}
                      <code>{exp.preproc_config_hash}</code>
                    </p>
                  </div>

                  <a
                    href={apiUrl(`/api/experiments/${encodeURIComponent(exp.experiment_id)}/pdf`)}
                    className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:brightness-110"
                  >
                    <Download className="h-4 w-4" />
                    Export PDF Report
                  </a>
                </div>

                <div className="mt-4 grid gap-3 sm:grid-cols-4 text-xs">
                  <div className="glass-panel rounded-xl p-3">
                    <p className="text-slate-400">Selected Model</p>
                    <p className="mt-1 font-semibold text-white">{exp.selected_model}</p>
                  </div>
                  <div className="glass-panel rounded-xl p-3">
                    <p className="text-slate-400">Balanced Accuracy</p>
                    <p className="mt-1 font-bold text-cyan-200">
                      {selMetrics ? selMetrics.balanced_accuracy.toFixed(3) : "N/A"}
                    </p>
                  </div>
                  <div className="glass-panel rounded-xl p-3">
                    <p className="text-slate-400">F1-score</p>
                    <p className="mt-1 font-bold text-white">{selMetrics ? selMetrics.f1.toFixed(3) : "N/A"}</p>
                  </div>
                  <div className="glass-panel rounded-xl p-3">
                    <p className="text-slate-400">Models Benchmarked</p>
                    <p className="mt-1 font-bold text-white">{Object.keys(exp.models || {}).length}</p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
