import { useEffect, useState } from "react";
import { Activity, Database, Layers, Users } from "lucide-react";
import {
  BandPowerBarChart,
  EEGWaveformChart,
  ModelComparisonChart,
} from "../charts/EEGCharts";
import { NeuralBrain3D } from "../components/NeuralBrain3D";
import { api } from "../services/api";

export function DashboardPage({ onNavigate }: { onNavigate: (tab: any) => void }) {
  const [stats, setStats] = useState<any>(null);
  const [demoPreproc, setDemoPreproc] = useState<any>(null);
  const [demoFeatures, setDemoFeatures] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const s = await api.dashboardStats();
        if (!active) return;
        setStats(s);
        const samplesRes = await api.listSamples();
        const firstSample = samplesRes.samples?.[0]?.sample_id;
        if (firstSample) {
          const [pp, ft] = await Promise.all([
            api.preprocess({ sample_id: firstSample }),
            api.extractFeatures({ sample_id: firstSample }),
          ]);
          if (!active) return;
          setDemoPreproc(pp);
          setDemoFeatures(ft);
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="glass-card flex h-64 items-center justify-center rounded-2xl">
        <div className="flex items-center gap-3 text-cyan-300">
          <div className="h-5 w-5 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
          <span>Loading EEG Research Workbench…</span>
        </div>
      </div>
    );
  }

  const evalData = stats?.latest_evaluation;
  const selectedName = evalData?.selected_model;
  const selectedMetrics = selectedName ? evalData?.models?.[selectedName]?.metrics : null;
  const cm = selectedMetrics?.confusion_matrix || [];
  const classes = stats?.available_classes || ["CN", "AD"];

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="glass-card grid gap-6 rounded-2xl p-6 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
            B.Tech Capstone Research Platform · Leakage-Aware EEG Benchmark
          </span>
          <h2 className="mt-3 text-2xl font-bold tracking-tight text-white md:text-3xl">
            AI-Driven Early Detection of Alzheimer&apos;s Disease Using EEG Signals
          </h2>
          <p className="mt-2 max-w-2xl text-sm text-slate-300">
            Inspect resting-state scalp EEG signals, run 9-step MNE preprocessing, extract Welch spectral &amp; Hjorth
            biomarkers, benchmark ML &amp; PyTorch Deep Learning models with strict participant-level splits, and explain
            predictions with SHAP.
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <button
              onClick={() => onNavigate("predict")}
              className="rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110"
            >
              Run Interactive EEG Analysis
            </button>
            <button
              onClick={() => onNavigate("models")}
              className="rounded-xl border border-slate-600/70 bg-slate-900/60 px-4 py-2 text-sm font-semibold text-slate-200 transition hover:border-cyan-400/40"
            >
              Inspect ML &amp; CNN Benchmarks
            </button>
          </div>
        </div>
        <NeuralBrain3D className="h-48 w-full lg:h-full" />
      </div>

      {/* KPI Row */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          icon={Database}
          label="EEG Recordings Processed"
          value={String(stats?.total_recordings_processed ?? 0)}
          sub={`${stats?.dataset_recordings ?? 0} dataset · ${stats?.uploaded_recordings ?? 0} uploaded`}
        />
        <KpiCard
          icon={Users}
          label="Participants in Dataset"
          value={String(stats?.n_participants ?? 0)}
          sub={`Classes: ${classes.join(", ")}`}
        />
        <KpiCard
          icon={Activity}
          label="Model Training Status"
          value={stats?.model_training_status || "Pending"}
          sub={selectedName ? `Selected: ${selectedName}` : "Run training"}
        />
        <KpiCard
          icon={Layers}
          label="CV Balanced Accuracy"
          value={selectedMetrics ? `${(selectedMetrics.balanced_accuracy * 100).toFixed(1)}%` : "N/A"}
          sub={selectedMetrics?.roc_auc != null ? `ROC-AUC: ${selectedMetrics.roc_auc.toFixed(3)}` : "Measured CV"}
        />
      </div>

      {/* Interactive Signal & Band Power Preview */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-white">Sample EEG Waveform (O1 Channel)</h3>
              <p className="text-xs text-slate-400">
                Original vs. Preprocessed signal ({demoPreproc?.filename || "Demo sample"})
              </p>
            </div>
            <span className="rounded-md bg-cyan-500/15 px-2 py-0.5 text-[11px] font-medium text-cyan-300">
              DEMO SAMPLE
            </span>
          </div>
          {demoPreproc?.traces?.points ? (
            <EEGWaveformChart points={demoPreproc.traces.points} channel="O1" mode="both" />
          ) : (
            <p className="text-sm text-slate-400">Upload or generate a sample to preview waveform.</p>
          )}
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="text-base font-semibold text-white">Frequency Band Power Distribution</h3>
          <p className="mb-3 text-xs text-slate-400">Delta, Theta, Alpha, Beta &amp; Gamma relative power (%)</p>
          {demoFeatures?.band_powers ? (
            <BandPowerBarChart data={demoFeatures.band_powers} />
          ) : (
            <p className="text-sm text-slate-400">No feature summary yet.</p>
          )}
        </div>
      </div>

      {/* Model Comparison & Confusion Matrix */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="glass-card rounded-2xl p-5 lg:col-span-2">
          <h3 className="text-base font-semibold text-white">Participant-Level Model Comparison</h3>
          <p className="mb-3 text-xs text-slate-400">
            Dataset: {evalData?.dataset_version} · Split: {evalData?.split_strategy}
          </p>
          {evalData?.models ? (
            <ModelComparisonChart models={evalData.models} />
          ) : (
            <p className="text-sm text-slate-400">No evaluation metrics yet.</p>
          )}
        </div>

        <div className="glass-card rounded-2xl p-5">
          <h3 className="text-base font-semibold text-white">Confusion Matrix ({selectedName})</h3>
          <p className="mb-4 text-xs text-slate-400">Participant-level out-of-fold predictions</p>
          {cm.length > 0 ? (
            <div className="overflow-hidden rounded-xl border border-slate-700/70">
              <table className="w-full text-center text-sm">
                <thead className="bg-slate-900/80 text-xs text-slate-300">
                  <tr>
                    <th className="p-2.5 text-left">Actual \ Pred</th>
                    {classes.map((c: string) => (
                      <th key={c} className="p-2.5">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cm.map((row: number[], rIdx: number) => (
                    <tr key={rIdx} className="border-t border-slate-800">
                      <th className="bg-slate-900/50 p-2.5 text-left text-xs text-slate-300">{classes[rIdx]}</th>
                      {row.map((val: number, cIdx: number) => (
                        <td
                          key={cIdx}
                          className={`p-3 font-bold ${
                            rIdx === cIdx ? "bg-cyan-500/15 text-cyan-200" : "bg-rose-500/10 text-rose-200"
                          }`}
                        >
                          {val}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-slate-400">Run training to inspect confusion matrix.</p>
          )}
        </div>
      </div>

      {/* Recent Analysis History */}
      <div className="glass-card rounded-2xl p-5">
        <h3 className="mb-3 text-base font-semibold text-white">Recent Analysis History</h3>
        {stats?.recent_analysis_history?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-700/70 text-xs text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Recording</th>
                  <th className="py-2 pr-4">Source</th>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Experimental Class</th>
                  <th className="py-2 pr-4">Model Score</th>
                  <th className="py-2">Epochs</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {stats.recent_analysis_history.map((h: any) => (
                  <tr key={h.id}>
                    <td className="py-2.5 pr-4 font-medium text-slate-200">{h.recording_name}</td>
                    <td className="py-2.5 pr-4 text-slate-400">{h.source_type}</td>
                    <td className="py-2.5 pr-4 text-slate-300">{h.model_version}</td>
                    <td className="py-2.5 pr-4">
                      <span className="rounded-md bg-cyan-500/15 px-2 py-0.5 text-xs font-semibold text-cyan-300">
                        {h.predicted_class}
                      </span>
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-200">{h.model_score.toFixed(3)}</td>
                    <td className="py-2.5 text-slate-400">{h.n_epochs_used}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-sm text-slate-400">
            No individual analyses logged yet. Run a prediction on the AI Predict &amp; SHAP page.
          </p>
        )}
      </div>
    </div>
  );
}

function KpiCard({ icon: Icon, label, value, sub }: { icon: any; label: string; value: string; sub: string }) {
  return (
    <div className="glass-card rounded-2xl p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        <Icon className="h-4 w-4 text-cyan-400" />
      </div>
      <p className="mt-2 text-2xl font-bold text-white">{value}</p>
      <p className="mt-1 text-xs text-slate-400">{sub}</p>
    </div>
  );
}
