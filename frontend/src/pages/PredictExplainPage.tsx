import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Sparkles } from "lucide-react";
import { BandPowerBarChart, ShapImportanceChart } from "../charts/EEGCharts";
import { api } from "../services/api";

const WORKFLOW_STEPS = [
  "Select / Upload EEG",
  "Validate Metadata",
  "Preprocess Signal",
  "Extract Features",
  "Run Selected Model",
  "Experimental Output",
  "SHAP Explainability",
];

export function PredictExplainPage({
  selectedSource,
  onSelectSource,
}: {
  selectedSource: { recording_id?: string; sample_id?: string; label: string };
  onSelectSource: (src: { recording_id?: string; sample_id?: string; label: string }) => void;
}) {
  const [samples, setSamples] = useState<any[]>([]);
  const [models, setModels] = useState<string[]>(["auto"]);
  const [modelName, setModelName] = useState("auto");
  const [activeStep, setActiveStep] = useState(0);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);

  useEffect(() => {
    api.listSamples().then((r) => setSamples(r.samples || [])).catch(() => {});
    api.health().then((h) => {
      if (h.available_models?.length) setModels(["auto", ...h.available_models]);
    }).catch(() => {});
    api.getSettings().then((s) => {
      if (s.active_model_name) setModelName(s.active_model_name);
    }).catch(() => {});
  }, []);

  const runPipeline = async () => {
    setError("");
    setRunning(true);
    setActiveStep(2);
    try {
      const payload = {
        ...(selectedSource.recording_id
          ? { recording_id: selectedSource.recording_id }
          : { sample_id: selectedSource.sample_id || "demo_sample_ad_01.edf" }),
        model_name: modelName,
      };
      setActiveStep(4);
      const res = await api.predict(payload);
      setActiveStep(7);
      setResult(res);
    } catch (err: any) {
      setError(err.message || "Prediction pipeline failed.");
      setActiveStep(1);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* 7-Step Progress Strip */}
      <div className="glass-card rounded-2xl p-5">
        <h2 className="text-lg font-bold text-white">Interactive EEG Prediction &amp; Explainability Workflow</h2>
        <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
          {WORKFLOW_STEPS.map((label, idx) => {
            const done = activeStep > idx;
            return (
              <div
                key={label}
                className={`rounded-xl border px-3 py-2 text-xs ${
                  done
                    ? "border-cyan-400/50 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-700/60 bg-slate-900/50 text-slate-400"
                }`}
              >
                <span className="font-bold">Step {idx + 1}</span>
                <p className="mt-0.5 truncate">{label}</p>
              </div>
            );
          })}
        </div>

        <div className="mt-5 grid gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs text-slate-300">EEG Recording Source</label>
            <select
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100"
              value={selectedSource.sample_id || ""}
              onChange={(e) => {
                if (e.target.value) {
                  onSelectSource({ sample_id: e.target.value, label: e.target.value });
                }
              }}
            >
              {selectedSource.recording_id && (
                <option value="">Uploaded: {selectedSource.label}</option>
              )}
              {samples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  Demo Sample: {s.sample_id}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-300">Model Selection</label>
            <select
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              {models.map((m) => (
                <option key={m} value={m}>
                  {m === "auto" ? "Auto (Best CV Model)" : m}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-end">
            <button
              onClick={runPipeline}
              disabled={running}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 py-2.5 text-sm font-semibold text-slate-950 hover:brightness-110 disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              {running ? "Analyzing EEG…" : "Run Prediction & Explainability"}
            </button>
          </div>
        </div>

        {error && <p className="mt-3 rounded-xl bg-rose-500/15 p-3 text-xs text-rose-200">{error}</p>}
      </div>

      {result && (
        <div className="space-y-6">
          <div className="grid gap-6 lg:grid-cols-3">
            <div className="glass-card rounded-2xl p-6 lg:col-span-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-cyan-500/15 px-3 py-1 text-xs font-semibold text-cyan-300">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Experimental Output ({result.model_used})
                </span>
                <span className="text-xs text-slate-400">
                  {result.n_epochs_used} epochs · {result.aggregation}
                </span>
              </div>

              <h3 className="mt-4 text-2xl font-bold text-white">
                {result.output.predicted_group_label} ({result.output.predicted_class})
              </h3>
              <p className="mt-2 text-sm text-slate-300">{result.explainability.explanation_text}</p>

              <div className="mt-4 grid gap-3 sm:grid-cols-3">
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-xs text-slate-400">Model Score (not medical prob.)</p>
                  <p className="mt-1 text-xl font-bold text-cyan-300">
                    {result.output.model_score.toFixed(4)}
                  </p>
                </div>
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-xs text-slate-400">Calibrated Confidence</p>
                  <p className="mt-1 text-xl font-bold text-white">
                    {result.output.calibrated_confidence != null
                      ? `${(result.output.calibrated_confidence * 100).toFixed(1)}%`
                      : "Uncalibrated score"}
                  </p>
                </div>
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-xs text-slate-400">Explainability Method</p>
                  <p className="mt-1 text-sm font-semibold text-slate-200">{result.explainability.method}</p>
                </div>
              </div>
            </div>

            <div className="glass-card rounded-2xl border-amber-500/30 p-6">
              <div className="flex items-center gap-2 text-amber-300">
                <AlertCircle className="h-5 w-5" />
                <h3 className="text-base font-semibold">Research Limitations</h3>
              </div>
              <ul className="mt-3 list-disc space-y-2 pl-4 text-xs text-slate-300">
                {result.limitations.map((item: string) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="glass-card rounded-2xl p-5">
              <h3 className="mb-3 text-base font-semibold text-white">
                Top Influential EEG Features ({result.explainability.method})
              </h3>
              <ShapImportanceChart features={result.explainability.top_features} />
            </div>

            <div className="glass-card rounded-2xl p-5">
              <h3 className="mb-3 text-base font-semibold text-white">Influential Frequency Bands</h3>
              <BandPowerBarChart
                data={result.explainability.band_importance.map((b: any) => ({
                  band: b.band,
                  relative_power: b.contribution_pct,
                }))}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
