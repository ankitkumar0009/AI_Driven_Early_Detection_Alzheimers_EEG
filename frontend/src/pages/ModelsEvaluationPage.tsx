import { useEffect, useState } from "react";
import { Cpu, Play, ShieldAlert } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { DLTrainingChart, ModelComparisonChart } from "../charts/EEGCharts";
import { api } from "../services/api";

export function ModelsEvaluationPage() {
  const [evalData, setEvalData] = useState<any>(null);
  const [dlArch, setDlArch] = useState<"SmallEEGCNN" | "CNN_LSTM">("SmallEEGCNN");
  const [rocModel, setRocModel] = useState<string>("LogisticRegression");
  const [training, setTraining] = useState(false);
  const [status, setStatus] = useState("");

  const loadEval = async () => {
    try {
      const res = await api.evaluation();
      setEvalData(res);
      if (res.selected_model) setRocModel(res.selected_model);
    } catch {
      setEvalData(null);
    }
  };

  useEffect(() => {
    loadEval();
  }, []);

  const triggerTraining = async () => {
    setTraining(true);
    setStatus("Training ML & Deep Learning models across participant-level folds…");
    try {
      const res = await api.trainModels({
        include_deep_learning: true,
        epochs: 20,
        n_splits: 5,
        seed: 42,
      });
      setEvalData(res.evaluation);
      setStatus(`Training complete (${res.evaluation.experiment_id}). Selected: ${res.evaluation.selected_model}`);
    } catch (err: any) {
      setStatus(err.message || "Training failed.");
    } finally {
      setTraining(false);
    }
  };

  const models = evalData?.models || {};
  const rocPoints = models[rocModel]?.metrics?.roc_curve || [];
  const dlHistory = evalData?.dl_histories?.[dlArch] || [];
  const rq4 = evalData?.rq4_leakage_comparison || {};
  const sanity = evalData?.sanity_checks || {};

  return (
    <div className="space-y-6">
      <div className="glass-card flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div>
          <h2 className="text-lg font-bold text-white">ML &amp; Deep Learning Benchmark Suite</h2>
          <p className="text-xs text-slate-400">
            Participant-level held-out test ({evalData?.n_test_participants ?? 0} participants) +{" "}
            StratifiedGroupKFold CV ({evalData?.n_dev_participants ?? 0} dev participants)
          </p>
        </div>
        <button
          onClick={triggerTraining}
          disabled={training}
          className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-sm font-semibold text-slate-950 hover:brightness-110 disabled:opacity-50"
        >
          <Play className="h-4 w-4" />
          {training ? "Training All Models…" : "Re-train ML & DL Pipeline"}
        </button>
      </div>

      {status && <p className="rounded-xl bg-cyan-500/10 px-4 py-2 text-xs text-cyan-200">{status}</p>}

      {evalData && (
        <>
          <div className="glass-card rounded-2xl p-5">
            <h3 className="mb-3 text-base font-semibold text-white">
              Participant-Level Model Comparison Table
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-700 text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Family</th>
                    <th className="py-2 pr-3">Accuracy</th>
                    <th className="py-2 pr-3">Precision</th>
                    <th className="py-2 pr-3">CV Bal Acc (95% CI)</th>
                    <th className="py-2 pr-3">Sensitivity</th>
                    <th className="py-2 pr-3">Specificity</th>
                    <th className="py-2 pr-3">F1-score</th>
                    <th className="py-2 pr-3">ROC-AUC</th>
                    <th className="py-2">Held-out Test Bal Acc</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {Object.entries(models).map(([name, info]: [string, any]) => {
                    const m = info.metrics;
                    const tm = info.test_metrics;
                    const ci = info.bootstrap_ci?.balanced_accuracy_ci95 || [0, 0];
                    const isSelected = name === evalData.selected_model;
                    return (
                      <tr key={name} className={isSelected ? "bg-cyan-500/10" : ""}>
                        <td className="py-2.5 pr-3 font-sans font-semibold text-white">
                          {name}{" "}
                          {isSelected && (
                            <span className="ml-1 rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] text-cyan-300">
                              SELECTED
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 pr-3 font-sans text-slate-400">{info.family}</td>
                        <td className="py-2.5 pr-3">{m.accuracy.toFixed(3)}</td>
                        <td className="py-2.5 pr-3">{m.precision.toFixed(3)}</td>
                        <td className="py-2.5 pr-3 text-cyan-200">
                          {m.balanced_accuracy.toFixed(3)} [{ci[0].toFixed(2)}, {ci[1].toFixed(2)}]
                        </td>
                        <td className="py-2.5 pr-3">{m.recall_sensitivity.toFixed(3)}</td>
                        <td className="py-2.5 pr-3">
                          {m.specificity != null ? m.specificity.toFixed(3) : "N/A"}
                        </td>
                        <td className="py-2.5 pr-3">{m.f1.toFixed(3)}</td>
                        <td className="py-2.5 pr-3">{m.roc_auc != null ? m.roc_auc.toFixed(3) : "N/A"}</td>
                        <td className="py-2.5 text-emerald-300">{tm.balanced_accuracy.toFixed(3)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="glass-card rounded-2xl p-5">
              <h3 className="mb-3 text-base font-semibold text-white">Model Metrics Overview</h3>
              <ModelComparisonChart models={models} />
            </div>

            <div className="glass-card rounded-2xl p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-base font-semibold text-white">ROC Curve (Participant-Level)</h3>
                <select
                  value={rocModel}
                  onChange={(e) => setRocModel(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200"
                >
                  {Object.keys(models).map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rocPoints} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="fpr" type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                    <YAxis dataKey="tpr" type="number" domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0b1630",
                        borderColor: "rgba(56,189,248,0.3)",
                        borderRadius: "10px",
                      }}
                    />
                    <Line type="monotone" dataKey="tpr" name="TPR" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="glass-card rounded-2xl p-5">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="h-4 w-4 text-cyan-400" />
                  <h3 className="text-base font-semibold text-white">Deep Learning Training Curves</h3>
                </div>
                <div className="flex gap-2">
                  {(["SmallEEGCNN", "CNN_LSTM"] as const).map((a) => (
                    <button
                      key={a}
                      onClick={() => setDlArch(a)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium ${
                        dlArch === a ? "bg-cyan-500 text-slate-950" : "bg-slate-800 text-slate-300"
                      }`}
                    >
                      {a}
                    </button>
                  ))}
                </div>
              </div>
              {dlHistory.length > 0 ? (
                <DLTrainingChart history={dlHistory} />
              ) : (
                <p className="text-sm text-slate-400">No deep learning training curves recorded.</p>
              )}
            </div>

            <div className="glass-card space-y-4 rounded-2xl p-5">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 text-amber-400" />
                <h3 className="text-base font-semibold text-white">Data Leakage &amp; Sanity Checks</h3>
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-slate-400">RQ4 Participant Split</p>
                  <p className="mt-1 text-lg font-bold text-emerald-300">
                    {rq4.participant_level_balanced_acc ?? "N/A"}
                  </p>
                </div>
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-slate-400">RQ4 Segment Split (Leaky)</p>
                  <p className="mt-1 text-lg font-bold text-amber-300">
                    {rq4.segment_level_balanced_acc ?? "N/A"}
                  </p>
                </div>
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-slate-400">Label Permutation Check</p>
                  <p className="mt-1 text-lg font-bold text-slate-200">
                    {sanity.label_permutation_balanced_acc ?? "N/A"}
                  </p>
                </div>
                <div className="glass-panel rounded-xl p-3">
                  <p className="text-slate-400">Metadata-Only (Age/Sex)</p>
                  <p className="mt-1 text-lg font-bold text-slate-200">
                    {sanity.metadata_only_balanced_acc ?? "N/A"}
                  </p>
                </div>
              </div>
              <p className="text-xs text-slate-400">
                Estimated optimistic inflation gap from segment-level leakage:{" "}
                <strong className="text-amber-300">{rq4.inflation_gap ?? 0}</strong>.
              </p>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
