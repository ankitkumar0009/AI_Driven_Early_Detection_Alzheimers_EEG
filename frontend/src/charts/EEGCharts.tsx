import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export function EEGWaveformChart({
  points,
  channel,
  mode = "both",
}: {
  points: Array<Record<string, number>>;
  channel: string;
  mode?: "both" | "raw" | "clean" | "noise";
}) {
  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="time_s" stroke="#94a3b8" fontSize={11} unit="s" />
          <YAxis stroke="#94a3b8" fontSize={11} unit="µV" />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0b1630",
              borderColor: "rgba(56,189,248,0.3)",
              borderRadius: "10px",
              fontSize: "12px",
            }}
          />
          <Legend />
          {(mode === "both" || mode === "raw") && (
            <Line
              type="monotone"
              dataKey={`${channel}_raw`}
              name={`${channel} Original`}
              stroke="#64748b"
              dot={false}
              strokeWidth={1.5}
            />
          )}
          {(mode === "both" || mode === "clean") && (
            <Line
              type="monotone"
              dataKey={`${channel}_clean`}
              name={`${channel} Preprocessed`}
              stroke="#22d3ee"
              dot={false}
              strokeWidth={2}
            />
          )}
          {mode === "noise" && (
            <Line
              type="monotone"
              dataKey={`${channel}_noise`}
              name={`${channel} Removed Noise`}
              stroke="#f59e0b"
              dot={false}
              strokeWidth={1.6}
            />
          )}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BandPowerBarChart({ data }: { data: Array<{ band: string; relative_power: number }> }) {
  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="band" stroke="#94a3b8" fontSize={12} />
          <YAxis stroke="#94a3b8" fontSize={11} unit="%" />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0b1630",
              borderColor: "rgba(56,189,248,0.3)",
              borderRadius: "10px",
            }}
          />
          <Bar dataKey="relative_power" name="Relative Power (%)" fill="#38bdf8" radius={[6, 6, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function PSDLineChart({ data }: { data: Array<{ freq_hz: number; power_db: number }> }) {
  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="freq_hz" stroke="#94a3b8" fontSize={11} unit="Hz" />
          <YAxis stroke="#94a3b8" fontSize={11} unit="dB" />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0b1630",
              borderColor: "rgba(56,189,248,0.3)",
              borderRadius: "10px",
            }}
          />
          <Line type="monotone" dataKey="power_db" name="PSD (dB)" stroke="#818cf8" dot={false} strokeWidth={2} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ModelComparisonChart({
  models,
}: {
  models: Record<string, any>;
}) {
  const rows = Object.entries(models).map(([name, info]) => ({
    name,
    balanced_accuracy: Number((info.metrics.balanced_accuracy * 100).toFixed(1)),
    f1: Number((info.metrics.f1 * 100).toFixed(1)),
    roc_auc: info.metrics.roc_auc != null ? Number((info.metrics.roc_auc * 100).toFixed(1)) : 0,
  }));

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, left: -12, bottom: 16 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} interval={0} angle={-12} textAnchor="end" />
          <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 105]} unit="%" />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0b1630",
              borderColor: "rgba(56,189,248,0.3)",
              borderRadius: "10px",
            }}
          />
          <Legend />
          <Bar dataKey="balanced_accuracy" name="Balanced Acc (%)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
          <Bar dataKey="f1" name="F1-score (%)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
          <Bar dataKey="roc_auc" name="ROC-AUC (%)" fill="#a855f7" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function DLTrainingChart({ history }: { history: Array<Record<string, number>> }) {
  return (
    <div className="h-60 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={history} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
          <YAxis stroke="#94a3b8" fontSize={11} />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0b1630",
              borderColor: "rgba(56,189,248,0.3)",
              borderRadius: "10px",
            }}
          />
          <Legend />
          <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#38bdf8" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f43f5e" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="val_acc" name="Val Acc" stroke="#10b981" strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ShapImportanceChart({
  features,
}: {
  features: Array<{ feature: string; importance: number; direction: string }>;
}) {
  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={features.slice(0, 8)} layout="vertical" margin={{ top: 6, right: 18, left: 60, bottom: 6 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
          <XAxis type="number" stroke="#94a3b8" fontSize={11} />
          <YAxis type="category" dataKey="feature" stroke="#cbd5e1" fontSize={11} width={140} />
          <Tooltip
            contentStyle={{
              backgroundColor: "#0b1630",
              borderColor: "rgba(56,189,248,0.3)",
              borderRadius: "10px",
            }}
          />
          <Bar dataKey="importance" name="|Attribution|" fill="#38bdf8" radius={[0, 6, 6, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
