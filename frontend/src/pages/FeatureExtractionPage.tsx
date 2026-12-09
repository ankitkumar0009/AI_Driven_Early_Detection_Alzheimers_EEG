import { useEffect, useState } from "react";
import { BandPowerBarChart, PSDLineChart } from "../charts/EEGCharts";
import { api } from "../services/api";

export function FeatureExtractionPage({
  selectedSource,
}: {
  selectedSource: { recording_id?: string; sample_id?: string; label: string };
}) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runExtraction = async () => {
    setLoading(true);
    setError("");
    try {
      const payload = selectedSource.recording_id
        ? { recording_id: selectedSource.recording_id }
        : { sample_id: selectedSource.sample_id || "demo_sample_ad_01.edf" };
      const res = await api.extractFeatures(payload);
      setData(res);
    } catch (err: any) {
      setError(err.message || "Feature extraction failed.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runExtraction();
  }, [selectedSource.recording_id, selectedSource.sample_id]);

  return (
    <div className="space-y-6">
      <div className="glass-card flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div>
          <h2 className="text-lg font-bold text-white">EEG Feature Extraction Engine</h2>
          <p className="text-xs text-slate-400">
            Recording: <strong className="text-cyan-300">{selectedSource.label}</strong> · Time-domain, Hjorth,
            Welch band power, spectral entropy &amp; Higuchi fractal dimension
          </p>
        </div>
        <button
          onClick={runExtraction}
          disabled={loading}
          className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:brightness-110 disabled:opacity-50"
        >
          {loading ? "Extracting…" : "Re-run Feature Extraction"}
        </button>
      </div>

      {error && <p className="rounded-xl bg-rose-500/15 p-3 text-sm text-rose-200">{error}</p>}

      {data && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <MetricTile label="Extracted Features" value={String(data.n_features_total)} />
            <MetricTile label="Peak Alpha Freq" value={`${data.summary.mean_peak_alpha_hz} Hz`} />
            <MetricTile label="Theta/Alpha (log)" value={String(data.summary.theta_alpha_log_ratio)} />
            <MetricTile label="Spectral Entropy" value={String(data.summary.mean_spectral_entropy)} />
            <MetricTile label="Mean RMS" value={`${data.summary.mean_rms_uv} µV`} />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="glass-card rounded-2xl p-5">
              <h3 className="mb-3 text-base font-semibold text-white">Relative Band Power (%)</h3>
              <BandPowerBarChart data={data.band_powers} />
            </div>
            <div className="glass-card rounded-2xl p-5">
              <h3 className="mb-3 text-base font-semibold text-white">Welch Power Spectral Density (0.5–45 Hz)</h3>
              <PSDLineChart data={data.psd_curve} />
            </div>
          </div>

          <div className="glass-card rounded-2xl p-5">
            <h3 className="mb-3 text-base font-semibold text-white">Channel-Wise Statistical &amp; Spectral Table</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-700 text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Channel</th>
                    <th className="py-2 pr-3">Mean (µV)</th>
                    <th className="py-2 pr-3">Std (µV)</th>
                    <th className="py-2 pr-3">RMS (µV)</th>
                    <th className="py-2 pr-3">Hjorth Mob</th>
                    <th className="py-2 pr-3">Delta %</th>
                    <th className="py-2 pr-3">Theta %</th>
                    <th className="py-2 pr-3">Alpha %</th>
                    <th className="py-2 pr-3">Beta %</th>
                    <th className="py-2 pr-3">Peak Alpha</th>
                    <th className="py-2 pr-3">Spec Entropy</th>
                    <th className="py-2">Higuchi FD</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {data.channel_table.map((row: any) => (
                    <tr key={row.channel}>
                      <td className="py-2 pr-3 font-sans font-semibold text-cyan-300">{row.channel}</td>
                      <td className="py-2 pr-3">{row.mean_uv}</td>
                      <td className="py-2 pr-3">{row.std_uv}</td>
                      <td className="py-2 pr-3">{row.rms_uv}</td>
                      <td className="py-2 pr-3">{row.hjorth_mobility}</td>
                      <td className="py-2 pr-3">{row.rel_delta}</td>
                      <td className="py-2 pr-3">{row.rel_theta}</td>
                      <td className="py-2 pr-3 text-emerald-300">{row.rel_alpha}</td>
                      <td className="py-2 pr-3">{row.rel_beta}</td>
                      <td className="py-2 pr-3">{row.peak_alpha_hz} Hz</td>
                      <td className="py-2 pr-3">{row.spectral_entropy}</td>
                      <td className="py-2">{row.higuchi_fd}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function MetricTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="glass-card rounded-xl p-4">
      <p className="text-xs text-slate-400">{label}</p>
      <p className="mt-1 text-xl font-bold text-white">{value}</p>
    </div>
  );
}
