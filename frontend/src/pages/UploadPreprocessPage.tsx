import { useEffect, useState } from "react";
import { CheckCircle2, FileWarning, Sliders, Upload } from "lucide-react";
import { EEGWaveformChart } from "../charts/EEGCharts";
import { api } from "../services/api";

export function UploadPreprocessPage({
  selectedSource,
  onSelectSource,
}: {
  selectedSource: { recording_id?: string; sample_id?: string; label: string };
  onSelectSource: (src: { recording_id?: string; sample_id?: string; label: string }) => void;
}) {
  const [samples, setSamples] = useState<any[]>([]);
  const [uploadInfo, setUploadInfo] = useState<any>(null);
  const [preprocResult, setPreprocResult] = useState<any>(null);
  const [channel, setChannel] = useState("O1");
  const [mode, setMode] = useState<"both" | "raw" | "clean" | "noise">("both");
  const [lFreq, setLFreq] = useState(0.5);
  const [hFreq, setHFreq] = useState(45.0);
  const [notchEnabled, setNotchEnabled] = useState(false);
  const [ptpUv, setPtpUv] = useState(150);
  const [status, setStatus] = useState<string>("");
  const [error, setError] = useState<string>("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.listSamples().then((res) => setSamples(res.samples || [])).catch(() => {});
  }, []);

  const handleFileUpload = async (file: File) => {
    setError("");
    setStatus("Validating and uploading EEG recording…");
    setBusy(true);
    try {
      const res = await api.uploadFile(file);
      setUploadInfo(res);
      onSelectSource({ recording_id: res.recording_id, label: res.filename });
      setStatus(`Validated ${res.filename}: ${res.validation.n_channels} ch @ ${res.validation.sfreq} Hz.`);
    } catch (err: any) {
      setError(err.message || "Failed to upload EEG file.");
      setStatus("");
    } finally {
      setBusy(false);
    }
  };

  const runPreprocess = async () => {
    setError("");
    setBusy(true);
    setStatus("Running 9-step MNE EEG preprocessing pipeline…");
    try {
      const res = await api.preprocess({
        ...(selectedSource.recording_id
          ? { recording_id: selectedSource.recording_id }
          : { sample_id: selectedSource.sample_id || "demo_sample_ad_01.edf" }),
        l_freq: lFreq,
        h_freq: hFreq,
        notch_enabled: notchEnabled,
        peak_to_peak_uv: ptpUv,
      });
      setPreprocResult(res);
      const firstCh = res.traces?.preview_channels?.[0];
      if (firstCh) setChannel(firstCh);
      setStatus("Preprocessing complete.");
    } catch (err: any) {
      setError(err.message || "Preprocessing failed.");
      setStatus("");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        {/* File Upload */}
        <div className="glass-card rounded-2xl p-6">
          <h2 className="text-lg font-bold text-white">EEG Data Upload</h2>
          <p className="mt-1 text-xs text-slate-400">
            Supported formats: <code>.csv</code>, <code>.txt</code>, <code>.edf</code>, <code>.set</code>,{" "}
            <code>.bdf</code>, <code>.fif</code> (max 25 MB).
          </p>

          <label className="mt-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-cyan-500/35 bg-slate-900/50 p-6 text-center transition hover:border-cyan-400">
            <Upload className="h-8 w-8 text-cyan-400" />
            <span className="mt-2 text-sm font-medium text-slate-200">Click to select EEG file</span>
            <span className="mt-1 text-xs text-slate-400">Multi-channel 10–20 scalp EEG</span>
            <input
              type="file"
              className="hidden"
              accept=".csv,.txt,.edf,.set,.bdf,.fif"
              onChange={(e) => e.target.files?.[0] && handleFileUpload(e.target.files[0])}
            />
          </label>

          <div className="mt-4">
            <label className="mb-1.5 block text-xs font-semibold text-slate-300">
              Or select approved synthetic demo recording
            </label>
            <select
              className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100"
              value={selectedSource.sample_id || ""}
              onChange={(e) => {
                if (e.target.value) {
                  onSelectSource({ sample_id: e.target.value, label: e.target.value });
                  setUploadInfo(null);
                }
              }}
            >
              <option value="">-- Choose Demo Sample --</option>
              {samples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  {s.sample_id} ({s.size_kb} KB)
                </option>
              ))}
            </select>
          </div>

          {uploadInfo && (
            <div className="mt-4 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
              <div className="flex items-center gap-2 font-semibold">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                <span>{uploadInfo.filename}</span>
              </div>
              <p className="mt-1 text-emerald-300/90">
                {uploadInfo.validation.n_channels} channels · {uploadInfo.validation.sfreq} Hz ·{" "}
                {uploadInfo.validation.duration_s}s ({uploadInfo.validation.n_samples} samples)
              </p>
            </div>
          )}
        </div>

        {/* Preprocessing Controls */}
        <div className="glass-card rounded-2xl p-6">
          <div className="flex items-center gap-2">
            <Sliders className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-bold text-white">EEG Preprocessing Configuration</h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Active input: <strong className="text-cyan-300">{selectedSource.label}</strong>
          </p>

          <div className="mt-4 grid grid-cols-2 gap-4 text-sm">
            <div>
              <label className="mb-1 block text-xs text-slate-300">Bandpass Low (Hz)</label>
              <input
                type="number"
                step="0.1"
                value={lFreq}
                onChange={(e) => setLFreq(Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Bandpass High (Hz)</label>
              <input
                type="number"
                step="1"
                value={hFreq}
                onChange={(e) => setHFreq(Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Artifact Threshold (µV)</label>
              <input
                type="number"
                step="10"
                value={ptpUv}
                onChange={(e) => setPtpUv(Number(e.target.value))}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              />
            </div>
            <label className="flex items-center gap-2 pt-6 text-xs text-slate-200">
              <input
                type="checkbox"
                checked={notchEnabled}
                onChange={(e) => setNotchEnabled(e.target.checked)}
                className="rounded border-slate-600"
              />
              Enable 50 Hz Notch Filter
            </label>
          </div>

          <button
            disabled={busy}
            onClick={runPreprocess}
            className="mt-5 w-full rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 py-2.5 text-sm font-semibold text-slate-950 transition hover:brightness-110 disabled:opacity-50"
          >
            {busy ? "Processing EEG…" : "Run 9-Step Preprocessing Pipeline"}
          </button>

          {status && <p className="mt-3 text-xs text-cyan-300">{status}</p>}
          {error && (
            <div className="mt-3 flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
              <FileWarning className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          )}
        </div>
      </div>

      {/* Immediate Raw Upload Waveform Preview */}
      {uploadInfo?.traces?.points && !preprocResult && (
        <div className="glass-card rounded-2xl p-6">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-white">
                Uploaded Raw EEG Waveform Preview ({uploadInfo.filename})
              </h3>
              <p className="text-xs text-slate-400">
                Showing channel {uploadInfo.traces.preview_channels?.[0] || "Fp1"} before filtering
              </p>
            </div>
          </div>
          <EEGWaveformChart
            points={uploadInfo.traces.points}
            channel={uploadInfo.traces.preview_channels?.[0] || "Fp1"}
            mode="raw"
          />
        </div>
      )}

      {/* Results & Signal Comparison */}
      {preprocResult && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatPill label="Signal Quality Score" value={`${preprocResult.qc.signal_quality_score}%`} />
            <StatPill
              label="Retained Epochs"
              value={`${preprocResult.qc.retained_epochs} / ${preprocResult.qc.total_epochs}`}
            />
            <StatPill label="Original RMS" value={`${preprocResult.qc.original_rms_uv} µV`} />
            <StatPill label="Cleaned RMS" value={`${preprocResult.qc.cleaned_rms_uv} µV`} />
          </div>

          <div className="glass-card rounded-2xl p-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-white">
                  Original vs. Preprocessed &amp; Noise Reduction Viewer
                </h3>
                <p className="text-xs text-slate-400">
                  Bandpass {preprocResult.qc.bandpass_hz.join("–")} Hz · Average Reference ·{" "}
                  {preprocResult.qc.sfreq} Hz
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <select
                  value={channel}
                  onChange={(e) => setChannel(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200"
                >
                  {(preprocResult.traces.preview_channels || []).map((c: string) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                {(["both", "raw", "clean", "noise"] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setMode(m)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                      mode === m ? "bg-cyan-500 text-slate-950" : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {m === "both" ? "Overlay" : m}
                  </button>
                ))}
              </div>
            </div>
            <EEGWaveformChart points={preprocResult.traces.points} channel={channel} mode={mode} />
          </div>
        </div>
      )}
    </div>
  );
}

function StatPill({ label, value }: { label: string; value: string }) {
  return (
    <div className="glass-card rounded-xl p-4">
      <p className="text-xs text-slate-400">{label}</p>
      <p className="mt-1 text-xl font-bold text-cyan-200">{value}</p>
    </div>
  );
}
