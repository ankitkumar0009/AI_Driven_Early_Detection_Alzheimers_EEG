import { useEffect, useState } from "react";
import { Database, LogIn, LogOut, Save, Shield } from "lucide-react";
import { UserProfile } from "../hooks/useAuth";
import { api } from "../services/api";

export function AdminSettingsPage({
  user,
  authenticated,
  onLogin,
  onLogout,
}: {
  user: UserProfile;
  authenticated: boolean;
  onLogin: (u: string, p: string) => Promise<any>;
  onLogout: () => void;
}) {
  const [username, setUsername] = useState("researcher");
  const [password, setPassword] = useState("research123");
  const [authMsg, setAuthMsg] = useState("");
  const [datasets, setDatasets] = useState<any>(null);
  const [settings, setSettings] = useState<any>(null);
  const [saveMsg, setSaveMsg] = useState("");

  useEffect(() => {
    api.datasets().then(setDatasets).catch(() => {});
    api.getSettings().then(setSettings).catch(() => {});
  }, []);

  const submitLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthMsg("");
    try {
      await onLogin(username, password);
      setAuthMsg("Signed in successfully.");
    } catch (err: any) {
      setAuthMsg(err.message || "Sign-in failed.");
    }
  };

  const saveSettings = async () => {
    if (!settings) return;
    setSaveMsg("");
    await api.updateSettings(settings);
    setSaveMsg("Settings persisted to SQLite database.");
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        {/* User Login & Profile */}
        <div className="glass-card rounded-2xl p-6">
          <div className="flex items-center gap-2">
            <Shield className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-bold text-white">Researcher Authentication &amp; Profile</h2>
          </div>

          {authenticated ? (
            <div className="mt-4 space-y-3 text-sm">
              <div className="glass-panel rounded-xl p-4">
                <p className="text-slate-400 text-xs">Signed in as</p>
                <p className="text-base font-bold text-white">{user.full_name}</p>
                <p className="text-xs text-cyan-300">
                  @{user.username} · Role: {user.role}
                </p>
              </div>
              <button
                onClick={onLogout}
                className="inline-flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs font-semibold text-rose-200"
              >
                <LogOut className="h-4 w-4" /> Sign Out
              </button>
            </div>
          ) : (
            <form onSubmit={submitLogin} className="mt-4 space-y-3 text-sm">
              <p className="text-xs text-slate-400">
                Local academic demo credentials prefilled (<code>researcher</code> / <code>research123</code>).
              </p>
              <div>
                <label className="mb-1 block text-xs text-slate-300">Username</label>
                <input
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-300">Password</label>
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
                />
              </div>
              <button
                type="submit"
                className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950"
              >
                <LogIn className="h-4 w-4" /> Sign In
              </button>
              {authMsg && <p className="text-xs text-cyan-300">{authMsg}</p>}
            </form>
          )}
        </div>

        {/* Dataset Management */}
        <div className="glass-card rounded-2xl p-6">
          <div className="flex items-center gap-2">
            <Database className="h-5 w-5 text-cyan-400" />
            <h2 className="text-lg font-bold text-white">Dataset Governance &amp; Registry</h2>
          </div>
          {datasets ? (
            <div className="mt-4 space-y-3 text-xs">
              <p className="text-slate-300">
                Raw directory: <code className="text-cyan-300">{datasets.active_raw_dir}</code>
              </p>
              <p className="text-slate-300">
                Discovered recordings: <strong>{datasets.discovered_recordings}</strong> across{" "}
                <strong>{datasets.discovered_participants}</strong> participants
              </p>
              <div className="space-y-2">
                {(datasets.registered_datasets || []).map((d: any) => (
                  <div key={d.name} className="glass-panel rounded-xl p-3">
                    <p className="font-semibold text-white">{d.name}</p>
                    <p className="text-slate-400">{d.source}</p>
                    <p className="mt-1 text-cyan-300">
                      {d.n_participants} participants · {d.sfreq} Hz · Classes: {d.classes.join(", ")}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="mt-4 text-xs text-slate-400">Loading dataset registry…</p>
          )}
        </div>
      </div>

      {/* Application & Model Settings */}
      {settings && (
        <div className="glass-card rounded-2xl p-6">
          <h2 className="text-lg font-bold text-white">Model Selection &amp; Pipeline Settings</h2>
          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-sm">
            <div>
              <label className="mb-1 block text-xs text-slate-300">Active Prediction Model</label>
              <select
                value={settings.active_model_name}
                onChange={(e) => setSettings({ ...settings, active_model_name: e.target.value })}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              >
                {(settings.available_models || ["auto"]).map((m: string) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Bandpass Low (Hz)</label>
              <input
                type="number"
                step="0.1"
                value={settings.bandpass_l_freq}
                onChange={(e) => setSettings({ ...settings, bandpass_l_freq: Number(e.target.value) })}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Bandpass High (Hz)</label>
              <input
                type="number"
                step="1"
                value={settings.bandpass_h_freq}
                onChange={(e) => setSettings({ ...settings, bandpass_h_freq: Number(e.target.value) })}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-300">Peak-to-Peak Threshold (µV)</label>
              <input
                type="number"
                step="10"
                value={settings.peak_to_peak_uv}
                onChange={(e) => setSettings({ ...settings, peak_to_peak_uv: Number(e.target.value) })}
                className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100"
              />
            </div>
          </div>

          <div className="mt-4 flex items-center gap-4">
            <button
              onClick={saveSettings}
              className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950"
            >
              <Save className="h-4 w-4" /> Save Settings
            </button>
            {saveMsg && <span className="text-xs text-emerald-300">{saveMsg}</span>}
          </div>
        </div>
      )}
    </div>
  );
}
