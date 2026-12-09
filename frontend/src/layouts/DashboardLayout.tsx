import { ReactNode } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  Brain,
  Cpu,
  FileSpreadsheet,
  History,
  LayoutDashboard,
  Settings,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { ResearchBanner } from "../components/ResearchBanner";
import { UserProfile } from "../hooks/useAuth";

export type NavKey =
  | "dashboard"
  | "preprocess"
  | "features"
  | "models"
  | "predict"
  | "experiments"
  | "admin";

const NAV_ITEMS: Array<{ key: NavKey; label: string; icon: any }> = [
  { key: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { key: "preprocess", label: "Upload & Preprocess", icon: Upload },
  { key: "features", label: "Feature Extraction", icon: FileSpreadsheet },
  { key: "models", label: "ML & Deep Learning", icon: Cpu },
  { key: "predict", label: "AI Predict & SHAP", icon: Sparkles },
  { key: "experiments", label: "Experiments & PDF", icon: History },
  { key: "admin", label: "Admin & Settings", icon: Settings },
];

export function DashboardLayout({
  activeTab,
  onSelectTab,
  onBackHome,
  user,
  authenticated,
  modelStatus,
  children,
}: {
  activeTab: NavKey;
  onSelectTab: (key: NavKey) => void;
  onBackHome?: () => void;
  user: UserProfile;
  authenticated: boolean;
  modelStatus: string;
  children: ReactNode;
}) {
  return (
    <div className="flex min-h-screen flex-col text-slate-100">
      <ResearchBanner />

      <div className="flex flex-1 flex-col lg:flex-row">
        {/* Sidebar */}
        <aside className="flex w-full shrink-0 flex-col justify-between border-b border-cyan-500/15 bg-slate-950/75 p-4 backdrop-blur-xl lg:w-68 lg:border-r lg:border-b-0">
          <div>
            <button
              onClick={() => onBackHome?.()}
              className="mb-6 flex w-full items-center gap-3 rounded-xl px-2 py-1 text-left transition hover:bg-slate-900/70"
              title="Back to NeuroDetect AI Home"
            >
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 shadow-lg shadow-cyan-500/25">
                <Brain className="h-6 w-6 text-slate-950" />
              </div>
              <div>
                <h1 className="text-sm font-bold tracking-tight text-white">NeuroDetect AI</h1>
                <p className="text-[11px] text-cyan-300/80">← Back to Portal Home</p>
              </div>
            </button>

            <nav className="flex flex-wrap gap-1.5 lg:flex-col" aria-label="Main navigation">
              {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
                const active = activeTab === key;
                return (
                  <button
                    key={key}
                    onClick={() => onSelectTab(key)}
                    className={`flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition-all ${
                      active
                        ? "bg-gradient-to-r from-cyan-500/25 to-blue-600/25 text-cyan-200 ring-1 ring-cyan-400/40 shadow-sm"
                        : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-100"
                    }`}
                  >
                    <Icon className={`h-4 w-4 ${active ? "text-cyan-300" : "text-slate-400"}`} />
                    <span>{label}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="mt-6 hidden space-y-3 lg:block">
            <div className="glass-panel rounded-xl p-3 text-xs">
              <div className="flex items-center justify-between text-slate-400">
                <span>Pipeline Status</span>
                <Activity className="h-3.5 w-3.5 text-emerald-400" />
              </div>
              <p className="mt-1 font-semibold text-emerald-300">{modelStatus}</p>
            </div>

            <button
              onClick={() => onSelectTab("admin")}
              className="flex w-full items-center gap-2.5 rounded-xl border border-slate-700/60 bg-slate-900/60 p-3 text-left transition hover:border-cyan-400/40"
            >
              <ShieldCheck className={`h-5 w-5 ${authenticated ? "text-cyan-400" : "text-slate-400"}`} />
              <div className="min-w-0">
                <p className="truncate text-xs font-semibold text-slate-200">{user.full_name}</p>
                <p className="truncate text-[11px] text-slate-400">
                  {authenticated ? `${user.role} (Signed in)` : "Guest · Click to sign in"}
                </p>
              </div>
            </button>
          </div>
        </aside>

        {/* Main Content */}
        <main className="flex-1 overflow-y-auto p-4 md:p-7">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25 }}
            className="mx-auto max-w-7xl space-y-6"
          >
            {children}
          </motion.div>
        </main>
      </div>
    </div>
  );
}
