import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Brain,
  Cpu,
  FileText,
  Layers,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { NeuralBrain3D } from "../components/NeuralBrain3D";
import { ResearchBanner } from "../components/ResearchBanner";
import { NavKey } from "../layouts/DashboardLayout";
import { api, apiUrl } from "../services/api";

export function LandingPage({
  onEnterWorkbench,
}: {
  onEnterWorkbench: (tab?: NavKey) => void;
}) {
  const [stats, setStats] = useState<any>(null);

  useEffect(() => {
    api.dashboardStats().then(setStats).catch(() => {});
  }, []);

  const evalData = stats?.latest_evaluation;
  const selectedModel = evalData?.selected_model || "LogisticRegression";
  const selectedBalAcc = evalData?.models?.[selectedModel]?.metrics?.balanced_accuracy;

  return (
    <div className="min-h-screen text-slate-100">
      <ResearchBanner />

      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-cyan-500/15 bg-slate-950/80 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 md:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 shadow-lg shadow-cyan-500/25">
              <Brain className="h-6 w-6 text-slate-950" />
            </div>
            <div>
              <span className="text-base font-bold tracking-tight text-white">NeuroDetect AI</span>
              <p className="text-[11px] text-cyan-300/80">EEG Alzheimer&apos;s Research Platform</p>
            </div>
          </div>

          <nav className="hidden items-center gap-7 text-sm text-slate-300 md:flex">
            <a href="#platform" className="transition hover:text-cyan-300">Platform</a>
            <a href="#pipeline" className="transition hover:text-cyan-300">Pipeline</a>
            <a href="#validation" className="transition hover:text-cyan-300">Validation</a>
            <a href="#safety" className="transition hover:text-cyan-300">Safety</a>
          </nav>

          <div className="flex items-center gap-3">
            <button
              onClick={() => onEnterWorkbench("admin")}
              className="hidden rounded-xl border border-slate-700/80 bg-slate-900/70 px-3.5 py-2 text-xs font-semibold text-slate-200 transition hover:border-cyan-400/50 sm:inline-flex"
            >
              Researcher Login
            </button>
            <button
              onClick={() => onEnterWorkbench("dashboard")}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-blue-600 px-4 py-2 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/25 transition hover:brightness-110 md:text-sm"
            >
              Launch Workbench
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section id="platform" className="mx-auto max-w-7xl px-4 pt-12 pb-16 md:px-8 md:pt-18">
        <div className="grid items-center gap-10 lg:grid-cols-12">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45 }}
            className="lg:col-span-7"
          >
            <span className="inline-flex items-center gap-2 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3.5 py-1 text-xs font-semibold text-cyan-300">
              <Sparkles className="h-3.5 w-3.5" />
              Leakage-Aware EEG Biomarker &amp; Deep Learning Platform
            </span>

            <h1 className="mt-5 text-4xl font-extrabold tracking-tight text-white sm:text-5xl lg:text-[3.35rem] lg:leading-[1.1]">
              AI-Driven Early Detection of{" "}
              <span className="bg-gradient-to-r from-cyan-300 via-sky-400 to-blue-500 bg-clip-text text-transparent">
                Alzheimer&apos;s EEG Patterns
              </span>
            </h1>

            <p className="mt-5 max-w-2xl text-base leading-relaxed text-slate-300">
              NeuroDetect AI transforms multi-channel resting-state scalp EEG recordings into transparent,
              participant-validated research insights—combining 9-step MNE signal cleaning, 551 spectral &amp;
              complexity biomarkers, PyTorch 1D CNN / CNN-LSTM models, and SHAP explainability.
            </p>

            <div className="mt-7 flex flex-wrap gap-3.5">
              <button
                onClick={() => onEnterWorkbench("dashboard")}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-blue-600 px-6 py-3 text-sm font-bold text-slate-950 shadow-xl shadow-cyan-500/25 transition hover:brightness-110"
              >
                Open Research Dashboard
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                onClick={() => onEnterWorkbench("predict")}
                className="inline-flex items-center gap-2 rounded-xl border border-cyan-400/35 bg-slate-900/75 px-6 py-3 text-sm font-semibold text-cyan-200 transition hover:bg-slate-800/80"
              >
                Try Live EEG Prediction
              </button>
              <button
                onClick={() => onEnterWorkbench("preprocess")}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/50 px-5 py-3 text-sm font-semibold text-slate-300 transition hover:border-slate-500"
              >
                <Upload className="h-4 w-4" />
                Upload EEG File
              </button>
            </div>

            {/* Live System Telemetry Strip */}
            <div className="mt-9 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <LiveStat
                label="Participants"
                value={stats ? String(stats.n_participants) : "—"}
              />
              <LiveStat
                label="Trained Models"
                value={stats?.available_models ? String(stats.available_models.length) : "7"}
              />
              <LiveStat
                label="Best CV Model"
                value={selectedModel}
              />
              <LiveStat
                label="CV Bal. Accuracy"
                value={selectedBalAcc != null ? `${(selectedBalAcc * 100).toFixed(1)}%` : "—"}
              />
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="lg:col-span-5"
          >
            <div className="glass-card rounded-3xl p-5">
              <div className="mb-3 flex items-center justify-between text-xs">
                <span className="font-semibold text-cyan-300">19-Channel 10–20 Cortical Mesh</span>
                <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                  {stats?.model_training_status || "Backend Connected"}
                </span>
              </div>
              <NeuralBrain3D className="h-72 w-full" />
              <div className="mt-4 grid grid-cols-4 gap-2 text-center text-[11px]">
                <BandChip name="Delta" range="0.5–4 Hz" />
                <BandChip name="Theta" range="4–8 Hz" />
                <BandChip name="Alpha" range="8–13 Hz" />
                <BandChip name="Beta" range="13–30 Hz" />
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Pipeline Section */}
      <section id="pipeline" className="mx-auto max-w-7xl px-4 py-12 md:px-8">
        <div className="mb-8">
          <h2 className="text-2xl font-bold text-white">End-to-End Scientific Workflow</h2>
          <p className="mt-1 text-sm text-slate-400">
            Built around reproducible preprocessing, strict participant separation, and transparent evaluation.
          </p>
        </div>

        <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-4">
          <FeatureCard
            icon={Upload}
            title="1. Multi-Format Ingestion"
            desc="Validate .csv, .txt, .edf, .set, .bdf, and .fif recordings for 10–20 channel integrity and sampling rates."
            onClick={() => onEnterWorkbench("preprocess")}
          />
          <FeatureCard
            icon={Activity}
            title="2. 9-Step Signal Cleaning"
            desc="Zero-phase FIR bandpass (0.5–45 Hz), optional 50/60 Hz notch, average referencing, and artifact rejection."
            onClick={() => onEnterWorkbench("preprocess")}
          />
          <FeatureCard
            icon={Layers}
            title="3. 551 EEG Biomarkers"
            desc="Hjorth mobility/complexity, Welch PSD band powers, theta/alpha ratios, spectral entropy, and Higuchi FD."
            onClick={() => onEnterWorkbench("features")}
          />
          <FeatureCard
            icon={Cpu}
            title="4. ML, DL & SHAP"
            desc="Compare Logistic Regression, RF, SVM, Gradient Boosting, 1D CNN & CNN-LSTM with SHAP explanations."
            onClick={() => onEnterWorkbench("predict")}
          />
        </div>
      </section>

      {/* Validation & Safety */}
      <section id="validation" className="mx-auto max-w-7xl px-4 py-10 md:px-8">
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="glass-card rounded-2xl p-6">
            <div className="flex items-center gap-2 text-cyan-300">
              <ShieldCheck className="h-5 w-5" />
              <h3 className="text-lg font-bold text-white">Leakage-Aware Validation Protocol</h3>
            </div>
            <p className="mt-3 text-sm text-slate-300">
              Every experiment separates participants across train, validation, and held-out test splits using
              StratifiedGroupKFold, fits scalers exclusively inside training folds, quantifies segment-level leakage
              inflation (RQ4), and runs label-permutation sanity checks.
            </p>
            <button
              onClick={() => onEnterWorkbench("models")}
              className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-300 hover:underline"
            >
              Inspect Evaluation Metrics &amp; ROC Curves <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div id="safety" className="glass-card rounded-2xl border-amber-500/25 p-6">
            <div className="flex items-center gap-2 text-amber-300">
              <FileText className="h-5 w-5" />
              <h3 className="text-lg font-bold text-white">Academic Research Notice &amp; Reporting</h3>
            </div>
            <p className="mt-3 text-sm text-slate-300">
              NeuroDetect AI is an academic research prototype. All scores are experimental dataset outputs and must
              not be interpreted as clinical diagnoses. Export full reproducible PDF reports directly from the
              Experiments tab.
            </p>
            <div className="mt-4 flex flex-wrap gap-4 text-xs">
              <button
                onClick={() => onEnterWorkbench("experiments")}
                className="font-semibold text-amber-300 hover:underline"
              >
                View Experiment History &amp; PDF Export →
              </button>
              <a
                href={apiUrl("/docs")}
                target="_blank"
                rel="noopener noreferrer"
                className="font-semibold text-cyan-300 hover:underline"
              >
                Open FastAPI Swagger Docs →
              </a>
            </div>
          </div>
        </div>
      </section>

      <footer className="border-t border-slate-800/80 py-6 text-center text-xs text-slate-400">
        NeuroDetect AI · AI-Driven Early Detection of Alzheimer&apos;s Disease Using EEG Signals · Research Prototype Only
      </footer>
    </div>
  );
}

function LiveStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="glass-panel rounded-xl px-3.5 py-2.5">
      <p className="text-[11px] text-slate-400">{label}</p>
      <p className="mt-0.5 truncate text-sm font-bold text-white">{value}</p>
    </div>
  );
}

function BandChip({ name, range }: { name: string; range: string }) {
  return (
    <div className="rounded-lg border border-slate-700/70 bg-slate-900/70 px-2 py-1.5">
      <p className="font-semibold text-cyan-200">{name}</p>
      <p className="text-[10px] text-slate-400">{range}</p>
    </div>
  );
}

function FeatureCard({
  icon: Icon,
  title,
  desc,
  onClick,
}: {
  icon: any;
  title: string;
  desc: string;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="glass-card group rounded-2xl p-5 text-left transition hover:border-cyan-400/45"
    >
      <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-300 transition group-hover:bg-cyan-500/25">
        <Icon className="h-5 w-5" />
      </div>
      <h3 className="mt-4 text-sm font-bold text-white">{title}</h3>
      <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{desc}</p>
    </button>
  );
}
