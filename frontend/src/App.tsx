import { useEffect, useState } from "react";
import { useAuth } from "./hooks/useAuth";
import { DashboardLayout, NavKey } from "./layouts/DashboardLayout";
import { AdminSettingsPage } from "./pages/AdminSettingsPage";
import { DashboardPage } from "./pages/DashboardPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { FeatureExtractionPage } from "./pages/FeatureExtractionPage";
import { LandingPage } from "./pages/LandingPage";
import { ModelsEvaluationPage } from "./pages/ModelsEvaluationPage";
import { PredictExplainPage } from "./pages/PredictExplainPage";
import { UploadPreprocessPage } from "./pages/UploadPreprocessPage";
import { api } from "./services/api";

export default function App() {
  const [showLanding, setShowLanding] = useState(true);
  const [activeTab, setActiveTab] = useState<NavKey>("dashboard");
  const [modelStatus, setModelStatus] = useState("Checking backend…");
  const [selectedSource, setSelectedSource] = useState<{
    recording_id?: string;
    sample_id?: string;
    label: string;
  }>({ sample_id: "demo_sample_ad_01.edf", label: "demo_sample_ad_01.edf" });

  const { user, authenticated, login, logout } = useAuth();

  useEffect(() => {
    api.health()
      .then((h) => {
        setModelStatus(
          h.model_loaded ? `Ready · ${h.selected_model || h.model_version}` : "Untrained"
        );
      })
      .catch(() => setModelStatus("API offline"));
  }, [activeTab, showLanding]);

  if (showLanding) {
    return (
      <LandingPage
        onEnterWorkbench={(tab = "dashboard") => {
          setActiveTab(tab);
          setShowLanding(false);
        }}
      />
    );
  }

  return (
    <DashboardLayout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      onBackHome={() => setShowLanding(true)}
      user={user}
      authenticated={authenticated}
      modelStatus={modelStatus}
    >
      {activeTab === "dashboard" && <DashboardPage onNavigate={setActiveTab} />}
      {activeTab === "preprocess" && (
        <UploadPreprocessPage
          selectedSource={selectedSource}
          onSelectSource={setSelectedSource}
        />
      )}
      {activeTab === "features" && <FeatureExtractionPage selectedSource={selectedSource} />}
      {activeTab === "models" && <ModelsEvaluationPage />}
      {activeTab === "predict" && (
        <PredictExplainPage
          selectedSource={selectedSource}
          onSelectSource={setSelectedSource}
        />
      )}
      {activeTab === "experiments" && <ExperimentsPage />}
      {activeTab === "admin" && (
        <AdminSettingsPage
          user={user}
          authenticated={authenticated}
          onLogin={login}
          onLogout={logout}
        />
      )}
    </DashboardLayout>
  );
}
