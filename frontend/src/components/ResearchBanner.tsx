import { AlertTriangle } from "lucide-react";

export function ResearchBanner() {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-400/25 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
      <div className="flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
        <span className="rounded bg-amber-500/20 px-2 py-0.5 font-semibold tracking-wide text-amber-300">
          ACADEMIC RESEARCH PROTOTYPE
        </span>
        <span>
          Experimental research output only. Not a medical diagnostic device and must not replace clinical assessment.
        </span>
      </div>
      <span className="text-amber-300/80">Participant-level leakage-aware pipeline</span>
    </div>
  );
}
