// Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
// SPDX-License-Identifier: GPL-3.0-or-later
import { AAStudySection } from "./components/AAStudySection";
import { AblationStudySection } from "./components/AblationStudySection";
import { DifficultyAgreementSection } from "./components/DifficultyAgreementSection";
import { DocsAndQuickstart } from "./components/DocsAndQuickstart";
import { EfficacyProtocolSection } from "./components/EfficacyProtocolSection";
import { Footer } from "./components/Footer";
import { Hero } from "./components/Hero";
import { Navbar } from "./components/Navbar";
import { TrackScores } from "./components/TrackScores";
import { useLeaderboard } from "./hooks/useLeaderboard";

export default function App() {
  const data = useLeaderboard();

  if (!data) {
    return (
      <div className="font-mono-num flex min-h-screen items-center justify-center text-xs text-slate-500">
        Loading benchmark data…
      </div>
    );
  }
  return (
    <div className="min-h-screen bg-white text-ink">
      <Navbar paper={data.paper} />
      <main>
        <Hero data={data} />
        <TrackScores data={data} />
        <EfficacyProtocolSection docsUrl={data.paper.docs_url} />
        <AblationStudySection ablations={data.ablations} docsUrl={data.paper.docs_url} />
        <AAStudySection />
        <DifficultyAgreementSection tracks={data.tracks} />
        <DocsAndQuickstart paper={data.paper} />
      </main>
      <Footer paper={data.paper} />
    </div>
  );
}
