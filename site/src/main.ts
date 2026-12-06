import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/newsreader/400-italic.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./styles.css";
import { legend, paretoChart, resultsTable } from "./chart";
import { loadJson, type MbbDoc, type ProgramsDoc } from "./data";
import { Figure } from "./figure";
import { initMotion } from "./motion";
import { summarise } from "./summary";

initMotion();

async function main(): Promise<void> {
  const [programs, mbb] = await Promise.all([
    loadJson<ProgramsDoc>("/data/programs.json"),
    loadJson<MbbDoc>("/data/mbb.json"),
  ]);
  const root = document.getElementById("figure-root");
  if (root && programs.programs.length) {
    const fig = new Figure(root, programs.programs);
    fig.select(programs.programs[0]?.id ?? "chair");
    fig.startSpin();
  }
  const chart = document.getElementById("chart-root");
  if (chart) chart.append(paretoChart(mbb), legend(mbb));
  document.getElementById("table-root")?.append(resultsTable(mbb));
  const s = summarise(mbb, programs);
  const summary = document.getElementById("results-summary");
  if (summary) summary.textContent = s.text;
  const note = document.getElementById("chart-note");
  if (note) note.textContent = s.source;
}

main().catch((e: unknown) => {
  const summary = document.getElementById("results-summary");
  if (summary) summary.textContent = `Could not load the result files: ${String(e)}`;
});
