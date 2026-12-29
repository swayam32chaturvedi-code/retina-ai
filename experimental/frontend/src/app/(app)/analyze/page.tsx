"use client";
import { useState } from "react";
import { api, Result } from "@/lib/api";
export default function Analyze() {
  const [file, setFile] = useState<File | null>(null), [res, setRes] = useState<Result | null>(null);
  const [cam, setCam] = useState(""), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  async function run() {
    if (!file) return;
    setBusy(true); setErr(""); setRes(null); setCam("");
    try {
      setRes(await api<Result>("/api/predict", file));
      setCam((await api<Result>("/api/gradcam", file)).overlay_png_base64 || "");
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  }
  return (
    <div className="space-y-5">
      <h1 className="font-display text-3xl">Analyze image</h1>
      <input aria-label="Retina image" type="file" accept="image/png,image/jpeg" onChange={e => setFile(e.target.files?.[0] ?? null)} className="field" />
      <button className="btn" disabled={!file || busy} onClick={run}>{busy ? "Analyzing…" : "Analyze image"}</button>
      {err && <p role="alert" className="text-sm text-red-700">{err}</p>}
      {res && (
        <section className="grid gap-6 md:grid-cols-2">
          <div>
            <p className="text-sm">Predicted grade</p>
            <p className="font-display text-3xl">{res.label}</p>
            <p className="mb-4 text-sm">Confidence {(res.confidence * 100).toFixed(1)}%. {res.saved ? "Saved to your history." : "Not saved."}</p>
            {Object.entries(res.probabilities).map(([k, v]) => (
              <div key={k} className="mb-2 text-sm"><div className="flex justify-between"><span>{k}</span><span>{(v * 100).toFixed(1)}%</span></div>
                <div className="h-2 rounded bg-line"><div className="h-2 rounded bg-teal" style={{ width: `${v * 100}%` }} /></div></div>))}
          </div>
          <div>
            {cam ? <img alt="Grad-CAM heatmap over the retina image" src={`data:image/png;base64,${cam}`} className="w-full rounded-md" /> : <p className="text-sm">Loading Grad-CAM…</p>}
            <p className="mt-2 text-xs">Warm areas influenced the model most. This shows model attention, not confirmed lesions.</p>
          </div>
        </section>)}
    </div>
  );
}
