"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
type M = { accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number; quadratic_weighted_kappa: number;
  per_class: Record<string, { precision: number; sensitivity: number; f1: number; support: number }>; confusion_matrix: number[][] };
export default function Performance() {
  const [m, setM] = useState<M | null | undefined>(undefined), [err, setErr] = useState("");
  useEffect(() => { api<{ test_metrics: M | null }>("/api/model-info").then(d => setM(d.test_metrics)).catch(e => setErr(e.message)); }, []);
  const classes = m ? Object.keys(m.per_class) : [];
  const top: [string, number][] = m ? [["Accuracy", m.accuracy], ["Macro F1", m.macro_f1], ["Quadratic weighted kappa", m.quadratic_weighted_kappa]] : [];
  return (
    <div className="space-y-6">
      <h1 className="font-display text-3xl">Model performance</h1>
      {err && <p role="alert" className="text-sm text-red-700">{err}</p>}
      {m === null && <p className="text-sm">No test results found. Put test_metrics.json next to best.pt in the models folder.</p>}
      {m && <>
        <p className="text-sm">Measured on held-out test images. Severe and Proliferative DR have few examples, so their scores are less certain.</p>
        <dl className="grid gap-4 sm:grid-cols-3">{top.map(([k, v]) => <div key={k} className="rounded-md border border-line bg-white p-4"><dt className="text-sm">{k}</dt><dd className="font-display text-3xl">{v.toFixed(3)}</dd></div>)}</dl>
        <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr><th className="py-2">Class</th><th>Precision</th><th>Sensitivity</th><th>F1</th><th>Images</th></tr></thead>
          <tbody>{classes.map(c => { const p = m.per_class[c]; return <tr key={c} className="border-t border-line"><td className="py-2">{c}</td><td>{p.precision.toFixed(2)}</td><td>{p.sensitivity.toFixed(2)}</td><td>{p.f1.toFixed(2)}</td><td>{p.support}</td></tr>; })}</tbody></table></div>
        <div className="overflow-x-auto"><p className="mb-2 text-sm">Confusion matrix (rows are true grade, columns are predicted)</p>
          <table className="text-center text-sm"><thead><tr><th />{classes.map(c => <th key={c} className="px-3 py-1 font-normal">{c}</th>)}</tr></thead>
            <tbody>{m.confusion_matrix.map((row, i) => { const t = row.reduce((a, b) => a + b, 0) || 1; return <tr key={i}><th className="pr-3 text-left font-normal">{classes[i]}</th>
              {row.map((v, j) => <td key={j} className="px-3 py-2" style={{ background: `rgba(15,118,110,${(v / t) * 0.85})`, color: v / t > 0.5 ? "#fff" : undefined }}>{v}</td>)}</tr>; })}</tbody></table></div></>}
    </div>
  );
}
