"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
type Row = { id: string; label: string; confidence: number; created_at: string };
export default function History() {
  const [rows, setRows] = useState<Row[] | null>(null), [err, setErr] = useState("");
  useEffect(() => { api<Row[]>("/api/history").then(setRows).catch(e => setErr(e.message)); }, []);
  return (
    <div className="space-y-4">
      <h1 className="font-display text-3xl">History</h1>
      {err && <p role="alert" className="text-sm text-red-700">{err}</p>}
      {rows?.length === 0 && <p className="text-sm">No analyses yet. Analyze an image and it will appear here.</p>}
      {rows && rows.length > 0 && <table className="w-full text-left text-sm"><thead><tr><th className="py-2">Date</th><th>Grade</th><th>Confidence</th></tr></thead>
        <tbody>{rows.map(r => <tr key={r.id} className="border-t border-line"><td className="py-2">{new Date(r.created_at).toLocaleString()}</td><td>{r.label}</td><td>{(r.confidence * 100).toFixed(1)}%</td></tr>)}</tbody></table>}
    </div>
  );
}
