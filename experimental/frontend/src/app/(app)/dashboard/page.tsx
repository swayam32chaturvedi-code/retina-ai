"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
export default function Dashboard() {
  const [h, setH] = useState<{ model_available: boolean } | null>(null), [err, setErr] = useState("");
  useEffect(() => { api<{ model_available: boolean }>("/api/health").then(setH).catch(() => setErr("Cannot reach the API. Start the backend first.")); }, []);
  return (
    <div className="space-y-4">
      <h1 className="font-display text-3xl">Dashboard</h1>
      {err && <p role="alert" className="text-sm text-red-700">{err}</p>}
      {h && <p className="text-sm">{h.model_available ? "The trained model is loaded and ready." : "No trained model found. Put best.pt in the models folder."}</p>}
      <Link href="/analyze" className="btn">Analyze an image</Link>
    </div>
  );
}
