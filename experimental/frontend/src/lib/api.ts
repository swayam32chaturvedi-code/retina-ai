import { supabase } from "./supabase";
const BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export type Result = { label: string; confidence: number; probabilities: Record<string, number>; saved?: boolean; overlay_png_base64?: string };
export async function api<T>(path: string, file?: File): Promise<T> {
  const { data } = await supabase.auth.getSession();
  const headers: Record<string, string> = data.session ? { Authorization: `Bearer ${data.session.access_token}` } : {};
  let body: FormData | undefined;
  if (file) { body = new FormData(); body.append("file", file); }
  const r = await fetch(BASE + path, { method: file ? "POST" : "GET", headers, body });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Request failed (${r.status})`);
  return r.json();
}
