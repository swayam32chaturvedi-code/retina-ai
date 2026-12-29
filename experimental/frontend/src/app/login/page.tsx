"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { configured, supabase } from "@/lib/supabase";
export default function Login() {
  const router = useRouter();
  const [email, setEmail] = useState(""), [password, setPassword] = useState("");
  const [msg, setMsg] = useState(""), [busy, setBusy] = useState(false);
  async function go(mode: "in" | "up") {
    setBusy(true); setMsg("");
    const { error, data } = mode === "in" ? await supabase.auth.signInWithPassword({ email, password }) : await supabase.auth.signUp({ email, password });
    setBusy(false);
    if (error) return setMsg(error.message);
    if (data.session) router.push("/dashboard"); else setMsg("Check your email to confirm your account, then sign in.");
  }
  return (
    <main className="mx-auto flex min-h-screen max-w-sm flex-col justify-center gap-4 px-6">
      <h1 className="font-display text-3xl">Sign in</h1>
      {!configured && <p role="alert" className="rounded-md border border-line bg-white p-3 text-sm">Supabase is not configured. Add your keys to frontend/.env.local.</p>}
      <label className="text-sm">Email<input className="field mt-1" type="email" value={email} onChange={e => setEmail(e.target.value)} /></label>
      <label className="text-sm">Password<input className="field mt-1" type="password" minLength={8} value={password} onChange={e => setPassword(e.target.value)} /></label>
      {msg && <p role="alert" className="text-sm text-red-700">{msg}</p>}
      <button className="btn" disabled={busy || !configured} onClick={() => go("in")}>Sign in</button>
      <button className="text-sm underline" disabled={busy || !configured} onClick={() => go("up")}>Create account</button>
    </main>
  );
}
