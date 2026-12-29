"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { supabase } from "@/lib/supabase";
const links = [["dashboard", "Dashboard"], ["analyze", "Analyze image"], ["history", "History"], ["performance", "Model performance"], ["settings", "Settings"]];
export default function Shell({ children }: { children: React.ReactNode }) {
  const router = useRouter(), path = usePathname();
  const [ready, setReady] = useState(false);
  useEffect(() => { supabase.auth.getSession().then(({ data }) => data.session ? setReady(true) : router.replace("/login")); }, [router]);
  if (!ready) return <p className="p-8 text-sm">Checking your session…</p>;
  return (
    <div className="min-h-screen md:grid md:grid-cols-[220px_1fr]">
      <nav className="flex flex-wrap gap-1 border-b border-line bg-white p-3 md:flex-col md:border-b-0 md:border-r">
        <span className="px-3 py-2 font-display text-xl">Retina AI</span>
        {links.map(([h, t]) => <Link key={h} href={`/${h}`} className={`rounded-md px-3 py-2 text-sm ${path === `/${h}` ? "bg-teal text-white" : "hover:bg-paper"}`}>{t}</Link>)}
      </nav>
      <main className="mx-auto w-full max-w-4xl p-6">{children}
        <p className="mt-10 text-xs text-ink/60">Educational use only. Not a medical diagnosis.</p></main>
    </div>
  );
}
