"use client";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { supabase } from "@/lib/supabase";
export default function Settings() {
  const router = useRouter(), [email, setEmail] = useState("");
  useEffect(() => { supabase.auth.getUser().then(({ data }) => setEmail(data.user?.email ?? "")); }, []);
  return (
    <div className="space-y-4">
      <h1 className="font-display text-3xl">Settings</h1>
      <p className="text-sm">Signed in as {email}</p>
      <button className="btn" onClick={async () => { await supabase.auth.signOut(); router.push("/login"); }}>Sign out</button>
    </div>
  );
}
