import Link from "next/link";
export default function Landing() {
  return (
    <main className="mx-auto grid min-h-screen max-w-6xl items-center gap-12 px-6 py-16 md:grid-cols-2">
      <div>
        <p className="mb-4 text-sm text-teal">Student project · APTOS 2019 · EfficientNetB0</p>
        <h1 className="font-display text-5xl leading-tight">See what a model sees in a retina photo.</h1>
        <p className="mt-5 max-w-md text-lg text-ink/80">Upload a fundus image and get a diabetic retinopathy grade from five classes, with a Grad-CAM map of the regions that drove it.</p>
        <div className="mt-8 flex gap-3"><Link href="/login" className="btn">Sign in to analyze</Link><Link href="/login" className="rounded-md border border-line px-4 py-2 text-sm">Create account</Link></div>
        <p className="mt-8 max-w-md text-sm text-ink/70">For learning only. It is not a medical device and must not be used to diagnose or treat anyone.</p>
      </div>
      <div aria-hidden className="mx-auto aspect-square w-full max-w-md rounded-full"
        style={{ background: "radial-gradient(circle at 36% 40%, rgba(15,118,110,.55) 0 7%, transparent 8%), radial-gradient(circle at 62% 58%, rgba(194,65,12,.45) 0 9%, transparent 10%), radial-gradient(circle at 50% 50%, #d98a4a 0 55%, #a8501f 85%, #10272b 86%)" }} />
    </main>
  );
}
