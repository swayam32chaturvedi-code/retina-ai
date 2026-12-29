import "./globals.css";
export const metadata = { title: "Retina AI", description: "Educational diabetic retinopathy grading. Not for diagnosis." };
export default function Root({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
