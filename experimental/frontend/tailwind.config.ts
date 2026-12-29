import type { Config } from "tailwindcss";
export default {
  content: ["./src/**/*.{ts,tsx}"],
  theme: { extend: { colors: { ink: "#10272b", paper: "#f5f7f6", line: "#d5dedc", teal: { DEFAULT: "#0f766e", dark: "#0b5a54" } },
    fontFamily: { display: ["Georgia", "Cambria", "serif"] } } },
} satisfies Config;
