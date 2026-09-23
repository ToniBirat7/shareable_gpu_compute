import type { Config } from "tailwindcss";

// Layout and spacing only, as in the dashboard: every colour and radius is a
// custom property in `dashboard/app/globals.css`. The dashboard's components
// are scanned too, because the desktop renders them.
const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}", "../dashboard/components/**/*.{ts,tsx}"],
  // `.overline` is the design system's label style (globals.css). Tailwind also
  // has an `overline` utility - text-decoration: overline - and generated it for
  // every label, drawing a rule above each one.
  blocklist: ["overline"],
  theme: { extend: {} },
  plugins: [],
};

export default config;
