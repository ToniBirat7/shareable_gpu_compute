import type { Config } from "tailwindcss";

/* Tailwind carries layout and spacing only. Every colour, radius and type
 * decision lives in `app/globals.css` as a custom property, and components
 * reach them through arbitrary values: `text-[var(--ink-2)]`.
 *
 * Deliberately not mirrored into the theme here. Two declarations of one palette
 * drift, and the CSS file is the one a designer can read end to end. */
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  // `.overline` is the design system's label style (globals.css). Tailwind also
  // has an `overline` utility - text-decoration: overline - and generated it for
  // every label, drawing a rule above each one.
  blocklist: ["overline"],
  theme: { extend: {} },
  plugins: [],
};

export default config;
