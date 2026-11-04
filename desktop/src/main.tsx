import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/ibm-plex-mono/600.css";
import "@fontsource/space-grotesk/500.css";
import "@fontsource/space-grotesk/600.css";
import "@dash/app/globals.css";
import "./desktop.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";

// Before first paint, as the dashboard's ThemeScript does - here as module code,
// because the app's content security policy allows no inline script.
// With no choice made, the system's own setting decides (U25).
let theme: string | null = null;
try {
  theme = localStorage.getItem("dscp-theme");
} catch {
  /* storage unavailable: the system's setting */
}
if (!theme && window.matchMedia?.("(prefers-color-scheme: light)").matches) theme = "light";
if (theme) document.documentElement.setAttribute("data-theme", theme);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
