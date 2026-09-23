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
try {
  const t = localStorage.getItem("dscp-theme");
  if (t) document.documentElement.setAttribute("data-theme", t);
} catch {
  /* storage unavailable: dark, the default */
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
