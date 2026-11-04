"use client";

import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";

/** Runs before paint. Dark is the default here, so without this a reader who
 *  chose light gets a dark flash on every navigation. With no choice made, the
 *  system's own setting decides: a reader whose system is light was given dark
 *  regardless (U25). */
export function ThemeScript() {
  const js =
    `(function(){var t=null;try{t=localStorage.getItem('dscp-theme')}catch(e){}` +
    `if(!t&&window.matchMedia&&matchMedia('(prefers-color-scheme: light)').matches)t='light';` +
    `if(t)document.documentElement.setAttribute('data-theme',t)})()`;
  return <script dangerouslySetInnerHTML={{ __html: js }} />;
}

/** What the system prefers, when this browser holds no choice. */
function system(): "light" | "dark" {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

/** The stored choice. A browser that keeps no site data throws on any access
 *  to `localStorage`, and this runs in the header of every page: unguarded, it
 *  took the whole page down to "This page couldn't load". */
function stored(): "light" | "dark" | null {
  try {
    return localStorage.getItem("dscp-theme") as "light" | "dark" | null;
  } catch {
    return null;
  }
}

/** The browser's own bar (a phone's address bar, a tab's tint) in the page's
 *  ground, read from the token so it cannot drift from globals.css. */
function paintChrome() {
  const bg = getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
  let meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  if (!meta) {
    meta = document.createElement("meta");
    meta.name = "theme-color";
    document.head.appendChild(meta);
  }
  meta.content = bg;
}

export function ThemeToggle() {
  const [theme, setTheme] = useState<"light" | "dark" | null>(null);

  useEffect(() => {
    setTheme(stored() ?? system());
    paintChrome();
  }, []);

  const flip = () => {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    paintChrome();
    try {
      localStorage.setItem("dscp-theme", next);
    } catch {
      /* kept for this page only */
    }
  };

  return (
    <button
      onClick={flip}
      aria-label={theme === "light" ? "Use the dark theme" : theme === "dark" ? "Use the light theme" : "Change the theme"}
      className="focusable reach grid h-7 w-7 place-items-center rounded-[4px] border border-[var(--line)] bg-[var(--surface-2)] text-[var(--ink-3)] transition-colors hover:text-[var(--ink)]"
    >
      {theme === "light" ? <Moon size={13} strokeWidth={1.9} /> : <Sun size={13} strokeWidth={1.9} />}
    </button>
  );
}
