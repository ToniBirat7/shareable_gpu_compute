"use client";

import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";

/** Runs before paint. Dark is the default here, so without this a reader who
 *  chose light gets a dark flash on every navigation. */
export function ThemeScript() {
  const js =
    `(function(){try{var t=localStorage.getItem('dscp-theme');` +
    `if(t)document.documentElement.setAttribute('data-theme',t)}catch(e){}})()`;
  return <script dangerouslySetInnerHTML={{ __html: js }} />;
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

export function ThemeToggle() {
  const [theme, setTheme] = useState<"light" | "dark" | null>(null);

  useEffect(() => {
    setTheme(stored() ?? "dark");
  }, []);

  const flip = () => {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("dscp-theme", next);
    } catch {
      /* kept for this page only */
    }
  };

  return (
    <button
      onClick={flip}
      aria-label="Toggle colour scheme"
      className="focusable grid h-7 w-7 place-items-center rounded-[4px] border border-[var(--line)] bg-[var(--surface-2)] text-[var(--ink-3)] transition-colors hover:text-[var(--ink)]"
    >
      {theme === "light" ? <Moon size={13} strokeWidth={1.9} /> : <Sun size={13} strokeWidth={1.9} />}
    </button>
  );
}
