"use client";

import { useState, type RefObject } from "react";

/** Put `text` on the clipboard, and say whether it got there.
 *
 *  `navigator.clipboard` exists only on a secure origin, and a coordinator is
 *  plain HTTP on a campus address by default, where it is undefined. Copying
 *  through a selection still works there. The button used to say Copied
 *  whatever happened, and somebody pasted what was on their clipboard before
 *  into a terminal instead of the command (U10). */
async function copy(text: string): Promise<boolean> {
  if (window.isSecureContext && navigator.clipboard) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Refused (no permission, the page not focused): try the other way.
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  let done = false;
  try {
    done = document.execCommand("copy");
  } catch {
    done = false;
  }
  area.remove();
  return done;
}

/** Copy, or, where the browser will not, select the text for the person to
 *  copy themselves and say so. */
export function CopyButton({ text, target }: { text: string; target: RefObject<HTMLElement | null> }) {
  const [said, setSaid] = useState<"" | "copied" | "selected">("");
  return (
    <button
      type="button"
      className="btn btn-ghost shrink-0"
      onClick={async () => {
        const done = await copy(text);
        const node = target.current;
        const selection = window.getSelection();
        if (!done && node && selection) {
          const range = document.createRange();
          range.selectNodeContents(node);
          selection.removeAllRanges();
          selection.addRange(range);
        }
        setSaid(done ? "copied" : "selected");
        window.setTimeout(() => setSaid(""), done ? 1600 : 4000);
      }}
    >
      {said === "copied" ? "Copied" : said === "selected" ? "Selected: copy it" : "Copy"}
    </button>
  );
}
