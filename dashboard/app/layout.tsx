import type { Metadata } from "next";
import { IBM_Plex_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";
import { Live } from "@/components/live";
import { OperatorLink } from "@/components/operator";
import { Rail, RailStrip } from "@/components/rail";
import { ThemeScript, ThemeToggle } from "@/components/theme";
import { Transport } from "@/components/transport";

/* IBM Plex Mono carries the interface and every figure on it. A monospaced UI
   is a deliberate choice for a console: node ids, layer ranges, ports and
   balances all have to line up in a column, and a proportional face makes a
   table of them jitter as it updates. Space Grotesk is the single contrasting
   voice and appears only on page titles and the mark. */
const mono = IBM_Plex_Mono({
  subsets: ["latin"],
  variable: "--font-ui",
  weight: ["400", "500", "600"],
  display: "swap",
});
const data = IBM_Plex_Mono({
  subsets: ["latin"],
  variable: "--font-data",
  weight: ["400", "500", "600"],
  display: "swap",
});
const display = Space_Grotesk({
  subsets: ["latin"],
  variable: "--font-display",
  weight: ["500", "600"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "DSCP - shared compute",
  description:
    "Pooled GPUs across a department: who is online, what they are training, and who is owed what.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${mono.variable} ${data.variable} ${display.variable}`}
    >
      <head>
        <ThemeScript />
      </head>
      <body className="min-h-screen antialiased">
        <OperatorLink />
        <Live />
        <a href="#main" className="skip">Skip to content</a>
        <div className="flex min-h-screen">
          <Rail />
          <div className="flex min-w-0 flex-1 flex-col">
            <header className="sticky top-0 z-30 flex h-11 items-center justify-between gap-4 border-b border-[var(--line)] bg-[var(--bg)]/85 px-4 backdrop-blur-xl lg:px-6">
              <span className="overline truncate">
                <span className="md:hidden">DSCP &middot; shared compute</span>
                <span className="hidden md:inline">
                  Decentralized Shareable Compute Protocol &middot; training and inference across lab
                  machines and student laptops
                </span>
              </span>
              <span className="flex shrink-0 items-center gap-2">
                <Transport />
                <ThemeToggle />
              </span>
            </header>
            <RailStrip />
            <main id="main" tabIndex={-1} className="min-w-0 flex-1">{children}</main>
          </div>
        </div>
      </body>
    </html>
  );
}
