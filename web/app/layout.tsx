import type { Metadata, Viewport } from "next";
import { Schibsted_Grotesk } from "next/font/google";
import "./globals.css";

const text = Schibsted_Grotesk({ subsets: ["latin"], variable: "--face" });

export const metadata: Metadata = {
  title: "Coup",
  description: "Play Coup against bots.",
};
export const viewport: Viewport = { themeColor: "#0f0b09", width: "device-width", initialScale: 1 };

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en" className={text.variable}><body>{children}</body></html>;
}
