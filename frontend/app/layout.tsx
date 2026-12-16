import type React from "react";
import type { Metadata, Viewport } from "next";
import "./globals.css";

// The proxy issues a fresh CSP nonce for each response, including Next's scripts.
export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "FloorPlan3D | Your spatial studio",
  description:
    "Turn a floor plan into a 3D model. Review labels, refine dimensions, and explore your space from a new perspective.",
  keywords: [
    "floor plan",
    "3D model",
    "architecture",
    "segmentation",
    "OBJ export",
  ],
};
export const viewport: Viewport = {
  themeColor: "#f6f5f0",
  width: "device-width",
  initialScale: 1,
};
export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">{children}</body>
    </html>
  );
}
