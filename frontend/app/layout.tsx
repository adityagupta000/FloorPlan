import type React from "react"
import type { Metadata, Viewport } from "next"
import { headers } from "next/headers"
import "./globals.css"


export const metadata: Metadata = {
  title: "FloorPlan3D | AI-Powered Floor Plan to 3D Converter",
  description:
    "Transform your 2D floor plans into detailed 3D models through a reviewable segmentation workflow using advanced AI segmentation. Perfect for architects, designers, and real estate professionals.",
  keywords: ["floor plan", "3D model", "architecture", "AI", "segmentation", "OBJ export"],
    generator: 'v0.app'
}

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#141414" },
  ],
  width: "device-width",
  initialScale: 1,
}

export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  const nonce = (await headers()).get("x-nonce") ?? undefined

  return (
    <html lang="en" suppressHydrationWarning>
      <body className="font-sans antialiased">
        {/* Script to prevent flash of wrong theme */}
        <script
          nonce={nonce}
          suppressHydrationWarning
          dangerouslySetInnerHTML={{
            __html: `
              (function() {
                const savedTheme = localStorage.getItem('theme');
                const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
                if (savedTheme === 'dark' || (!savedTheme && prefersDark)) {
                  document.documentElement.classList.add('dark');
                }
              })();
            `,
          }}
        />
        {children}
      </body>
    </html>
  )
}