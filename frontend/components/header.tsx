"use client"

import Link from "next/link"
import Image from "next/image"
import { ThemeToggle } from "@/components/theme-toggle"

export function Header() {
  return (
    <header className="sticky top-0 z-50 border-b border-border bg-background/95 backdrop-blur">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="flex h-16 items-center justify-between">
          <Link href="/" className="flex items-center gap-2">
            <Image
              src="/floorplan3d-logo.svg"
              alt="FloorPlan3D"
              width={148}
              height={40}
              priority
            />
          </Link>
          <ThemeToggle />
        </div>
      </div>
    </header>
  )
}
