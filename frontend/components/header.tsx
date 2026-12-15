"use client"

import Link from "next/link"
import Image from "next/image"
import { ThemeToggle } from "@/components/theme-toggle"

export function Header() {
  return (
    <header className="fixed top-0 left-0 right-0 z-50 border-b border-border/50 bg-background/80 backdrop-blur-xl">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex h-16 items-center justify-between">
          
          {/* Logo */}
          <Link href="/" className="flex items-center gap-2">
            <Image
              src="/floorplan3d-logo.svg"
              alt="FloorPlan3D"
              width={148}
              height={40}
              priority
            />
          </Link>

          {/* Theme Toggle Only */}
          <ThemeToggle />

        </div>
      </div>
    </header>
  )
}
