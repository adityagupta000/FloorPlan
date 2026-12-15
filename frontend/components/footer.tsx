import Image from "next/image"

export function Footer() {
  return (
    <footer className="border-t border-border bg-card/50">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-5 sm:px-6">
        <Image
          src="/floorplan3d-logo.svg"
          alt="FloorPlan3D"
          width={118}
          height={32}
        />
        <p className="text-right text-xs text-muted-foreground">
          © {new Date().getFullYear()} FloorPlan3D
        </p>
      </div>
    </footer>
  )
}
