import Link from "next/link";
import { Box, ArrowUpRight } from "lucide-react";
import { ThemeToggle } from "./theme-toggle";

export function Header() {
  return (
    <header className="studio-header">
      <div className="studio-header-inner">
        <Link href="/" className="studio-brand" aria-label="FloorPlan3D home">
          <span className="brand-symbol">
            <Box size={24} strokeWidth={1.4} />
          </span>
          <span>
            floorplan<span className="brand-suffix">3D</span>
          </span>
        </Link>
        <span className="header-caption">
          A little perspective changes everything.
        </span>
        <div className="header-actions">
          <ThemeToggle />
          <a href="#workflow" className="header-workspace">
            Your workspace <ArrowUpRight size={16} />
          </a>
        </div>
      </div>
    </header>
  );
}
