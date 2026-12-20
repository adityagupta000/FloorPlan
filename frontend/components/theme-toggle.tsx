"use client";

import { useEffect, useRef, useState } from "react";
import { Moon, Sun } from "lucide-react";

type ViewTransitionDocument = Document & {
  startViewTransition?: (update: () => void) => {
    ready: Promise<void>;
    finished: Promise<void>;
  };
};

let transitionInProgress = false;

export function ThemeToggle() {
  const [dark, setDark] = useState(false);
  const busy = useRef(false);
  const button = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const saved = localStorage.getItem("theme");
    const preferred = saved === "dark" || (!saved && matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.classList.toggle("dark", preferred);
    setDark(preferred);
    const observer = new MutationObserver(() => setDark(document.documentElement.classList.contains("dark")));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  const toggle = () => {
    if (busy.current || transitionInProgress) return;
    const next = !document.documentElement.classList.contains("dark");
    const apply = () => {
      document.documentElement.classList.toggle("dark", next);
      localStorage.setItem("theme", next ? "dark" : "light");
      setDark(next);
    };
    const transitionDocument = document as ViewTransitionDocument;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches || navigator.hardwareConcurrency <= 4 || !transitionDocument.startViewTransition) {
      apply();
      return;
    }
    const rect = button.current?.getBoundingClientRect();
    if (!rect) {
      apply();
      return;
    }
    const x = rect.left + rect.width / 2;
    const y = rect.top + rect.height / 2;
    const radius = Math.max(
      Math.hypot(x, y), Math.hypot(innerWidth - x, y),
      Math.hypot(x, innerHeight - y), Math.hypot(innerWidth - x, innerHeight - y),
    );
    busy.current = true;
    transitionInProgress = true;
    try {
      const transition = transitionDocument.startViewTransition(apply);
      void transition.ready.then(() => {
        document.documentElement.animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
          { duration: 450, easing: "ease-out", pseudoElement: "::view-transition-new(root)" },
        );
      }).catch(() => {}).finally(() => {
        const clear = () => {
          busy.current = false;
          transitionInProgress = false;
        };
        void transition.finished.then(clear, clear);
      });
    } catch {
      busy.current = false;
      transitionInProgress = false;
      apply();
    }
  };

  return (
    <button ref={button} type="button" className="theme-toggle" onClick={toggle}
      aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
      title={dark ? "Light theme" : "Dark theme"}>
      {dark ? <Sun size={19} aria-hidden="true" /> : <Moon size={19} aria-hidden="true" />}
    </button>
  );
}
