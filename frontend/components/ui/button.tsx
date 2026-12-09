import type { ButtonHTMLAttributes } from "react";
export function Button({
  variant,
  size,
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: string;
  size?: string;
}) {
  return (
    <button
      className={[
        "inline-flex items-center justify-center rounded-md font-medium",
        variant === "ghost" ? "" : "bg-primary text-primary-foreground",
        size === "icon" ? "size-9" : "px-4 py-2",
        className,
      ].join(" ")}
      {...props}
    />
  );
}
