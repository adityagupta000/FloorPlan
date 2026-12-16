export function Footer() {
  return (
    <footer className="studio-footer">
      <span>
        FloorPlan3D <span className="footer-divider">/</span> From lines to
        living spaces.
      </span>
      <span>
        Made for a closer look.{" "}
        <span className="footer-divider">© {new Date().getFullYear()}</span>
      </span>
    </footer>
  );
}
