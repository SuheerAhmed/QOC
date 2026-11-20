import { useEffect, useRef, useState } from "react";

type Props = {
  value: number;
  /** Appended after the number, e.g. "%" */
  suffix?: string;
  durationMs?: number;
  decimals?: number;
  className?: string;
};

/** Count-up once on mount. Skips animation when prefers-reduced-motion. */
export default function AnimatedNumber({
  value,
  suffix = "",
  durationMs = 700,
  decimals = 0,
  className,
}: Props) {
  const [display, setDisplay] = useState(0);
  const fromRef = useRef(0);
  const started = useRef(false);

  useEffect(() => {
    const reduce =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduce) {
      setDisplay(value);
      fromRef.current = value;
      return;
    }
    // Only animate the first paint of this instance (page load), not every refresh tick.
    if (started.current && Math.abs(value - fromRef.current) < 1e-9) return;
    started.current = true;
    const from = fromRef.current;
    const to = value;
    const start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      // easeOutCubic — one rAF loop, no layout thrash beyond text update
      const e = 1 - Math.pow(1 - t, 3);
      const next = from + (to - from) * e;
      setDisplay(next);
      if (t < 1) raf = requestAnimationFrame(tick);
      else fromRef.current = to;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, durationMs]);

  const text =
    decimals > 0 ? display.toFixed(decimals) : String(Math.round(display));

  return (
    <span className={className}>
      {text}
      {suffix}
    </span>
  );
}
