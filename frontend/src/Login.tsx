import { useEffect, useRef, useState, type MouseEvent } from "react";
import { apiFetch, withBase } from "./publicPath";

type FieldDot = { bx: number; by: number; z: number; accent: boolean };

function LoginHero() {
  const rootRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rafRef = useRef<number | null>(null);
  const targetRef = useRef({ x: 0.62, y: 0.42, active: false });
  const currentRef = useRef({ x: 0.62, y: 0.42, active: 0 });
  const dotsRef = useRef<FieldDot[]>([]);
  const sizeRef = useRef({ w: 0, h: 0, dpr: 1 });

  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const canvas = canvasRef.current;
    const root = rootRef.current;
    if (!canvas || !root) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dots: FieldDot[] = [];
    for (let i = 0; i < 88; i++) {
      const t = i / 88;
      dots.push({
        bx: 0.08 + Math.random() * 0.84,
        by: 0.08 + Math.random() * 0.84,
        z: 0.12 + Math.random() * 0.88,
        accent: t > 0.86 && Math.random() > 0.5,
      });
    }
    dotsRef.current = dots;

    const resize = () => {
      const r = root.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      sizeRef.current = { w: r.width, h: r.height, dpr };
      canvas.width = Math.max(1, Math.floor(r.width * dpr));
      canvas.height = Math.max(1, Math.floor(r.height * dpr));
      canvas.style.width = `${r.width}px`;
      canvas.style.height = `${r.height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(root);

    if (reduce) {
      const { w, h } = sizeRef.current;
      ctx.clearRect(0, 0, w, h);
      for (const d of dots) {
        ctx.beginPath();
        ctx.fillStyle = d.accent ? "rgba(238, 39, 34, 0.45)" : "rgba(230, 238, 255, 0.35)";
        ctx.arc(d.bx * w, d.by * h, 0.7 + d.z * 1.6, 0, Math.PI * 2);
        ctx.fill();
      }
      return () => ro.disconnect();
    }

    const started = performance.now();
    const tick = (now: number) => {
      const t = targetRef.current;
      const c = currentRef.current;
      if (t.active) {
        c.x += (t.x - c.x) * 0.08;
        c.y += (t.y - c.y) * 0.08;
        c.active += (1 - c.active) * 0.045;
      } else {
        c.active += (0 - c.active) * 0.035;
      }
      root.style.setProperty("--spot", c.active.toFixed(3));
      const { w, h } = sizeRef.current;
      if (w < 1 || h < 1) {
        rafRef.current = window.requestAnimationFrame(tick);
        return;
      }
      const elapsed = now - started;
      const idlePx = Math.sin(elapsed * 0.00034) * 0.72;
      const idlePy = Math.cos(elapsed * 0.00027) * 0.58;
      const mx = c.x * w;
      const my = c.y * h;
      const cursorPx = (c.x - 0.5) * 2;
      const cursorPy = (c.y - 0.5) * 2;
      const hover = c.active * c.active * (3 - 2 * c.active);
      ctx.clearRect(0, 0, w, h);
      for (const d of dotsRef.current) {
        const depth = d.z;
        const idleShift = 16 + depth * 28;
        const hoverShift = 28 + depth * 48;
        let x = d.bx * w - idlePx * idleShift * depth - cursorPx * hoverShift * depth * hover;
        let y = d.by * h - idlePy * idleShift * depth - cursorPy * hoverShift * depth * hover;
        const dist = Math.hypot(x - mx, y - my);
        const influence = hover * Math.max(0, 1 - dist / 170);
        if (influence > 0) {
          x += (mx - x) * influence * 0.08 * depth;
          y += (my - y) * influence * 0.08 * depth;
        }
        const r = 0.55 + depth * 2.05 + influence * 1.1;
        ctx.beginPath();
        ctx.fillStyle = d.accent
          ? `rgba(238, 39, 34, ${(0.2 + depth * 0.38 + influence * 0.32).toFixed(3)})`
          : `rgba(230, 238, 255, ${((0.11 + depth * 0.4 + influence * 0.45) * (0.78 + hover * 0.28)).toFixed(3)})`;
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      rafRef.current = window.requestAnimationFrame(tick);
    };
    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      ro.disconnect();
      if (rafRef.current != null) window.cancelAnimationFrame(rafRef.current);
    };
  }, []);

  function onMove(e: MouseEvent<HTMLElement>) {
    const el = rootRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return;
    targetRef.current = {
      x: (e.clientX - r.left) / r.width,
      y: (e.clientY - r.top) / r.height,
      active: true,
    };
  }

  return (
    <section
      ref={rootRef}
      className="sign-in-hero"
      style={{ ["--spot" as string]: "0" }}
      onMouseMove={onMove}
      onMouseLeave={() => {
        targetRef.current = { ...targetRef.current, active: false };
      }}
    >
      <div className="mis-hero-glow mis-hero-glow-a" />
      <div className="mis-hero-glow mis-hero-glow-b" />
      <div className="mis-hero-grid" />
      <canvas ref={canvasRef} className="mis-hero-field" />
      <div className="sign-in-hero-copy">
        <div className="mis-hero-brand">
          <img
            className="mis-hero-mark"
            src={withBase("/brand/bank-alfalah-mark.svg")}
            alt="Bank Alfalah"
            width={48}
            height={48}
            decoding="async"
          />
          <span className="mis-hero-product">QOC</span>
        </div>
        <h1 className="mis-hero-title">Quality evaluation you can trust</h1>
        <p className="mis-hero-sub">
          AI scores Urdu contact-centre calls and prepares the findings for review.
        </p>
      </div>
    </section>
  );
}

export default function Login({ onDone }: { onDone: (role: string, name: string) => void }) {
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  return (
    <div className="sign-in">
      <div className="sign-in-shell">
        <form
          className="card sign-in-card"
          onSubmit={async (e) => {
            e.preventDefault();
            setErr(null);
            setBusy(true);
            try {
              const res = await apiFetch("/api/access/login", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ name, password }),
              });
              const data = await res.json().catch(() => ({}));
              if (!res.ok) {
                setErr(data.detail || "Name or password is wrong");
                return;
              }
              onDone(String(data.role || "reviewer"), String(data.name || name));
            } finally {
              setBusy(false);
            }
          }}
        >
          <p className="eyebrow">QOC</p>
          <h2>Sign in</h2>
          <p className="muted sign-in-lead">Use your QOC account to upload and review calls.</p>
          <label className="field">
            <span>Username</span>
            <input
              name="username"
              autoComplete="username"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
          <label className="field">
            <span>Password</span>
            <input
              name="password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>
          {err ? <p className="error">{err}</p> : null}
          <button className="run" type="submit" disabled={busy}>
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
        <LoginHero />
      </div>
    </div>
  );
}
