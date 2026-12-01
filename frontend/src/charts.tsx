import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

/** Token-aligned hex palette (matches index.css :root; SVG needs resolved colors). */
const AXIS = "#8590a6"; // --axis / --ink-400
const GRID = "#eceef2"; // --grid / --ink-100
const QACC = "#b0b7c6"; // --ink-300
const AI = "#283044"; // --ink-800
const BAR = "#d41f1c"; // --brand-600
export const DONUT = [
  "#283044", // ink-800
  "#d41f1c", // brand-600
  "#64708a", // ink-500
  "#2a78d6", // accent-2
  "#b45309", // warn
  "#b0b7c6", // ink-300
];

const tooltipStyle = {
  background: "#ffffff",
  border: "1px solid #eceef2",
  borderRadius: 10,
  color: "#283044",
  fontSize: 12,
  boxShadow: "0 1px 2px rgba(16, 24, 40, 0.04), 0 1px 3px rgba(16, 24, 40, 0.06)",
};

function useChartReady() {
  const [ready, setReady] = useState(false);
  const [motion, setMotion] = useState(true);
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (mq) setMotion(!mq.matches);
    const id = requestAnimationFrame(() => setReady(true));
    return () => cancelAnimationFrame(id);
  }, []);
  return { ready, motion };
}

/** Grouped vertical bars — short sample labels, full name in tooltip. */
export function DualScoreChart({
  data,
}: {
  data: { name: string; fullName: string; qacc: number; ai: number }[];
}) {
  const { ready, motion } = useChartReady();
  if (!ready) return <div style={{ height: 240 }} />;

  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 4 }} barGap={2} barCategoryGap="18%">
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis
          dataKey="name"
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          interval={0}
        />
        <YAxis
          domain={[0, 100]}
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={32}
        />
        <Tooltip
          contentStyle={tooltipStyle}
          cursor={{ fill: "rgba(15, 23, 42, 0.04)" }}
          labelFormatter={(_, payload) => {
            const row = payload?.[0]?.payload as { fullName?: string } | undefined;
            return row?.fullName || "";
          }}
          formatter={(value: number, name: string) => [`${value} / 100`, name]}
        />
        <Legend wrapperStyle={{ color: AXIS, fontSize: 12 }} iconType="circle" />
        <Bar
          dataKey="qacc"
          name="QACC"
          fill={QACC}
          radius={[4, 4, 0, 0]}
          maxBarSize={18}
          isAnimationActive={motion}
          animationDuration={650}
          animationBegin={40}
        />
        <Bar
          dataKey="ai"
          name="AI"
          fill={AI}
          radius={[4, 4, 0, 0]}
          maxBarSize={18}
          isAnimationActive={motion}
          animationDuration={650}
          animationBegin={120}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function MetricBarChart({
  data,
  color = BAR,
}: {
  data: { name: string; value: number; fullName?: string }[];
  color?: string;
}) {
  const { ready, motion } = useChartReady();
  if (!ready) return <div style={{ height: 220 }} />;

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis
          dataKey="name"
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          interval={0}
        />
        <YAxis
          allowDecimals={false}
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={28}
        />
        <Tooltip
          contentStyle={tooltipStyle}
          cursor={{ fill: "rgba(15, 23, 42, 0.04)" }}
          labelFormatter={(_, payload) => {
            const row = payload?.[0]?.payload as { fullName?: string; name?: string } | undefined;
            return row?.fullName || row?.name || "";
          }}
          formatter={(value: number) => [value, "Count"]}
        />
        <Bar
          dataKey="value"
          radius={[6, 6, 0, 0]}
          fill={color}
          maxBarSize={40}
          isAnimationActive={motion}
          animationDuration={650}
          animationBegin={60}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function MetricDonut({
  data,
}: {
  data: { name: string; value: number }[];
}) {
  const { ready, motion } = useChartReady();
  const total = data.reduce((s, d) => s + d.value, 0) || 1;
  if (!ready) return <div style={{ height: 200 }} />;

  return (
    <ResponsiveContainer width="100%" height={200}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          innerRadius={54}
          outerRadius={76}
          paddingAngle={2}
          stroke="#fff"
          strokeWidth={2}
          isAnimationActive={motion}
          animationDuration={700}
          animationBegin={40}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={DONUT[i % DONUT.length]} />
          ))}
        </Pie>
        <Tooltip
          contentStyle={tooltipStyle}
          formatter={(value: number, name: string) => [
            `${value} (${Math.round((value / total) * 100)}%)`,
            name,
          ]}
        />
      </PieChart>
    </ResponsiveContainer>
  );
}

/** Original QACC (x) vs AI (y); parity line y = x. */
export function ScoreScatterChart({
  data,
}: {
  data: { qacc: number; ai: number; label: string; delta: number }[];
}) {
  const { ready, motion } = useChartReady();
  if (!ready) return <div style={{ height: 260 }} />;

  return (
    <ResponsiveContainer width="100%" height={260}>
      <ScatterChart margin={{ top: 12, right: 16, bottom: 8, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis
          type="number"
          dataKey="qacc"
          name="QACC"
          domain={[0, 100]}
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          label={{
            value: "QACC",
            position: "insideBottom",
            offset: -2,
            fill: AXIS,
            fontSize: 11,
          }}
        />
        <YAxis
          type="number"
          dataKey="ai"
          name="AI"
          domain={[0, 100]}
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={36}
          label={{
            value: "AI",
            angle: -90,
            position: "insideLeft",
            fill: AXIS,
            fontSize: 11,
          }}
        />
        <ZAxis range={[60, 60]} />
        <ReferenceLine
          segment={[
            { x: 0, y: 0 },
            { x: 100, y: 100 },
          ]}
          stroke="#d5d9e2"
          strokeDasharray="4 4"
        />
        <Tooltip
          cursor={{ strokeDasharray: "3 3" }}
          content={({ active, payload }) => {
            if (!active || !payload?.length) return null;
            const row = payload[0]?.payload as {
              label?: string;
              qacc?: number;
              ai?: number;
              delta?: number;
            };
            return (
              <div style={{ ...tooltipStyle, padding: "8px 10px" }}>
                <div style={{ fontWeight: 650, marginBottom: 4 }}>{row.label}</div>
                <div>
                  QACC {row.qacc} · AI {row.ai}
                </div>
                <div>
                  Δ {row.delta != null && row.delta > 0 ? "+" : ""}
                  {row.delta}
                </div>
              </div>
            );
          }}
        />
        <Scatter data={data} fill={AI} isAnimationActive={motion} animationDuration={600} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function DimensionBars({
  dims,
}: {
  dims: { name: string; value: number }[];
}) {
  const { ready, motion } = useChartReady();
  const rows = dims.map((d) => ({
    ...d,
    short: d.name.length > 18 ? `${d.name.slice(0, 17)}…` : d.name,
  }));
  if (!ready) return <div style={{ height: Math.max(180, rows.length * 36) }} />;

  return (
    <ResponsiveContainer width="100%" height={Math.max(180, rows.length * 36)}>
      <BarChart layout="vertical" data={rows} margin={{ top: 0, right: 12, left: 8, bottom: 0 }}>
        <CartesianGrid stroke={GRID} horizontal={false} />
        <XAxis type="number" domain={[0, 100]} hide />
        <YAxis
          type="category"
          dataKey="short"
          width={120}
          tick={{ fill: AXIS, fontSize: 11 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip
          contentStyle={tooltipStyle}
          cursor={{ fill: "rgba(15, 23, 42, 0.04)" }}
          labelFormatter={(_, payload) => {
            const row = payload?.[0]?.payload as { name?: string } | undefined;
            return row?.name || "";
          }}
        />
        <Bar
          dataKey="value"
          fill={BAR}
          radius={[0, 5, 5, 0]}
          maxBarSize={12}
          isAnimationActive={motion}
          animationDuration={600}
        >
          {rows.map((_, i) => (
            <Cell key={i} fill={DONUT[i % DONUT.length]} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
