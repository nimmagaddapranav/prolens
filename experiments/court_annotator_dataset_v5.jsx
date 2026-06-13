import { useState, useRef, useCallback } from "react";

// ═══ Standard Badminton Court (meters) ═══
const C = {
  length: 13.40, widthD: 6.10, widthS: 5.18, sOff: 0.46,
  net: 6.70, shortSvcNear: 4.72, shortSvcFar: 8.68,
  longSvcNear: 0.76, longSvcFar: 12.64, cx: 3.05,
};

// ═══ All 32 annotatable points (Phase 0 exact) ═══
const ALL_POINTS = [
  { id: "near_left", label: "Near Baseline × Left Dbl", court: [0, 0], group: "corners" },
  { id: "near_right", label: "Near Baseline × Right Dbl", court: [C.widthD, 0], group: "corners" },
  { id: "near_center", label: "Near Baseline × Center", court: [C.cx, 0], group: "corners" },
  { id: "far_left", label: "Far Baseline × Left Dbl", court: [0, C.length], group: "corners" },
  { id: "far_right", label: "Far Baseline × Right Dbl", court: [C.widthD, C.length], group: "corners" },
  { id: "far_center", label: "Far Baseline × Center", court: [C.cx, C.length], group: "corners" },
  { id: "net_pole_left", label: "Net Pole Left", court: [0, C.net], group: "net_poles" },
  { id: "net_pole_right", label: "Net Pole Right", court: [C.widthD, C.net], group: "net_poles" },
  { id: "long_near_left", label: "Long Svc Near × Left Dbl", court: [0, C.longSvcNear], group: "long_svc_near" },
  { id: "long_near_right", label: "Long Svc Near × Right Dbl", court: [C.widthD, C.longSvcNear], group: "long_svc_near" },
  { id: "long_near_center", label: "Long Svc Near × Center", court: [C.cx, C.longSvcNear], group: "long_svc_near" },
  { id: "long_near_singles_l", label: "Long Svc Near × Left Sgl", court: [C.sOff, C.longSvcNear], group: "long_svc_near" },
  { id: "long_near_singles_r", label: "Long Svc Near × Right Sgl", court: [C.widthD - C.sOff, C.longSvcNear], group: "long_svc_near" },
  { id: "short_near_left", label: "Short Svc Near × Left Dbl", court: [0, C.shortSvcNear], group: "short_svc_near" },
  { id: "short_near_right", label: "Short Svc Near × Right Dbl", court: [C.widthD, C.shortSvcNear], group: "short_svc_near" },
  { id: "short_near_center", label: "Short Svc Near × Center", court: [C.cx, C.shortSvcNear], group: "short_svc_near" },
  { id: "short_near_singles_l", label: "Short Svc Near × Left Sgl", court: [C.sOff, C.shortSvcNear], group: "short_svc_near" },
  { id: "short_near_singles_r", label: "Short Svc Near × Right Sgl", court: [C.widthD - C.sOff, C.shortSvcNear], group: "short_svc_near" },
  { id: "short_far_left", label: "Short Svc Far × Left Dbl", court: [0, C.shortSvcFar], group: "short_svc_far" },
  { id: "short_far_right", label: "Short Svc Far × Right Dbl", court: [C.widthD, C.shortSvcFar], group: "short_svc_far" },
  { id: "short_far_center", label: "Short Svc Far × Center", court: [C.cx, C.shortSvcFar], group: "short_svc_far" },
  { id: "short_far_singles_l", label: "Short Svc Far × Left Sgl", court: [C.sOff, C.shortSvcFar], group: "short_svc_far" },
  { id: "short_far_singles_r", label: "Short Svc Far × Right Sgl", court: [C.widthD - C.sOff, C.shortSvcFar], group: "short_svc_far" },
  { id: "long_far_left", label: "Long Svc Far × Left Dbl", court: [0, C.longSvcFar], group: "long_svc_far" },
  { id: "long_far_right", label: "Long Svc Far × Right Dbl", court: [C.widthD, C.longSvcFar], group: "long_svc_far" },
  { id: "long_far_center", label: "Long Svc Far × Center", court: [C.cx, C.longSvcFar], group: "long_svc_far" },
  { id: "long_far_singles_l", label: "Long Svc Far × Left Sgl", court: [C.sOff, C.longSvcFar], group: "long_svc_far" },
  { id: "long_far_singles_r", label: "Long Svc Far × Right Sgl", court: [C.widthD - C.sOff, C.longSvcFar], group: "long_svc_far" },
  { id: "near_singles_l", label: "Near Baseline × Left Sgl", court: [C.sOff, 0], group: "singles" },
  { id: "near_singles_r", label: "Near Baseline × Right Sgl", court: [C.widthD - C.sOff, 0], group: "singles" },
  { id: "far_singles_l", label: "Far Baseline × Left Sgl", court: [C.sOff, C.length], group: "singles" },
  { id: "far_singles_r", label: "Far Baseline × Right Sgl", court: [C.widthD - C.sOff, C.length], group: "singles" },
];

const GC = {
  corners: "#FF3366", net_poles: "#FFCC00",
  long_svc_near: "#FF8833", short_svc_near: "#33CCFF",
  short_svc_far: "#33FF99", long_svc_far: "#FF8833",
  singles: "#CC66FF",
};
const GL = {
  corners: "Baselines & Corners", net_poles: "Net Poles (Physical)",
  long_svc_near: "Long Service (Near)", short_svc_near: "Short Service (Near)",
  short_svc_far: "Short Service (Far)", long_svc_far: "Long Service (Far)",
  singles: "Singles Sidelines",
};

// ═══ SVG Court Diagram (Phase 0 exact) ═══
const SVG_W = 360, SVG_H = 620, PX = 65, PY = 35;
const DW = SVG_W - PX * 2, DH = SVG_H - PY * 2;
function c2s(cx, cy) {
  return [PX + (cx / C.widthD) * DW, PY + ((C.length - cy) / C.length) * DH];
}

function Diagram({ points, activePoint, onSelect }) {
  const placed = new Set(Object.keys(points));
  const lines = [
    { pts: [[0, 0], [C.widthD, 0]], style: "dbl" },
    { pts: [[C.widthD, 0], [C.widthD, C.length]], style: "dbl" },
    { pts: [[C.widthD, C.length], [0, C.length]], style: "dbl" },
    { pts: [[0, C.length], [0, 0]], style: "dbl" },
    { pts: [[C.sOff, 0], [C.sOff, C.length]], style: "sgl" },
    { pts: [[C.widthD - C.sOff, 0], [C.widthD - C.sOff, C.length]], style: "sgl" },
    { pts: [[0, C.longSvcNear], [C.widthD, C.longSvcNear]], style: "long" },
    { pts: [[0, C.longSvcFar], [C.widthD, C.longSvcFar]], style: "long" },
    { pts: [[0, C.shortSvcNear], [C.widthD, C.shortSvcNear]], style: "short_n" },
    { pts: [[0, C.shortSvcFar], [C.widthD, C.shortSvcFar]], style: "short_f" },
    { pts: [[C.cx, 0], [C.cx, C.shortSvcNear]], style: "center" },
    { pts: [[C.cx, C.shortSvcFar], [C.cx, C.length]], style: "center" },
  ];
  const lineColor = (s) => {
    if (s === "dbl") return { stroke: "#ffffff55", strokeWidth: 1.2 };
    if (s === "sgl") return { stroke: "#CC66FF33", strokeWidth: 0.8, strokeDasharray: "3,3" };
    if (s === "long") return { stroke: "#FF883355", strokeWidth: 1 };
    if (s === "short_n") return { stroke: "#33CCFF55", strokeWidth: 1.2 };
    if (s === "short_f") return { stroke: "#33FF9955", strokeWidth: 1.2 };
    if (s === "center") return { stroke: "#ffffff44", strokeWidth: 0.8 };
    return { stroke: "#ffffff33", strokeWidth: 0.8 };
  };
  const getOffset = (kp) => {
    let anchor = "start", dx = 7, dy = -4;
    if (kp.court[0] === 0) { anchor = "end"; dx = -7; }
    if (kp.court[0] === C.widthD) { anchor = "start"; dx = 7; }
    if (kp.court[0] === C.cx && kp.court[1] < C.net) { dx = 7; }
    if (kp.court[0] === C.cx && kp.court[1] >= C.net) { dx = 7; }
    if (kp.court[0] === C.sOff) { dx = 7; anchor = "start"; }
    if (kp.court[0] === C.widthD - C.sOff) { dx = -7; anchor = "end"; }
    if (kp.court[1] === 0) dy = 12;
    if (kp.court[1] === C.length) dy = -4;
    return { anchor, dx, dy };
  };

  return (
    <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} style={{ width: "100%", background: "#0f1318", borderRadius: 6, border: "1px solid #21262d" }}>
      <rect x={PX} y={PY} width={DW} height={DH} fill="#1a3a2a" rx={2} />
      {(() => { const [x1, y1] = c2s(0, C.shortSvcNear); const [x2, y2] = c2s(C.widthD, C.net); return <rect x={x1} y={y2} width={x2 - x1} height={y1 - y2} fill="#33CCFF06" />; })()}
      {(() => { const [x1, y1] = c2s(0, C.net); const [x2, y2] = c2s(C.widthD, C.shortSvcFar); return <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="#33FF9906" />; })()}
      {lines.map((l, i) => { const [x1, y1] = c2s(l.pts[0][0], l.pts[0][1]); const [x2, y2] = c2s(l.pts[1][0], l.pts[1][1]); return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} {...lineColor(l.style)} />; })}
      {(() => { const [x1, y1] = c2s(0, C.net); const [x2, y2] = c2s(C.widthD, C.net); return <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#FFCC0066" strokeWidth={2.5} strokeDasharray="6,4" />; })()}
      {[0, C.widthD].map((x, i) => { const [sx, sy] = c2s(x, C.net); return <g key={`pole${i}`}><rect x={sx - 3} y={sy - 6} width={6} height={12} fill="#FFCC0044" stroke="#FFCC00" strokeWidth={1} rx={1} /></g>; })}
      {[["REAR COURT", C.cx, (C.longSvcNear + C.shortSvcNear) / 2], ["FRONT SVC", C.cx * 0.5, (C.shortSvcNear + C.net) / 2], ["FRONT SVC", C.cx * 1.5, (C.shortSvcNear + C.net) / 2], ["FRONT SVC", C.cx * 0.5, (C.net + C.shortSvcFar) / 2], ["FRONT SVC", C.cx * 1.5, (C.net + C.shortSvcFar) / 2], ["REAR COURT", C.cx, (C.shortSvcFar + C.longSvcFar) / 2]].map(([label, cx, cy], i) => { const [sx, sy] = c2s(cx, cy); return <text key={i} x={sx} y={sy + 3} fill="#ffffff12" fontSize="9" textAnchor="middle" fontWeight="bold">{label}</text>; })}
      {[[0, "Near Baseline", "#FF3366"], [C.longSvcNear, "Long Svc", "#FF8833"], [C.shortSvcNear, "Short Svc", "#33CCFF"], [C.net, "NET", "#FFCC00"], [C.shortSvcFar, "Short Svc", "#33FF99"], [C.longSvcFar, "Long Svc", "#FF8833"], [C.length, "Far Baseline", "#FF3366"]].map(([y, label, color], i) => { const [, sy] = c2s(0, y); return <text key={`sl${i}`} x={PX - 5} y={sy + 3} fill={`${color}77`} fontSize="7" textAnchor="end">{label}</text>; })}
      <text x={SVG_W / 2} y={16} fill="#8b949e" fontSize="10" textAnchor="middle" fontWeight="bold">FAR SIDE</text>
      <text x={SVG_W / 2} y={SVG_H - 6} fill="#8b949e" fontSize="10" textAnchor="middle" fontWeight="bold">NEAR SIDE (camera)</text>
      {ALL_POINTS.map(kp => {
        const [sx, sy] = c2s(kp.court[0], kp.court[1]);
        const isPlaced = placed.has(kp.id); const isActive = activePoint === kp.id;
        const color = GC[kp.group]; const off = getOffset(kp); const isNetPole = kp.group === "net_poles";
        return (
          <g key={kp.id} style={{ cursor: isPlaced ? "default" : "pointer" }} onClick={() => { if (!isPlaced) onSelect(kp.id); }}>
            {isActive && <circle cx={sx} cy={sy} r={9} fill="none" stroke={color} strokeWidth={1.5} opacity={0.5}><animate attributeName="r" values="7;11;7" dur="1.5s" repeatCount="indefinite" /></circle>}
            {isNetPole
              ? <rect x={sx - 4} y={sy - 4} width={8} height={8} rx={1} fill={isPlaced ? color : "#21262d"} stroke={color} strokeWidth={isPlaced ? 0 : 1.5} opacity={isPlaced ? 1 : 0.6} />
              : <circle cx={sx} cy={sy} r={isPlaced ? 4 : 3.5} fill={isPlaced ? color : "#21262d"} stroke={color} strokeWidth={isPlaced ? 0 : 1.5} opacity={isPlaced ? 1 : 0.6} />}
            <text x={sx + off.dx} y={sy + off.dy} fill={isPlaced ? color : isActive ? "#e0e0e0" : "#6e7681"} fontSize="6.5" textAnchor={off.anchor} fontWeight={isActive ? "bold" : "normal"} style={{ pointerEvents: "none" }}>{kp.label}</text>
          </g>
        );
      })}
    </svg>
  );
}

// ═══ YOLO Export Helpers ═══
const FLIP_IDX = (() => {
  // Build flip mapping: left↔right for horizontal augmentation
  const swaps = { near_left: "near_right", near_center: "near_center", far_left: "far_right", far_center: "far_center",
    net_pole_left: "net_pole_right", long_near_left: "long_near_right", long_near_center: "long_near_center",
    long_near_singles_l: "long_near_singles_r", short_near_left: "short_near_right", short_near_center: "short_near_center",
    short_near_singles_l: "short_near_singles_r", short_far_left: "short_far_right", short_far_center: "short_far_center",
    short_far_singles_l: "short_far_singles_r", long_far_left: "long_far_right", long_far_center: "long_far_center",
    long_far_singles_l: "long_far_singles_r", near_singles_l: "near_singles_r", far_singles_l: "far_singles_r" };
  // Add reverse
  Object.entries(swaps).forEach(([a, b]) => { if (!swaps[b]) swaps[b] = a; });
  return ALL_POINTS.map(kp => { const target = swaps[kp.id] || kp.id; return ALL_POINTS.findIndex(p => p.id === target); });
})();

// ═══ Main Component ═══
export default function CourtDatasetAnnotator() {
  // ── Multi-image state ──
  const [images, setImages] = useState([]);        // [{name, url, w, h}]
  const [currentIdx, setCurrentIdx] = useState(0);
  const [allAnnotations, setAllAnnotations] = useState({}); // {imageName: {pointId: [px,py], ...}}

  // ── Single-image state (original Phase 0) ──
  const [activePoint, setActivePoint] = useState(null);
  const [copied, setCopied] = useState(false);
  const [hoverPos, setHoverPos] = useState(null);
  const imgRef = useRef(null);

  // Current image & its annotations
  const currentImage = images[currentIdx] || null;
  const points = currentImage ? (allAnnotations[currentImage.name] || {}) : {};
  const setPoints = useCallback((updater) => {
    if (!currentImage) return;
    setAllAnnotations(prev => {
      const cur = prev[currentImage.name] || {};
      const next = typeof updater === "function" ? updater(cur) : updater;
      return { ...prev, [currentImage.name]: next };
    });
  }, [currentImage]);
  const imageSize = currentImage ? { w: currentImage.w, h: currentImage.h } : { w: 0, h: 0 };

  // ── Multi-image upload ──
  const onUploadMultiple = useCallback((e) => {
    const files = Array.from(e.target.files).filter(f => f.type.startsWith("image/"));
    if (!files.length) return;
    const existing = new Set(images.map(i => i.name));
    let loaded = 0;
    const newImgs = [];
    files.forEach(file => {
      if (existing.has(file.name)) { loaded++; return; }
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        newImgs.push({ name: file.name, url, w: img.width, h: img.height });
        loaded++;
        if (loaded === files.length) {
          setImages(prev => [...prev, ...newImgs].sort((a, b) => a.name.localeCompare(b.name)));
        }
      };
      img.src = url;
    });
  }, [images]);

  // ── Navigation ──
  const goTo = useCallback((idx) => {
    setCurrentIdx(Math.max(0, Math.min(images.length - 1, idx)));
    setActivePoint(null);
    setHoverPos(null);
  }, [images.length]);

  // ── Copy from previous ──
  const copyFromPrev = useCallback(() => {
    if (currentIdx === 0 || !currentImage) return;
    const prevName = images[currentIdx - 1].name;
    const prevAnno = allAnnotations[prevName];
    if (!prevAnno || Object.keys(prevAnno).length === 0) return;
    setAllAnnotations(prev => ({ ...prev, [currentImage.name]: { ...prevAnno } }));
  }, [currentIdx, currentImage, images, allAnnotations]);

  // ── Original Phase 0 handlers ──
  const onClick = useCallback((e) => {
    if (!activePoint || !imgRef.current) return;
    const r = imgRef.current.getBoundingClientRect();
    const px = Math.round((e.clientX - r.left) * imageSize.w / r.width);
    const py = Math.round((e.clientY - r.top) * imageSize.h / r.height);
    setPoints(prev => ({ ...prev, [activePoint]: [px, py] }));
    setActivePoint(null);
  }, [activePoint, imageSize, setPoints]);

  const onMove = useCallback((e) => {
    if (!imgRef.current) return;
    const r = imgRef.current.getBoundingClientRect();
    setHoverPos({ x: Math.round((e.clientX - r.left) * imageSize.w / r.width), y: Math.round((e.clientY - r.top) * imageSize.h / r.height) });
  }, [imageSize]);

  const rmPt = (id) => setPoints(prev => { const n = { ...prev }; delete n[id]; return n; });
  const numPts = Object.keys(points).length;
  const ok = numPts >= 4;

  const courtMap = {};
  ALL_POINTS.forEach(p => { courtMap[p.id] = p.court; });

  const dp = (px, py) => {
    if (!imgRef.current) return { x: 0, y: 0 };
    const r = imgRef.current.getBoundingClientRect();
    return { x: px * r.width / imageSize.w, y: py * r.height / imageSize.h };
  };

  const groups = {};
  ALL_POINTS.forEach(p => { if (!groups[p.group]) groups[p.group] = []; groups[p.group].push(p); });

  const imgLines = [
    ["near_left", "near_right"], ["far_left", "far_right"],
    ["near_left", "far_left"], ["near_right", "far_right"],
    ["net_pole_left", "net_pole_right"],
    ["short_near_left", "short_near_right"], ["short_far_left", "short_far_right"],
    ["long_near_left", "long_near_right"], ["long_far_left", "long_far_right"],
    ["near_center", "short_near_center"], ["short_far_center", "far_center"],
  ];

  // ── Annotated count ──
  const annotatedCount = Object.entries(allAnnotations).filter(([_, a]) => Object.keys(a).length >= 4).length;

  // ── Export all as YOLO dataset ──
  const exportDataset = useCallback(() => {
    const exportData = {
      format: "yolo11-pose", version: 5, created: new Date().toISOString(),
      tool: "ProLens Court Annotator v5 — Dataset Mode (32 points)",
      data_yaml: ["path: .", "train: images/train", "val: images/val", "",
        `kpt_shape: [${ALL_POINTS.length}, 3]`,
        `flip_idx: [${FLIP_IDX.join(", ")}]`, "",
        "names:", "  0: court"].join("\n"),
      keypoint_schema: ALL_POINTS.map((kp, i) => ({ id: i, point_id: kp.id, name: kp.label, group: kp.group, court: kp.court })),
      yolo_labels: {}, pixel_annotations: {}, stats: {},
    };

    for (const [name, pts] of Object.entries(allAnnotations)) {
      const img = images.find(i => i.name === name);
      if (!img || Object.keys(pts).length < 4) continue;

      exportData.pixel_annotations[name] = {
        image_size: [img.w, img.h], pixel_points: pts,
        court_points_meters: Object.fromEntries(Object.keys(pts).map(id => [id, courtMap[id]])),
        num_points: Object.keys(pts).length,
      };

      // YOLO label line
      const validPts = Object.values(pts);
      const xs = validPts.map(p => p[0]), ys = validPts.map(p => p[1]);
      const x1 = Math.min(...xs), x2 = Math.max(...xs), y1 = Math.min(...ys), y2 = Math.max(...ys);
      const m = Math.max(x2 - x1, y2 - y1) * 0.05;
      const bx1 = Math.max(0, x1 - m), by1 = Math.max(0, y1 - m), bx2 = Math.min(img.w, x2 + m), by2 = Math.min(img.h, y2 + m);
      const cx = ((bx1 + bx2) / 2) / img.w, cy = ((by1 + by2) / 2) / img.h;
      const bw = (bx2 - bx1) / img.w, bh = (by2 - by1) / img.h;

      const kpStr = ALL_POINTS.map(kp => {
        const pt = pts[kp.id];
        if (!pt) return "0 0 0";
        return `${(pt[0] / img.w).toFixed(6)} ${(pt[1] / img.h).toFixed(6)} 2`;
      }).join(" ");

      exportData.yolo_labels[name] = `0 ${cx.toFixed(6)} ${cy.toFixed(6)} ${bw.toFixed(6)} ${bh.toFixed(6)} ${kpStr}`;
    }

    exportData.stats = { total_images: images.length, annotated: Object.keys(exportData.yolo_labels).length, keypoints: ALL_POINTS.length };

    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "court_keypoint_dataset_32pt.json"; a.click();
    setCopied(true); setTimeout(() => setCopied(false), 2000);
  }, [allAnnotations, images, courtMap]);

  // ── Keyboard shortcuts ──
  // (handled via onKeyDown on the container to avoid conflicts)

  return (
    <div style={{ fontFamily: "'JetBrains Mono','SF Mono',Consolas,monospace", background: "#0a0a0f", color: "#e0e0e0", minHeight: "100vh" }}
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "ArrowRight" || e.key === "d") { e.preventDefault(); goTo(currentIdx + 1); }
        if (e.key === "ArrowLeft" || e.key === "a") { e.preventDefault(); goTo(currentIdx - 1); }
        if (e.key === "c") copyFromPrev();
        if (e.key === "Escape") setActivePoint(null);
        if ((e.key === "Backspace" || e.key === "Delete") && activePoint) { e.preventDefault(); rmPt(activePoint); setActivePoint(null); }
      }}
    >
      {/* ═══ Header ═══ */}
      <div style={{ background: "linear-gradient(135deg,#0d1117,#161b22)", borderBottom: "1px solid #21262d", padding: "10px 16px", display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{ width: 8, height: 8, borderRadius: "50%", background: ok ? "#3fb950" : "#d29922" }} />
        <span style={{ fontSize: 13, fontWeight: 700, color: "#58a6ff" }}>PHASE 0</span>
        <span style={{ fontSize: 13, color: "#8b949e" }}>Court Calibration — Dataset Mode</span>
        <div style={{ flex: 1 }} />

        {/* Multi-image controls */}
        <label style={{ cursor: "pointer", padding: "4px 12px", background: "#1f6feb", color: "#fff", borderRadius: 4, fontSize: 11, fontWeight: 600 }}>
          + Upload Screenshots
          <input type="file" multiple accept="image/*" onChange={onUploadMultiple} style={{ display: "none" }} />
        </label>
        {currentImage && currentIdx > 0 && (
          <button onClick={copyFromPrev} style={{ padding: "4px 10px", background: "#30363d", color: "#CC66FF", border: "1px solid #CC66FF33", borderRadius: 4, cursor: "pointer", fontSize: 11, fontWeight: 600, fontFamily: "inherit" }}>
            C Copy Prev
          </button>
        )}
        <button onClick={exportDataset} disabled={annotatedCount === 0}
          style={{ padding: "4px 12px", background: annotatedCount > 0 ? "#238636" : "#21262d", color: annotatedCount > 0 ? "#fff" : "#484f58", border: "none", borderRadius: 4, cursor: annotatedCount > 0 ? "pointer" : "default", fontSize: 11, fontWeight: 600, fontFamily: "inherit" }}>
          {copied ? "Exported!" : `Export Dataset (${annotatedCount})`}
        </button>

        {activePoint && <span style={{ fontSize: 11, color: "#58a6ff", background: "#1f6feb22", padding: "2px 8px", borderRadius: 3 }}>
          Placing: {ALL_POINTS.find(p => p.id === activePoint)?.label}
        </span>}
        <span style={{ fontSize: 12, color: ok ? "#3fb950" : "#d29922", background: "#21262d", padding: "3px 10px", borderRadius: 4 }}>
          {numPts} pts {ok ? "✓" : "(min 4)"}
        </span>
        {hoverPos && currentImage && <span style={{ fontSize: 10, color: "#484f58" }}>({hoverPos.x}, {hoverPos.y})</span>}
      </div>

      <div style={{ display: "flex", height: "calc(100vh - 45px)" }}>

        {/* ═══ Left: Image List ═══ */}
        <div style={{ width: 175, background: "#0d1117", borderRight: "1px solid #21262d", overflowY: "auto", flexShrink: 0 }}>
          <div style={{ padding: "7px 10px", fontSize: 9, fontWeight: 700, color: "#8b949e", textTransform: "uppercase", letterSpacing: 1.5, borderBottom: "1px solid #21262d" }}>
            Images ({images.length})
          </div>
          {images.map((im, idx) => {
            const a = allAnnotations[im.name];
            const c = a ? Object.keys(a).length : 0;
            const isOk = c >= 4;
            return (
              <div key={im.name} onClick={() => goTo(idx)}
                style={{
                  padding: "5px 10px", cursor: "pointer", borderBottom: "1px solid #161b22",
                  borderLeft: idx === currentIdx ? "3px solid #58a6ff" : "3px solid transparent",
                  background: idx === currentIdx ? "#161b22" : "transparent",
                }}>
                <div style={{ fontSize: 10, color: idx === currentIdx ? "#e0e0e0" : "#8b949e", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {im.name}
                </div>
                <div style={{ fontSize: 9, marginTop: 1, display: "flex", justifyContent: "space-between" }}>
                  <span style={{ color: isOk ? "#3fb950" : c > 0 ? "#d29922" : "#30363d" }}>{isOk ? "✓" : "○"} {c}/32</span>
                  <span style={{ color: "#30363d" }}>{im.w}×{im.h}</span>
                </div>
              </div>
            );
          })}
          {images.length === 0 && (
            <div style={{ padding: 20, color: "#30363d", textAlign: "center", fontSize: 11, lineHeight: 1.6 }}>
              Upload court<br />screenshots to<br />start annotating
            </div>
          )}
          {/* Nav hint */}
          {images.length > 0 && (
            <div style={{ padding: "8px 10px", borderTop: "1px solid #21262d", fontSize: 8, color: "#30363d", lineHeight: 1.6 }}>
              <span style={{ color: "#58a6ff" }}>← →</span> navigate<br />
              <span style={{ color: "#CC66FF" }}>C</span> copy from prev<br />
              <span style={{ color: "#3fb950" }}>Min 4 pts</span> per image
            </div>
          )}
        </div>

        {/* ═══ Center: Image ═══ */}
        <div style={{ flex: 1, overflow: "auto", background: "#0d0d12" }}>
          {!currentImage ? (
            <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", height: "100%", gap: 14 }}>
              <label style={{ cursor: "pointer", padding: "10px 24px", background: "#1f6feb", color: "#fff", borderRadius: 6, fontSize: 13, fontWeight: 600 }}>
                Upload Court Frames
                <input type="file" multiple accept="image/*" onChange={onUploadMultiple} style={{ display: "none" }} />
              </label>
              <p style={{ fontSize: 11, color: "#484f58" }}>Select multiple screenshots at once. Min 4 points per image.</p>
            </div>
          ) : (
            <div style={{ position: "relative", display: "inline-block", cursor: activePoint ? "crosshair" : "default" }}>
              <img ref={imgRef} src={currentImage.url} onClick={onClick} onMouseMove={onMove}
                style={{ maxWidth: "100%", maxHeight: "calc(100vh - 45px)", display: "block" }} draggable={false} />
              {/* Crosshair */}
              {activePoint && hoverPos && imgRef.current && (() => {
                const d = dp(hoverPos.x, hoverPos.y);
                const kp = ALL_POINTS.find(p => p.id === activePoint);
                const color = GC[kp?.group] || "#fff";
                return (<>
                  <div style={{ position: "absolute", left: 0, top: d.y, width: "100%", height: 1, background: `${color}33`, pointerEvents: "none" }} />
                  <div style={{ position: "absolute", left: d.x, top: 0, width: 1, height: "100%", background: `${color}33`, pointerEvents: "none" }} />
                </>);
              })()}
              {/* Placed points */}
              {Object.entries(points).map(([id, [px, py]]) => {
                const kp = ALL_POINTS.find(p => p.id === id);
                if (!kp || !imgRef.current) return null;
                const d = dp(px, py);
                const color = GC[kp.group];
                return (
                  <div key={id} style={{ position: "absolute", left: d.x - 7, top: d.y - 7, pointerEvents: "none" }}>
                    <div style={{ width: 14, height: 14, borderRadius: kp.group === "net_poles" ? 2 : "50%", border: `2px solid ${color}`, background: `${color}44`, boxShadow: `0 0 6px ${color}66` }} />
                    <div style={{ position: "absolute", left: 18, top: -3, background: "#0d1117dd", padding: "1px 6px", borderRadius: 3, fontSize: 10, color, whiteSpace: "nowrap", border: `1px solid ${color}33` }}>
                      {kp.label}
                    </div>
                  </div>
                );
              })}
              {/* Connecting lines */}
              {imgRef.current && (
                <svg style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%", pointerEvents: "none" }}>
                  {imgLines.map(([a, b], i) => {
                    if (!points[a] || !points[b]) return null;
                    const p1 = dp(points[a][0], points[a][1]);
                    const p2 = dp(points[b][0], points[b][1]);
                    return <line key={i} x1={p1.x} y1={p1.y} x2={p2.x} y2={p2.y} stroke="#58a6ff33" strokeWidth={1.5} strokeDasharray="5,4" />;
                  })}
                </svg>
              )}
              {/* Image counter overlay */}
              {images.length > 1 && (
                <div style={{ position: "absolute", bottom: 10, left: "50%", transform: "translateX(-50%)", background: "#0d1117dd", padding: "4px 16px", borderRadius: 4, border: "1px solid #21262d", display: "flex", gap: 12, alignItems: "center" }}>
                  <button onClick={() => goTo(currentIdx - 1)} style={{ background: "none", border: "none", color: "#8b949e", cursor: "pointer", fontSize: 14, fontFamily: "inherit" }}>◀</button>
                  <span style={{ fontSize: 11, color: "#8b949e" }}>{currentIdx + 1} / {images.length}</span>
                  <button onClick={() => goTo(currentIdx + 1)} style={{ background: "none", border: "none", color: "#8b949e", cursor: "pointer", fontSize: 14, fontFamily: "inherit" }}>▶</button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* ═══ Right panel (Phase 0 exact) ═══ */}
        <div style={{ width: 480, background: "#0d1117", borderLeft: "1px solid #21262d", display: "flex", flexDirection: "column", overflow: "hidden" }}>
          <div style={{ padding: "6px 12px", background: "#161b22", borderBottom: "1px solid #21262d", fontSize: 11, color: "#8b949e", lineHeight: 1.5 }}>
            {activePoint
              ? <span style={{ color: "#58a6ff" }}>Click on the <strong>image</strong> to place: <strong>{ALL_POINTS.find(p => p.id === activePoint)?.label}</strong></span>
              : <>Click a point on the <strong>diagram</strong> or <strong>list</strong>, then click matching spot on image. <strong style={{ color: "#d29922" }}>Min 4 pts.</strong></>}
          </div>

          <div style={{ flex: 1, overflow: "auto" }}>
            <div style={{ padding: "6px 10px" }}>
              <Diagram points={points} activePoint={activePoint}
                onSelect={(id) => setActivePoint(activePoint === id ? null : id)} />
            </div>

            <div style={{ padding: "0 0 8px" }}>
              {Object.entries(groups).map(([group, gps]) => (
                <div key={group} style={{ marginBottom: 2 }}>
                  <div style={{ fontSize: 9, fontWeight: 700, color: GC[group], letterSpacing: 1, textTransform: "uppercase", padding: "3px 12px" }}>
                    {GL[group]}
                  </div>
                  {gps.map(kp => {
                    const isPlaced = !!points[kp.id];
                    const isActive = activePoint === kp.id;
                    return (
                      <div key={kp.id} style={{
                        display: "flex", alignItems: "center", gap: 6, padding: "2px 12px",
                        cursor: isPlaced ? "default" : "pointer",
                        background: isActive ? "#1f6feb22" : "transparent",
                        borderLeft: isActive ? `3px solid ${GC[group]}` : "3px solid transparent",
                      }} onClick={() => { if (!isPlaced) setActivePoint(isActive ? null : kp.id); }}>
                        <div style={{
                          width: 8, height: 8, borderRadius: kp.group === "net_poles" ? 2 : "50%", flexShrink: 0,
                          background: isPlaced ? GC[group] : "transparent",
                          border: `2px solid ${isPlaced ? GC[group] : "#30363d"}`,
                        }} />
                        <span style={{ fontSize: 10, flex: 1, color: isPlaced ? "#6e7681" : isActive ? "#e0e0e0" : "#adbac7", textDecoration: isPlaced ? "line-through" : "none" }}>
                          {kp.label}
                        </span>
                        {isPlaced && (<>
                          <span style={{ fontSize: 9, color: "#484f58" }}>{points[kp.id][0]},{points[kp.id][1]}</span>
                          <button onClick={(e) => { e.stopPropagation(); rmPt(kp.id); }}
                            style={{ background: "none", border: "none", color: "#f85149", cursor: "pointer", fontSize: 13, padding: "0 2px", fontFamily: "inherit" }}>×</button>
                        </>)}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>

          {/* Export panel at bottom */}
          <div style={{ padding: 10, borderTop: "1px solid #21262d", flexShrink: 0, background: "#161b22" }}>
            <div style={{ fontSize: 10, color: "#8b949e", marginBottom: 4 }}>
              {ok && <span style={{ color: "#3fb950", fontWeight: 700 }}>✓ READY — {numPts} points on this image</span>}
              {!ok && numPts > 0 && <span style={{ color: "#d29922" }}>Need {4 - numPts} more point{4 - numPts > 1 ? "s" : ""}</span>}
              {numPts === 0 && currentImage && <span style={{ color: "#484f58" }}>No points placed yet</span>}
            </div>
            <div style={{ fontSize: 9, color: "#484f58" }}>
              Dataset: {annotatedCount} of {images.length} images annotated (min 4 pts each)
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
