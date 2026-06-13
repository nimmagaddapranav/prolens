import { useState, useRef, useCallback } from "react";

const C = {
  bg: "#0a0f1a", surface: "#111827", border: "#1e2a3e", borderActive: "#3b82f6",
  text: "#e2e8f0", textDim: "#64748b", near: "#22c55e", nearBg: "rgba(34,197,94,0.08)",
  nearBorder: "rgba(34,197,94,0.3)", far: "#3b82f6", farBg: "rgba(59,130,246,0.08)",
  farBorder: "rgba(59,130,246,0.3)", accent: "#f59e0b", white: "#fff",
};
const mono = "'JetBrains Mono', monospace";

function DropZone({ label, accept, onFile, icon, fileName }) {
  const ref = useRef(null);
  const [over, setOver] = useState(false);
  return (
    <div onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={e => { e.preventDefault(); setOver(false); e.dataTransfer.files[0] && onFile(e.dataTransfer.files[0]); }}
      onClick={() => ref.current?.click()}
      style={{ border: `2px dashed ${over ? C.borderActive : C.border}`, borderRadius: 12, padding: "28px 20px", textAlign: "center", cursor: "pointer", background: over ? "rgba(59,130,246,0.05)" : "transparent" }}>
      <input ref={ref} type="file" accept={accept} hidden onChange={e => e.target.files[0] && onFile(e.target.files[0])} />
      <div style={{ fontSize: 28, marginBottom: 8 }}>{icon}</div>
      <div style={{ fontFamily: mono, fontSize: 13, color: C.text, fontWeight: 600 }}>{label}</div>
      {fileName ? <div style={{ fontSize: 12, color: C.near, marginTop: 6, fontFamily: mono }}>✓ {fileName}</div>
        : <div style={{ fontSize: 12, color: C.textDim, marginTop: 6 }}>drag & drop or click</div>}
    </div>
  );
}

function TrackCard({ track, selectedRole, onSelect }) {
  const isNear = selectedRole === "near", isFar = selectedRole === "far";
  const isSel = isNear || isFar;

  const bc = isNear ? C.nearBorder : isFar ? C.farBorder : C.border;
  const bg = isNear ? C.nearBg : isFar ? C.farBg : "transparent";
  const ac = isNear ? C.near : isFar ? C.far : C.text;

  return (
    <div style={{ border: `2px solid ${bc}`, borderRadius: 10, padding: "12px 14px", background: bg, transition: "all 0.2s", display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontFamily: mono, fontSize: 16, fontWeight: 700, color: ac }}>ID {track.id}</span>
          {isSel && <span style={{ fontSize: 9, fontWeight: 700, letterSpacing: 1, textTransform: "uppercase", color: ac, background: bg, border: `1px solid ${bc}`, padding: "2px 6px", borderRadius: 4 }}>{selectedRole}</span>}
        </div>
        <span style={{ fontFamily: mono, fontSize: 11, color: C.textDim }}>{track.frames} frames</span>
      </div>
      <div style={{ fontFamily: mono, fontSize: 10, color: C.textDim, display: "flex", gap: 10 }}>
        <span>conf: {track.avgConf.toFixed(2)}</span>
        <span>side: {track.dominantSide}</span>
        <span>pose: {(track.poseRate * 100).toFixed(0)}%</span>
      </div>
      <div style={{ display: "flex", gap: 5, marginTop: 2 }}>
        {["near", "far"].map(role => {
          const active = selectedRole === role;
          const col = role === "near" ? C.near : C.far;
          return (
            <button key={role} onClick={() => onSelect(track.id, role)}
              style={{ flex: 1, padding: "5px 0", borderRadius: 6, border: `1.5px solid ${active ? col : C.border}`, background: active ? col : "transparent", color: active ? C.bg : C.textDim, fontFamily: mono, fontSize: 10, fontWeight: 600, cursor: "pointer" }}>
              {active ? "✓ " : ""}{role.toUpperCase()}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export default function PlayerSelector() {
  const [frameUrl, setFrameUrl] = useState(null);
  const [frameName, setFrameName] = useState("");
  const [tracksName, setTracksName] = useState("");
  const [tracks, setTracks] = useState([]);
  const [assignments, setAssignments] = useState({ near: null, far: null });
  const [exported, setExported] = useState(false);
  const [meta, setMeta] = useState(null);

  const handleFrame = useCallback(f => { setFrameName(f.name); setFrameUrl(URL.createObjectURL(f)); }, []);

  const handleTracks = useCallback(f => {
    setTracksName(f.name);
    const r = new FileReader();
    r.onload = e => {
      try {
        const d = JSON.parse(e.target.result);
        setMeta(d.metadata || null);

        const pm = {};
        for (const fr of d.frames || []) for (const p of fr.players || []) {
          if (!pm[p.track_id]) pm[p.track_id] = { id: p.track_id, frames: 0, totalConf: 0, sideVotes: { near: 0, far: 0 }, poseValid: 0 };
          pm[p.track_id].frames++;
          pm[p.track_id].totalConf += p.confidence;
          if (p.role === "near" || p.role === "far") pm[p.track_id].sideVotes[p.role]++;
          if (p.pose?.valid) pm[p.track_id].poseValid++;
        }
        const pl = Object.values(pm).map(t => ({
          ...t, avgConf: t.totalConf / t.frames,
          dominantSide: t.sideVotes.near >= t.sideVotes.far ? "near" : "far",
          poseRate: t.poseValid / t.frames,
        })).sort((a, b) => b.frames - a.frames);
        setTracks(pl);

        // Auto-assign: top near-dominant and top far-dominant
        if (pl.length >= 2) {
          const nc = pl.find(t => t.dominantSide === "near");
          const fc = pl.find(t => t.dominantSide === "far");
          if (nc && fc && nc.id !== fc.id) setAssignments({ near: nc.id, far: fc.id });
        }
      } catch (err) { console.error("Parse error:", err); }
    };
    r.readAsText(f);
  }, []);

  const handleSelect = useCallback((id, role) => {
    setExported(false);
    setAssignments(prev => {
      const n = { ...prev };
      if (n.near === id) n.near = null;
      if (n.far === id) n.far = null;
      n[role] = prev[role] === id ? null : id;
      return n;
    });
  }, []);

  const handleExport = useCallback(async () => {
    const config = {
      player_assignments: {
        near_player: { track_id: assignments.near },
        far_player: { track_id: assignments.far },
      },
      metadata: { source_tracks: tracksName || null, source_video: meta?.video || null, assigned_at: new Date().toISOString() },
    };
    const blob = new Blob([JSON.stringify(config, null, 2)], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "player_config.json"; a.click();
    setExported(true);
  }, [assignments, tracksName, meta]);

  const ready = assignments.near !== null && assignments.far !== null;

  return (
    <div style={{ minHeight: "100vh", background: C.bg, color: C.text, fontFamily: mono }}>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet" />

      <div style={{ padding: "20px 28px", borderBottom: `1px solid ${C.border}`, display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div>
          <div style={{ fontSize: 10, letterSpacing: 3, color: C.accent, fontWeight: 600, textTransform: "uppercase", marginBottom: 4 }}>ProLens · Phase 1</div>
          <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 20, fontWeight: 700, color: C.white }}>Player ID Assignment</div>
        </div>
        <div style={{ display: "flex", gap: 16, fontSize: 12 }}>
          {assignments.near && <span><span style={{ color: C.near, fontWeight: 700 }}>NEAR</span> → ID {assignments.near}</span>}
          {assignments.far && <span><span style={{ color: C.far, fontWeight: 700 }}>FAR</span> → ID {assignments.far}</span>}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: frameUrl ? "1fr 360px" : "1fr", height: "calc(100vh - 73px)" }}>
        <div style={{ padding: 20, overflow: "auto", display: "flex", flexDirection: "column", gap: 16 }}>
          {!frameUrl ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, maxWidth: 600, margin: "30px auto" }}>
              <DropZone label="Upload Frame" accept="image/*" onFile={handleFrame} icon="🖼" fileName={frameName} />
              <DropZone label="Upload Tracks JSON" accept=".json" onFile={handleTracks} icon="📊" fileName={tracksName} />
            </div>
          ) : (
            <>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 11, color: C.textDim }}>{frameName}</span>
                <button onClick={() => { setFrameUrl(null); setFrameName(""); }}
                  style={{ background: "transparent", border: `1px solid ${C.border}`, color: C.textDim, padding: "3px 10px", borderRadius: 6, cursor: "pointer", fontSize: 10, fontFamily: "inherit" }}>Replace</button>
              </div>
              <div style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center", borderRadius: 10, overflow: "hidden", border: `1px solid ${C.border}`, background: "#000", minHeight: 280 }}>
                <img src={frameUrl} alt="Tracked frame" style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }} />
              </div>
            </>
          )}
        </div>

        {frameUrl && (
          <div style={{ borderLeft: `1px solid ${C.border}`, padding: 16, overflow: "auto", display: "flex", flexDirection: "column", gap: 12 }}>
            {tracks.length === 0 && !tracksName && <DropZone label="Load Tracks JSON" accept=".json" onFile={handleTracks} icon="📊" fileName={tracksName} />}

            {tracks.length > 0 && (
              <div>
                <div style={{ fontSize: 9, letterSpacing: 2, color: C.textDim, textTransform: "uppercase", marginBottom: 6, fontWeight: 600 }}>
                  Player Tracks ({tracks.length})
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {tracks.map(t => <TrackCard key={t.id} track={t}
                    selectedRole={assignments.near === t.id ? "near" : assignments.far === t.id ? "far" : null}
                    onSelect={handleSelect} />)}
                </div>
              </div>
            )}

            <div style={{ borderTop: `1px solid ${C.border}`, paddingTop: 12, marginTop: "auto" }}>
              {meta && <div style={{ fontSize: 10, color: C.textDim, marginBottom: 8, lineHeight: 1.4 }}>
                {meta.video} · {meta.fps}fps · {meta.processed_frames} frames · RT-DETR-{(meta.model_size || "x").toUpperCase()}
              </div>}
              <button onClick={handleExport} disabled={!ready}
                style={{ width: "100%", padding: "10px 0", borderRadius: 8, border: "none",
                  background: ready ? (exported ? C.near : C.accent) : C.border,
                  color: ready ? C.bg : C.textDim,
                  fontFamily: "'Space Grotesk', sans-serif", fontSize: 13, fontWeight: 700, cursor: ready ? "pointer" : "not-allowed" }}>
                {exported ? "✓ Exported player_config.json" : ready ? "Export player_config.json" : "Select both players to export"}
              </button>

              {ready && (
                <div style={{ marginTop: 8, padding: 10, borderRadius: 8, background: C.surface, border: `1px solid ${C.border}`, fontSize: 10, lineHeight: 1.6, fontFamily: mono }}>
                  <span style={{ color: C.textDim }}>{"{"}</span><br />
                  {"  "}<span style={{ color: C.near }}>"near_player"</span><span style={{ color: C.textDim }}>: {"{"} </span><span style={{ color: C.white }}>"track_id": {assignments.near}</span><span style={{ color: C.textDim }}>{" }"}</span>,<br />
                  {"  "}<span style={{ color: C.far }}>"far_player"</span><span style={{ color: C.textDim }}>: {"{"} </span><span style={{ color: C.white }}>"track_id": {assignments.far}</span><span style={{ color: C.textDim }}>{" }"}</span><br />
                  <span style={{ color: C.textDim }}>{"}"}</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
