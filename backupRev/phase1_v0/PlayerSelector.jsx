import { useState, useRef, useCallback, useEffect } from "react";

const COLORS = {
  bg: "#0a0f1a",
  surface: "#111827",
  surfaceHover: "#1a2236",
  border: "#1e2a3e",
  borderActive: "#3b82f6",
  text: "#e2e8f0",
  textDim: "#64748b",
  near: "#22c55e",
  nearBg: "rgba(34,197,94,0.08)",
  nearBorder: "rgba(34,197,94,0.3)",
  far: "#3b82f6",
  farBg: "rgba(59,130,246,0.08)",
  farBorder: "rgba(59,130,246,0.3)",
  accent: "#f59e0b",
  danger: "#ef4444",
  white: "#ffffff",
};

function DropZone({ label, accept, onFile, icon, fileName }) {
  const ref = useRef(null);
  const [dragging, setDragging] = useState(false);

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
      }}
      onClick={() => ref.current?.click()}
      style={{
        border: `2px dashed ${dragging ? COLORS.borderActive : COLORS.border}`,
        borderRadius: 12,
        padding: "28px 20px",
        textAlign: "center",
        cursor: "pointer",
        background: dragging ? "rgba(59,130,246,0.05)" : "transparent",
        transition: "all 0.2s",
      }}
    >
      <input ref={ref} type="file" accept={accept} hidden onChange={(e) => e.target.files[0] && onFile(e.target.files[0])} />
      <div style={{ fontSize: 28, marginBottom: 8 }}>{icon}</div>
      <div style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 13, color: COLORS.text, fontWeight: 600 }}>{label}</div>
      {fileName ? (
        <div style={{ fontSize: 12, color: COLORS.near, marginTop: 6, fontFamily: "'JetBrains Mono', monospace" }}>
          ✓ {fileName}
        </div>
      ) : (
        <div style={{ fontSize: 12, color: COLORS.textDim, marginTop: 6 }}>
          drag & drop or click
        </div>
      )}
    </div>
  );
}

function TrackCard({ track, selectedRole, onSelect }) {
  const isNear = selectedRole === "near";
  const isFar = selectedRole === "far";
  const isSelected = isNear || isFar;

  const borderColor = isNear ? COLORS.nearBorder : isFar ? COLORS.farBorder : COLORS.border;
  const bgColor = isNear ? COLORS.nearBg : isFar ? COLORS.farBg : "transparent";

  return (
    <div
      style={{
        border: `2px solid ${borderColor}`,
        borderRadius: 10,
        padding: "14px 16px",
        background: bgColor,
        transition: "all 0.2s",
        display: "flex",
        flexDirection: "column",
        gap: 8,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{
            fontFamily: "'JetBrains Mono', monospace",
            fontSize: 18,
            fontWeight: 700,
            color: isNear ? COLORS.near : isFar ? COLORS.far : COLORS.text,
          }}>
            ID {track.id}
          </span>
          {isSelected && (
            <span style={{
              fontSize: 10,
              fontWeight: 700,
              letterSpacing: 1,
              textTransform: "uppercase",
              color: isNear ? COLORS.near : COLORS.far,
              background: isNear ? COLORS.nearBg : COLORS.farBg,
              border: `1px solid ${isNear ? COLORS.nearBorder : COLORS.farBorder}`,
              padding: "2px 8px",
              borderRadius: 4,
            }}>
              {selectedRole}
            </span>
          )}
        </div>
        <span style={{
          fontFamily: "'JetBrains Mono', monospace",
          fontSize: 11,
          color: COLORS.textDim,
        }}>
          {track.frames} frames
        </span>
      </div>

      <div style={{
        fontFamily: "'JetBrains Mono', monospace",
        fontSize: 11,
        color: COLORS.textDim,
        display: "flex",
        gap: 12,
      }}>
        <span>conf: {track.avgConf.toFixed(2)}</span>
        <span>side: {track.dominantSide}</span>
      </div>

      <div style={{ display: "flex", gap: 6, marginTop: 2 }}>
        <button
          onClick={() => onSelect(track.id, "near")}
          style={{
            flex: 1,
            padding: "6px 0",
            borderRadius: 6,
            border: `1.5px solid ${isNear ? COLORS.near : COLORS.border}`,
            background: isNear ? COLORS.near : "transparent",
            color: isNear ? COLORS.bg : COLORS.textDim,
            fontFamily: "'JetBrains Mono', monospace",
            fontSize: 11,
            fontWeight: 600,
            cursor: "pointer",
            transition: "all 0.15s",
          }}
        >
          {isNear ? "✓ NEAR" : "NEAR"}
        </button>
        <button
          onClick={() => onSelect(track.id, "far")}
          style={{
            flex: 1,
            padding: "6px 0",
            borderRadius: 6,
            border: `1.5px solid ${isFar ? COLORS.far : COLORS.border}`,
            background: isFar ? COLORS.far : "transparent",
            color: isFar ? COLORS.bg : COLORS.textDim,
            fontFamily: "'JetBrains Mono', monospace",
            fontSize: 11,
            fontWeight: 600,
            cursor: "pointer",
            transition: "all 0.15s",
          }}
        >
          {isFar ? "✓ FAR" : "FAR"}
        </button>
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
  const [manualId, setManualId] = useState("");
  const [exported, setExported] = useState(false);
  const [tracksMetadata, setTracksMetadata] = useState(null);

  // Load saved state from storage
  useEffect(() => {
    (async () => {
      try {
        const saved = await window.storage.get("player-assignments");
        if (saved?.value) {
          const parsed = JSON.parse(saved.value);
          setAssignments(parsed.assignments || { near: null, far: null });
        }
      } catch {}
    })();
  }, []);

  const handleFrame = useCallback((file) => {
    setFrameName(file.name);
    const url = URL.createObjectURL(file);
    setFrameUrl(url);
  }, []);

  const handleTracks = useCallback((file) => {
    setTracksName(file.name);
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const data = JSON.parse(e.target.result);
        setTracksMetadata(data.metadata || null);

        // Extract unique tracks with stats
        const trackMap = {};
        for (const frame of data.frames || []) {
          for (const p of frame.players || []) {
            if (!trackMap[p.track_id]) {
              trackMap[p.track_id] = {
                id: p.track_id,
                frames: 0,
                totalConf: 0,
                sideVotes: { near: 0, far: 0 },
              };
            }
            trackMap[p.track_id].frames++;
            trackMap[p.track_id].totalConf += p.confidence;
            if (p.role === "near" || p.role === "far") {
              trackMap[p.track_id].sideVotes[p.role]++;
            }
          }
        }

        const trackList = Object.values(trackMap)
          .map((t) => ({
            ...t,
            avgConf: t.totalConf / t.frames,
            dominantSide: t.sideVotes.near >= t.sideVotes.far ? "near" : "far",
          }))
          .sort((a, b) => b.frames - a.frames);

        setTracks(trackList);

        // Auto-assign top 2 if they have clear dominant sides
        if (trackList.length >= 2) {
          const nearCandidate = trackList.find((t) => t.dominantSide === "near");
          const farCandidate = trackList.find((t) => t.dominantSide === "far");
          if (nearCandidate && farCandidate && nearCandidate.id !== farCandidate.id) {
            setAssignments({ near: nearCandidate.id, far: farCandidate.id });
          }
        }
      } catch (err) {
        console.error("Failed to parse tracks JSON:", err);
      }
    };
    reader.readAsText(file);
  }, []);

  const handleSelect = useCallback((id, role) => {
    setExported(false);
    setAssignments((prev) => {
      const next = { ...prev };
      // If this ID was already assigned to a role, clear it
      if (next.near === id) next.near = null;
      if (next.far === id) next.far = null;
      // Toggle: if clicking same role for same id, deselect
      if (prev[role] === id) {
        next[role] = null;
      } else {
        next[role] = id;
      }
      return next;
    });
  }, []);

  const addManualId = useCallback(() => {
    const id = parseInt(manualId, 10);
    if (isNaN(id)) return;
    if (tracks.some((t) => t.id === id)) return;
    setTracks((prev) => [
      ...prev,
      { id, frames: 0, avgConf: 0, totalConf: 0, dominantSide: "?", sideVotes: { near: 0, far: 0 } },
    ]);
    setManualId("");
  }, [manualId, tracks]);

  const handleExport = useCallback(async () => {
    const config = {
      player_assignments: {
        near_player: { track_id: assignments.near },
        far_player: { track_id: assignments.far },
      },
      metadata: {
        source_tracks: tracksName || null,
        source_video: tracksMetadata?.video || null,
        assigned_at: new Date().toISOString(),
      },
    };

    // Save to storage
    try {
      await window.storage.set("player-assignments", JSON.stringify({ assignments }));
    } catch {}

    // Download as JSON
    const blob = new Blob([JSON.stringify(config, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "player_config.json";
    a.click();
    URL.revokeObjectURL(url);
    setExported(true);
  }, [assignments, tracksName, tracksMetadata]);

  const isReady = assignments.near !== null && assignments.far !== null;

  return (
    <div style={{
      minHeight: "100vh",
      background: COLORS.bg,
      color: COLORS.text,
      fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
      padding: "0",
    }}>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet" />

      {/* Header */}
      <div style={{
        padding: "24px 32px",
        borderBottom: `1px solid ${COLORS.border}`,
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
      }}>
        <div>
          <div style={{
            fontSize: 11,
            letterSpacing: 3,
            color: COLORS.accent,
            fontWeight: 600,
            textTransform: "uppercase",
            marginBottom: 4,
          }}>
            ProLens · Phase 1
          </div>
          <div style={{
            fontFamily: "'Space Grotesk', sans-serif",
            fontSize: 22,
            fontWeight: 700,
            color: COLORS.white,
          }}>
            Player ID Assignment
          </div>
        </div>

        {isReady && (
          <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <div style={{
              display: "flex", gap: 12, fontSize: 13,
            }}>
              <span>
                <span style={{ color: COLORS.near, fontWeight: 700 }}>NEAR</span>
                <span style={{ color: COLORS.textDim }}> → ID </span>
                <span style={{ color: COLORS.white, fontWeight: 600 }}>{assignments.near}</span>
              </span>
              <span style={{ color: COLORS.textDim }}>|</span>
              <span>
                <span style={{ color: COLORS.far, fontWeight: 700 }}>FAR</span>
                <span style={{ color: COLORS.textDim }}> → ID </span>
                <span style={{ color: COLORS.white, fontWeight: 600 }}>{assignments.far}</span>
              </span>
            </div>
          </div>
        )}
      </div>

      <div style={{
        display: "grid",
        gridTemplateColumns: frameUrl ? "1fr 380px" : "1fr",
        gap: 0,
        height: "calc(100vh - 81px)",
      }}>

        {/* Left: Frame viewer */}
        <div style={{
          padding: 24,
          overflow: "auto",
          display: "flex",
          flexDirection: "column",
          gap: 20,
        }}>
          {!frameUrl ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, maxWidth: 640, margin: "40px auto" }}>
              <DropZone
                label="Upload Frame"
                accept="image/*"
                onFile={handleFrame}
                icon="🖼"
                fileName={frameName}
              />
              <DropZone
                label="Upload Tracks JSON"
                accept=".json"
                onFile={handleTracks}
                icon="📊"
                fileName={tracksName}
              />
              <div style={{
                gridColumn: "1 / -1",
                fontSize: 12,
                color: COLORS.textDim,
                textAlign: "center",
                lineHeight: 1.6,
                padding: "12px 0",
              }}>
                Upload a frame from <code style={{ color: COLORS.accent, background: "rgba(245,158,11,0.1)", padding: "2px 6px", borderRadius: 4 }}>*_tracked.mp4</code> to see annotated players,
                <br />and <code style={{ color: COLORS.accent, background: "rgba(245,158,11,0.1)", padding: "2px 6px", borderRadius: 4 }}>*_tracks.json</code> to auto-detect track IDs.
              </div>
            </div>
          ) : (
            <>
              <div style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}>
                <span style={{ fontSize: 12, color: COLORS.textDim }}>
                  {frameName}
                </span>
                <div style={{ display: "flex", gap: 8 }}>
                  {!tracksName && (
                    <DropZone
                      label="Load Tracks JSON"
                      accept=".json"
                      onFile={handleTracks}
                      icon="📊"
                      fileName={tracksName}
                    />
                  )}
                  <button
                    onClick={() => { setFrameUrl(null); setFrameName(""); }}
                    style={{
                      background: "transparent",
                      border: `1px solid ${COLORS.border}`,
                      color: COLORS.textDim,
                      padding: "4px 12px",
                      borderRadius: 6,
                      cursor: "pointer",
                      fontSize: 11,
                      fontFamily: "inherit",
                    }}
                  >
                    Replace Frame
                  </button>
                </div>
              </div>

              <div style={{
                flex: 1,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                borderRadius: 12,
                overflow: "hidden",
                border: `1px solid ${COLORS.border}`,
                background: "#000",
                minHeight: 300,
              }}>
                <img
                  src={frameUrl}
                  alt="Tracked frame"
                  style={{
                    maxWidth: "100%",
                    maxHeight: "100%",
                    objectFit: "contain",
                  }}
                />
              </div>

              <div style={{
                fontSize: 11,
                color: COLORS.textDim,
                textAlign: "center",
                lineHeight: 1.5,
              }}>
                Match the <span style={{ color: COLORS.near, fontWeight: 600 }}>green</span> and{" "}
                <span style={{ color: COLORS.far, fontWeight: 600 }}>blue</span> bounding box IDs
                from the frame to assign players on the right panel →
              </div>
            </>
          )}
        </div>

        {/* Right: Track selection panel */}
        {frameUrl && (
          <div style={{
            borderLeft: `1px solid ${COLORS.border}`,
            padding: 20,
            overflow: "auto",
            display: "flex",
            flexDirection: "column",
            gap: 16,
          }}>
            {/* Tracks JSON upload if not loaded */}
            {tracks.length === 0 && !tracksName && (
              <DropZone
                label="Load Tracks JSON"
                accept=".json"
                onFile={handleTracks}
                icon="📊"
                fileName={tracksName}
              />
            )}

            {/* Manual ID entry */}
            <div>
              <div style={{
                fontSize: 10,
                letterSpacing: 2,
                color: COLORS.textDim,
                textTransform: "uppercase",
                marginBottom: 8,
                fontWeight: 600,
              }}>
                {tracks.length > 0 ? `Detected Tracks (${tracks.length})` : "Enter Track IDs"}
              </div>

              <div style={{ display: "flex", gap: 6, marginBottom: 12 }}>
                <input
                  type="number"
                  placeholder="Track ID"
                  value={manualId}
                  onChange={(e) => setManualId(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addManualId()}
                  style={{
                    flex: 1,
                    padding: "8px 12px",
                    borderRadius: 6,
                    border: `1px solid ${COLORS.border}`,
                    background: COLORS.surface,
                    color: COLORS.text,
                    fontFamily: "inherit",
                    fontSize: 13,
                    outline: "none",
                  }}
                />
                <button
                  onClick={addManualId}
                  style={{
                    padding: "8px 14px",
                    borderRadius: 6,
                    border: `1px solid ${COLORS.border}`,
                    background: COLORS.surface,
                    color: COLORS.text,
                    fontFamily: "inherit",
                    fontSize: 13,
                    cursor: "pointer",
                    fontWeight: 600,
                  }}
                >
                  Add
                </button>
              </div>
            </div>

            {/* Track cards */}
            <div style={{ display: "flex", flexDirection: "column", gap: 10, flex: 1, overflow: "auto" }}>
              {tracks.map((t) => (
                <TrackCard
                  key={t.id}
                  track={t}
                  selectedRole={
                    assignments.near === t.id ? "near" : assignments.far === t.id ? "far" : null
                  }
                  onSelect={handleSelect}
                />
              ))}
            </div>

            {/* Export */}
            <div style={{
              borderTop: `1px solid ${COLORS.border}`,
              paddingTop: 16,
            }}>
              {tracksMetadata && (
                <div style={{
                  fontSize: 11,
                  color: COLORS.textDim,
                  marginBottom: 10,
                  lineHeight: 1.5,
                }}>
                  {tracksMetadata.video} · {tracksMetadata.fps}fps · {tracksMetadata.processed_frames} frames
                </div>
              )}

              <button
                onClick={handleExport}
                disabled={!isReady}
                style={{
                  width: "100%",
                  padding: "12px 0",
                  borderRadius: 8,
                  border: "none",
                  background: isReady
                    ? exported ? COLORS.near : COLORS.accent
                    : COLORS.border,
                  color: isReady ? COLORS.bg : COLORS.textDim,
                  fontFamily: "'Space Grotesk', sans-serif",
                  fontSize: 14,
                  fontWeight: 700,
                  cursor: isReady ? "pointer" : "not-allowed",
                  transition: "all 0.2s",
                  letterSpacing: 0.5,
                }}
              >
                {exported ? "✓ Exported player_config.json" : isReady ? "Export player_config.json" : "Select both players to export"}
              </button>

              {isReady && (
                <div style={{
                  marginTop: 10,
                  padding: 12,
                  borderRadius: 8,
                  background: COLORS.surface,
                  border: `1px solid ${COLORS.border}`,
                  fontSize: 11,
                  lineHeight: 1.6,
                  fontFamily: "'JetBrains Mono', monospace",
                }}>
                  <span style={{ color: COLORS.textDim }}>{"{"}</span><br />
                  {"  "}<span style={{ color: COLORS.near }}>"near_player"</span>
                  <span style={{ color: COLORS.textDim }}>: {"{ "}</span>
                  <span style={{ color: COLORS.white }}>"track_id": {assignments.near}</span>
                  <span style={{ color: COLORS.textDim }}>{" }"}</span>,<br />
                  {"  "}<span style={{ color: COLORS.far }}>"far_player"</span>
                  <span style={{ color: COLORS.textDim }}>: {"{ "}</span>
                  <span style={{ color: COLORS.white }}>"track_id": {assignments.far}</span>
                  <span style={{ color: COLORS.textDim }}>{" }"}</span><br />
                  <span style={{ color: COLORS.textDim }}>{"}"}</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
