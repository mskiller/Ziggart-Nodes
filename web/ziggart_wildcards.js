import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const WILDCARD_PLACEHOLDER = "[Select a Wildcard to Insert or Resolve]";
const LORA_PLACEHOLDER = "[Select a LoRA to Insert]";
const NONE_OPTION = "[None]";

const WILDCARD_PREVIEW_NODES = new Set([
    "ZiggartWildcardProcessor",
    "ZiggartWildcardEncode",
    "ZiggartWildcardProcessorAllInOne",
    "ZiggartKrea2MasterPromptDirector",
]);

function findNodeByAnyId(graph, rawId) {
    if (!graph || rawId === undefined || rawId === null) return null;
    const strId = String(rawId);
    if (!strId.includes(":")) {
        const direct =
            graph._nodes_by_id?.[strId] ||
            graph.getNodeById?.(Number.isFinite(+strId) ? +strId : strId);
        if (direct) return direct;
        const nodes = graph._nodes || [];
        for (const n of nodes) {
            if (n && String(n.id) === strId) return n;
        }
        return null;
    }
    const [head, ...rest] = strId.split(":");
    const subId = rest.join(":");
    const nodes = graph._nodes || [];
    const parent =
        graph._nodes_by_id?.[head] ||
        graph.getNodeById?.(Number.isFinite(+head) ? +head : head) ||
        nodes.find((n) => n && String(n.id) === head);
    if (parent?.subgraph) {
        return findNodeByAnyId(parent.subgraph, subId);
    }
    return null;
}

function setWidgetValueWithEvents(widget, value, inputElValue = value) {
    if (!widget) return;
    widget.value = value;
    if (widget.inputEl) {
        widget.inputEl.value = inputElValue;
        try {
            widget.inputEl.dispatchEvent(new Event("input", { bubbles: true }));
            widget.inputEl.dispatchEvent(new Event("change", { bubbles: true }));
        } catch (_e) {
            // Ignore in non-DOM test environments
        }
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

function getThemeColors() {
    const fallback = {
        bg: "#161820",
        border: "#34394c",
        grid: "#252938",
        fg: "#f0f4ff",
    };
    try {
        if (typeof document === "undefined" || !document.documentElement || typeof getComputedStyle !== "function") {
            return fallback;
        }
        const cs = getComputedStyle(document.documentElement);
        const readVar = (name, fb) => {
            const v = cs.getPropertyValue(name)?.trim();
            return v || fb;
        };
        return {
            bg: readVar("--comfy-input-bg", fallback.bg),
            border: readVar("--border-color", fallback.border),
            grid: readVar("--comfy-menu-bg", fallback.grid),
            fg: readVar("--fg-color", fallback.fg),
        };
    } catch (_e) {
        return fallback;
    }
}

// Listen for backend WebSocket feedback when Queue is clicked or a node finishes executing
api.addEventListener("ziggart-node-feedback", (event) => {
    const detail = event.detail;
    if (!detail || detail.node_id === undefined) return;
    const node = findNodeByAnyId(app.graph, detail.node_id);
    if (!node || !WILDCARD_PREVIEW_NODES.has(node.comfyClass || node.type)) return;
    if (!Array.isArray(node.widgets)) return;

    const w = node.widgets.find((widget) => widget.name === detail.widget_name);
    if (w) {
        setWidgetValueWithEvents(w, detail.value);
        app.graph?.setDirtyCanvas?.(true, true);
    }
});

function collectNodeWidgetInputs(node) {
    const inputs = {};
    if (!Array.isArray(node.widgets)) return inputs;
    for (const w of node.widgets) {
        if (!w || !w.name || w.type === "button") continue;
        inputs[w.name] = w.value;
    }
    return inputs;
}

app.registerExtension({
    name: "Ziggart.Wildcards",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const nodeName = nodeData.name;

        // -------------------------------------------------------------------
        // 1. Interactive 2D Spatial Layout Canvas for ZiggartSpatialLayoutDesigner
        // -------------------------------------------------------------------
        if (nodeName === "ZiggartSpatialLayoutDesigner") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const colors = [
                    { fill: "rgba(255, 92, 124, 0.28)", stroke: "#ff6e8c" },
                    { fill: "rgba(72, 185, 255, 0.28)", stroke: "#60cdff" },
                    { fill: "rgba(110, 235, 145, 0.28)", stroke: "#82faa5" },
                    { fill: "rgba(255, 200, 85, 0.28)", stroke: "#ffd76e" },
                ];

                let activeDrag = null; // { idx, mode: 'move'|'resize', startX, startY, orig: [x1,y1,x2,y2] }

                const LAYOUT_PRESETS_MAP = {
                    "Left / Right Split (Duo)": [
                        { label: "Character 1 (Left)", x1: 0.02, y1: 0.05, x2: 0.52, y2: 0.96, weight: 1.0 },
                        { label: "Character 2 (Right)", x1: 0.48, y1: 0.05, x2: 0.98, y2: 0.96, weight: 1.0 },
                    ],
                    "Left / Center / Right (Trio)": [
                        { label: "Character 1 (Left)", x1: 0.02, y1: 0.08, x2: 0.36, y2: 0.96, weight: 1.0 },
                        { label: "Character 2 (Center)", x1: 0.32, y1: 0.04, x2: 0.68, y2: 0.98, weight: 1.0 },
                        { label: "Character 3 (Right)", x1: 0.64, y1: 0.08, x2: 0.98, y2: 0.96, weight: 1.0 },
                    ],
                    "Center Hero / Flanking Duo": [
                        { label: "Character 1 (Center Hero)", x1: 0.28, y1: 0.03, x2: 0.72, y2: 0.98, weight: 1.1 },
                        { label: "Character 2 (Left Flank)", x1: 0.02, y1: 0.14, x2: 0.34, y2: 0.94, weight: 0.95 },
                        { label: "Character 3 (Right Flank)", x1: 0.66, y1: 0.14, x2: 0.98, y2: 0.94, weight: 0.95 },
                    ],
                    "Foreground / Midground / Background": [
                        { label: "Character 1 (Foreground)", x1: 0.06, y1: 0.20, x2: 0.56, y2: 0.98, weight: 1.05 },
                        { label: "Character 2 (Midground)", x1: 0.42, y1: 0.12, x2: 0.90, y2: 0.88, weight: 1.0 },
                        { label: "Character 3 (Background)", x1: 0.18, y1: 0.03, x2: 0.82, y2: 0.55, weight: 0.9 },
                    ],
                    "Triangle Combat Stance": [
                        { label: "Character 1 (Apex)", x1: 0.25, y1: 0.04, x2: 0.75, y2: 0.68, weight: 1.0 },
                        { label: "Character 2 (Left Base)", x1: 0.03, y1: 0.25, x2: 0.48, y2: 0.98, weight: 1.0 },
                        { label: "Character 3 (Right Base)", x1: 0.52, y1: 0.25, x2: 0.97, y2: 0.98, weight: 1.0 },
                    ],
                    "Back-to-Back Trio": [
                        { label: "Character 1 (Center Vanguard)", x1: 0.30, y1: 0.05, x2: 0.70, y2: 0.97, weight: 1.0 },
                        { label: "Character 2 (Left Guard)", x1: 0.04, y1: 0.10, x2: 0.42, y2: 0.95, weight: 1.0 },
                        { label: "Character 3 (Right Guard)", x1: 0.58, y1: 0.10, x2: 0.96, y2: 0.95, weight: 1.0 },
                    ],
                    "Duo + Boss Threat": [
                        { label: "Character 1 (Left Hero)", x1: 0.04, y1: 0.32, x2: 0.46, y2: 0.98, weight: 1.0 },
                        { label: "Character 2 (Right Hero)", x1: 0.54, y1: 0.32, x2: 0.96, y2: 0.98, weight: 1.0 },
                        { label: "Character 3 (Looming Boss)", x1: 0.15, y1: 0.02, x2: 0.85, y2: 0.65, weight: 1.1 },
                    ],
                    "Top / Bottom Split": [
                        { label: "Region 1 (Top)", x1: 0.05, y1: 0.03, x2: 0.95, y2: 0.52, weight: 1.0 },
                        { label: "Region 2 (Bottom)", x1: 0.05, y1: 0.48, x2: 0.95, y2: 0.97, weight: 1.0 },
                    ],
                    "Four Quadrants": [
                        { label: "Region 1 (Top-Left)", x1: 0.03, y1: 0.03, x2: 0.51, y2: 0.51, weight: 1.0 },
                        { label: "Region 2 (Top-Right)", x1: 0.49, y1: 0.03, x2: 0.97, y2: 0.51, weight: 1.0 },
                        { label: "Region 3 (Bottom-Left)", x1: 0.03, y1: 0.49, x2: 0.51, y2: 0.97, weight: 1.0 },
                        { label: "Region 4 (Bottom-Right)", x1: 0.49, y1: 0.49, x2: 0.97, y2: 0.97, weight: 1.0 },
                    ],
                };

                const getW = (name) => node.widgets?.find((w) => w.name === name);
                const getRegionBox = (idx) => {
                    const p = `r${idx}_`;
                    return {
                        label: getW(p + "label")?.value || `Region ${idx}`,
                        x1: parseFloat(getW(p + "x1")?.value ?? 0.1),
                        y1: parseFloat(getW(p + "y1")?.value ?? 0.1),
                        x2: parseFloat(getW(p + "x2")?.value ?? 0.5),
                        y2: parseFloat(getW(p + "y2")?.value ?? 0.9),
                    };
                };
                const setRegionBox = (idx, x1, y1, x2, y2) => {
                    const p = `r${idx}_`;
                    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, Math.round(v * 100) / 100));
                    const nx1 = clamp(Math.min(x1, x2 - 0.04), 0.0, 0.96);
                    const ny1 = clamp(Math.min(y1, y2 - 0.04), 0.0, 0.96);
                    const nx2 = clamp(Math.max(x2, nx1 + 0.04), 0.04, 1.0);
                    const ny2 = clamp(Math.max(y2, ny1 + 0.04), 0.04, 1.0);
                    setWidgetValueWithEvents(getW(p + "x1"), nx1);
                    setWidgetValueWithEvents(getW(p + "y1"), ny1);
                    setWidgetValueWithEvents(getW(p + "x2"), nx2);
                    setWidgetValueWithEvents(getW(p + "y2"), ny2);
                };

                let domCanvasEl = null;
                const renderSpatialCanvas = (ctx, ox, oy, cw, ch) => {
                    const theme = getThemeColors();
                    ctx.save();
                    ctx.fillStyle = theme.bg;
                    ctx.strokeStyle = theme.border;
                    ctx.lineWidth = 1;
                    ctx.fillRect(ox, oy, cw, ch);
                    ctx.strokeRect(ox, oy, cw, ch);

                    // Subtle grid
                    ctx.strokeStyle = theme.grid;
                    for (let i = 1; i < 4; i++) {
                        ctx.beginPath();
                        ctx.moveTo(ox + (cw * i) / 4, oy);
                        ctx.lineTo(ox + (cw * i) / 4, oy + ch);
                        ctx.stroke();
                        ctx.beginPath();
                        ctx.moveTo(ox, oy + (ch * i) / 4);
                        ctx.lineTo(ox + cw, oy + (ch * i) / 4);
                        ctx.stroke();
                    }

                    const count = Math.max(1, Math.min(4, parseInt(getW("active_regions")?.value ?? 2, 10)));
                    for (let i = 1; i <= count; i++) {
                        const b = getRegionBox(i);
                        const col = colors[(i - 1) % colors.length];
                        const rx = ox + b.x1 * cw;
                        const ry = oy + b.y1 * ch;
                        const rw = Math.max(8, (b.x2 - b.x1) * cw);
                        const rh = Math.max(8, (b.y2 - b.y1) * ch);

                        ctx.fillStyle = col.fill;
                        ctx.fillRect(rx, ry, rw, rh);
                        ctx.strokeStyle = col.stroke;
                        ctx.lineWidth = 2;
                        ctx.strokeRect(rx, ry, rw, rh);

                        // Bottom-right resize handle
                        ctx.fillStyle = col.stroke;
                        ctx.fillRect(rx + rw - 7, ry + rh - 7, 7, 7);

                        ctx.fillStyle = theme.fg;
                        ctx.font = "11px sans-serif";
                        ctx.fillText(`#${i} ${b.label}`, rx + 5, ry + 14);
                    }
                    ctx.restore();
                };

                const redrawDomCanvas = () => {
                    if (!domCanvasEl) return;
                    const ctx = domCanvasEl.getContext("2d");
                    if (!ctx) return;
                    ctx.clearRect(0, 0, domCanvasEl.width, domCanvasEl.height);
                    renderSpatialCanvas(ctx, 0, 0, domCanvasEl.width, domCanvasEl.height);
                };

                const handleSpatialPointer = (eventType, mx, my, cw, ch, buttons) => {
                    const count = Math.max(1, Math.min(4, parseInt(getW("active_regions")?.value ?? 2, 10)));
                    if (eventType === "pointerdown") {
                        for (let i = count; i >= 1; i--) {
                            const b = getRegionBox(i);
                            if (mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2) {
                                const nearCorner =
                                    Math.abs(mx - b.x2) * cw <= 12 && Math.abs(my - b.y2) * ch <= 12;
                                activeDrag = {
                                    idx: i,
                                    mode: nearCorner ? "resize" : "move",
                                    startX: mx,
                                    startY: my,
                                    orig: [b.x1, b.y1, b.x2, b.y2],
                                };
                                return true;
                            }
                        }
                    } else if (eventType === "pointermove" && activeDrag) {
                        if (buttons !== undefined && buttons === 0) {
                            activeDrag = null;
                            return false;
                        }
                        if (presetWidget && presetWidget.value !== "Custom (Use Sliders / Canvas)") {
                            setWidgetValueWithEvents(presetWidget, "Custom (Use Sliders / Canvas)");
                        }
                        const dx = mx - activeDrag.startX;
                        const dy = my - activeDrag.startY;
                        const [ox1, oy1, ox2, oy2] = activeDrag.orig;
                        if (activeDrag.mode === "resize") {
                            setRegionBox(activeDrag.idx, ox1, oy1, ox2 + dx, oy2 + dy);
                        } else {
                            const w = ox2 - ox1;
                            const h = oy2 - oy1;
                            const nx1 = Math.max(0.0, Math.min(1.0 - w, ox1 + dx));
                            const ny1 = Math.max(0.0, Math.min(1.0 - h, oy1 + dy));
                            setRegionBox(activeDrag.idx, nx1, ny1, nx1 + w, ny1 + h);
                        }
                        redrawDomCanvas();
                        app.graph?.setDirtyCanvas?.(true, true);
                        return true;
                    } else if (eventType === "pointerup" && activeDrag) {
                        activeDrag = null;
                        redrawDomCanvas();
                        return true;
                    }
                    return false;
                };

                const presetWidget = getW("layout_preset");
                let isApplyingPreset = false;
                if (presetWidget) {
                    const origPresetCb = presetWidget.callback;
                    presetWidget.callback = function (val) {
                        if (origPresetCb) origPresetCb.apply(this, arguments);
                        const specs = LAYOUT_PRESETS_MAP[val];
                        if (Array.isArray(specs) && specs.length > 0) {
                            isApplyingPreset = true;
                            try {
                                setWidgetValueWithEvents(getW("active_regions"), specs.length);
                                specs.forEach((reg, idx) => {
                                    const p = `r${idx + 1}_`;
                                    setWidgetValueWithEvents(getW(p + "label"), reg.label);
                                    setWidgetValueWithEvents(getW(p + "weight"), reg.weight);
                                    setRegionBox(idx + 1, reg.x1, reg.y1, reg.x2, reg.y2);
                                });
                            } finally {
                                isApplyingPreset = false;
                            }
                            redrawDomCanvas();
                            app.graph?.setDirtyCanvas?.(true, true);
                        }
                    };
                }

                // Switch layout_preset to Custom when the user manually tweaks any region slider
                for (let idx = 1; idx <= 4; idx++) {
                    for (const field of ["x1", "y1", "x2", "y2", "weight", "label"]) {
                        const rw = getW(`r${idx}_${field}`);
                        if (!rw) continue;
                        const origRwCb = rw.callback;
                        rw.callback = function () {
                            if (origRwCb) origRwCb.apply(this, arguments);
                            if (!isApplyingPreset && presetWidget && presetWidget.value !== "Custom (Use Sliders / Canvas)") {
                                setWidgetValueWithEvents(presetWidget, "Custom (Use Sliders / Canvas)");
                            }
                            redrawDomCanvas();
                        };
                    }
                }
                const activeRegionsW = getW("active_regions");
                if (activeRegionsW) {
                    const origArCb = activeRegionsW.callback;
                    activeRegionsW.callback = function () {
                        if (origArCb) origArCb.apply(this, arguments);
                        redrawDomCanvas();
                    };
                }

                const onWindowPointerUp = () => {
                    if (activeDrag) {
                        activeDrag = null;
                        redrawDomCanvas();
                        app.graph?.setDirtyCanvas?.(true, true);
                    }
                };
                window.addEventListener("pointerup", onWindowPointerUp);
                window.addEventListener("mouseup", onWindowPointerUp);
                const origOnRemoved = this.onRemoved;
                this.onRemoved = function () {
                    window.removeEventListener("pointerup", onWindowPointerUp);
                    window.removeEventListener("mouseup", onWindowPointerUp);
                    if (origOnRemoved) origOnRemoved.apply(this, arguments);
                };

                const layoutWidget = {
                    name: "ziggart_spatial_canvas",
                    type: "custom_canvas",
                    serialize: false,
                    y: 0,
                    computeSize: (width) => [width, 190],
                    draw: function (ctx, _node, widgetWidth, y) {
                        this.y = y;
                        const pad = 12;
                        const cw = Math.max(120, widgetWidth - pad * 2);
                        const ch = 172;
                        const ox = pad;
                        const oy = y + 6;
                        this._rect = { ox, oy, cw, ch };
                        renderSpatialCanvas(ctx, ox, oy, cw, ch);
                    },
                    mouse: function (event, pos, _node) {
                        if (!this._rect) return false;
                        const { ox, oy, cw, ch } = this._rect;
                        const mx = (pos[0] - ox) / cw;
                        const my = (pos[1] - oy) / ch;
                        return handleSpatialPointer(event.type, mx, my, cw, ch, event.buttons);
                    },
                };

                if (typeof this.addCustomWidget === "function") {
                    this.addCustomWidget(layoutWidget);
                } else if (typeof this.addDOMWidget === "function") {
                    domCanvasEl = document.createElement("canvas");
                    domCanvasEl.width = 320;
                    domCanvasEl.height = 172;
                    domCanvasEl.style.width = "100%";
                    domCanvasEl.style.height = "172px";
                    domCanvasEl.style.display = "block";
                    domCanvasEl.style.borderRadius = "6px";
                    domCanvasEl.style.cursor = "grab";
                    const toNorm = (e) => {
                        const rect = domCanvasEl.getBoundingClientRect();
                        const rw = Math.max(1, rect.width);
                        const rh = Math.max(1, rect.height);
                        return [(e.clientX - rect.left) / rw, (e.clientY - rect.top) / rh, rw, rh];
                    };
                    domCanvasEl.addEventListener("pointerdown", (e) => {
                        e.stopPropagation();
                        try {
                            domCanvasEl.setPointerCapture?.(e.pointerId);
                        } catch (_err) {
                            // Ignore synthetic pointerId errors
                        }
                        const [mx, my, rw, rh] = toNorm(e);
                        handleSpatialPointer("pointerdown", mx, my, rw, rh, e.buttons);
                    });
                    domCanvasEl.addEventListener("pointermove", (e) => {
                        if (!activeDrag) return;
                        e.stopPropagation();
                        const [mx, my, rw, rh] = toNorm(e);
                        handleSpatialPointer("pointermove", mx, my, rw, rh, e.buttons);
                    });
                    domCanvasEl.addEventListener("pointerup", (e) => {
                        e.stopPropagation();
                        const [mx, my, rw, rh] = toNorm(e);
                        handleSpatialPointer("pointerup", mx, my, rw, rh, e.buttons);
                    });
                    const domW = this.addDOMWidget("ziggart_spatial_canvas", "custom_canvas", domCanvasEl, {
                        serialize: false,
                        getMinHeight: () => 180,
                    });
                    if (domW) {
                        domW.serialize = false;
                    }
                    requestAnimationFrame(redrawDomCanvas);
                }
                return r;
            };
            return;
        }

        // -------------------------------------------------------------------
        // 2. Wildcard Processors & Krea2 Master Director: Pre-Generate Button + Helpers
        // -------------------------------------------------------------------
        if (!WILDCARD_PREVIEW_NODES.has(nodeName)) {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            const wildcardTextWidget = this.widgets?.find((w) => w.name === "wildcard_text");
            const populatedTextWidget = this.widgets?.find((w) => w.name === "populated_text");
            const modeWidget = this.widgets?.find((w) => w.name === "mode");
            const seedWidget = this.widgets?.find((w) => w.name === "seed");

            if (wildcardTextWidget?.inputEl) {
                wildcardTextWidget.inputEl.placeholder =
                    "Wildcard Prompt (e.g. __Ziggart/scenes/all__ or {a|b})";
            }
            if (populatedTextWidget?.inputEl) {
                populatedTextWidget.inputEl.placeholder =
                    "Populated Prompt (Click '🎲 Pre-Generate Prompt' to test without Queue, or click Queue)";
            }

            let lastPreGeneratedSeed = null;
            let previewReqSeq = 0;

            const toBigIntSeed = (raw) => {
                try {
                    const s = String(raw ?? "0").trim();
                    if (/^-?\d+$/.test(s)) return BigInt(s);
                } catch (_e) {
                    // fallback below
                }
                const n = Number(raw);
                return Number.isFinite(n) ? BigInt(Math.trunc(n)) : 0n;
            };

            const refreshPopulatedPreview = async (advanceSeedOnClick = false) => {
                if (!populatedTextWidget) return;
                if (!advanceSeedOnClick && modeWidget && modeWidget.value === "fixed") return;

                let currentSeedBig = seedWidget ? toBigIntSeed(seedWidget.value) : 0n;
                if (advanceSeedOnClick && seedWidget) {
                    const controlWidget = node.widgets?.find(
                        (w) => w.name === "control_after_generate"
                    );
                    const ctrlMode = controlWidget?.value || "randomize";
                    if (lastPreGeneratedSeed === currentSeedBig.toString()) {
                        if (ctrlMode === "increment") {
                            currentSeedBig = currentSeedBig + 1n;
                        } else if (ctrlMode === "decrement") {
                            currentSeedBig = currentSeedBig > 0n ? currentSeedBig - 1n : 0n;
                        } else if (ctrlMode !== "fixed") {
                            currentSeedBig = BigInt(Math.floor(Math.random() * 2147483647));
                        }
                        const maxSafe = BigInt(Number.MAX_SAFE_INTEGER);
                        if (currentSeedBig > maxSafe) {
                            currentSeedBig = maxSafe;
                        }
                        const nextVal = currentSeedBig <= maxSafe ? Number(currentSeedBig) : currentSeedBig.toString();
                        setWidgetValueWithEvents(seedWidget, nextVal, currentSeedBig.toString());
                    }
                    lastPreGeneratedSeed = currentSeedBig.toString();
                }

                const inputs = collectNodeWidgetInputs(node);
                const text = wildcardTextWidget ? wildcardTextWidget.value || "" : "";
                const mySeq = ++previewReqSeq;

                try {
                    const res = await api.fetchApi("/ziggart/wildcards/process", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            class_type: nodeName,
                            text,
                            seed: currentSeedBig.toString(),
                            inputs,
                        }),
                    });
                    if (mySeq !== previewReqSeq) return;
                    if (res.ok) {
                        const data = await res.json();
                        if (mySeq !== previewReqSeq) return;
                        if (data.populated_text !== undefined) {
                            setWidgetValueWithEvents(populatedTextWidget, data.populated_text);
                            app.graph?.setDirtyCanvas?.(true, true);
                        }
                    }
                } catch (_err) {
                    // Backend will still resolve during node execution
                }
            };

            // Add the "🎲 Pre-Generate Prompt (No Queue)" button widget
            if (typeof this.addWidget === "function" && populatedTextWidget) {
                const preGenBtn = this.addWidget(
                    "button",
                    "🎲 Pre-Generate Prompt (Test Without Queue)",
                    null,
                    () => {
                        refreshPopulatedPreview(true);
                    }
                );
                if (preGenBtn) {
                    preGenBtn.serialize = false;
                }
            }

            // Wire 'select_to_add_wildcard' to append into wildcard_text on selection
            const selectWcWidget = this.widgets?.find((w) => w.name === "select_to_add_wildcard");
            if (selectWcWidget && wildcardTextWidget) {
                const origCallback = selectWcWidget.callback;
                selectWcWidget.callback = function (value) {
                    if (origCallback) origCallback.apply(this, arguments);
                    if (value && value !== WILDCARD_PLACEHOLDER && value !== NONE_OPTION) {
                        const current = (wildcardTextWidget.value || "").trim();
                        setWidgetValueWithEvents(
                            wildcardTextWidget,
                            current ? `${current}, ${value}` : value
                        );
                        setWidgetValueWithEvents(selectWcWidget, WILDCARD_PLACEHOLDER);
                        refreshPopulatedPreview(false);
                    }
                };
            }

            // On ZiggartWildcardProcessorAllInOne, when combine_selected_pillars is False,
            // selecting from any pillar dropdown appends it directly into wildcard_text
            if (nodeName === "ZiggartWildcardProcessorAllInOne" && wildcardTextWidget) {
                const combineWidget = this.widgets?.find((w) => w.name === "combine_selected_pillars");
                const pillarNames = [
                    "select_macro_yaml_theme",
                    "select_character_anatomy",
                    "select_outfit_pose",
                    "select_env_vehicle",
                    "select_style_camera_light",
                    "select_mixed_other",
                ];
                let isResettingPillar = false;
                for (const pName of pillarNames) {
                    const pw = this.widgets?.find((w) => w.name === pName);
                    if (!pw) continue;
                    const origPillarCb = pw.callback;
                    pw.callback = function (value) {
                        if (origPillarCb) origPillarCb.apply(this, arguments);
                        if (isResettingPillar) return;
                        if (
                            combineWidget &&
                            combineWidget.value === false &&
                            value &&
                            value !== NONE_OPTION &&
                            value !== WILDCARD_PLACEHOLDER
                        ) {
                            const current = (wildcardTextWidget.value || "").trim();
                            setWidgetValueWithEvents(
                                wildcardTextWidget,
                                current ? `${current}, ${value}` : value
                            );
                            isResettingPillar = true;
                            try {
                                setWidgetValueWithEvents(pw, NONE_OPTION);
                            } finally {
                                isResettingPillar = false;
                            }
                        }
                        refreshPopulatedPreview(false);
                    };
                }
            }

            // Wire 'select_to_add_lora' on ZiggartWildcardEncode
            const selectLoraWidget = this.widgets?.find((w) => w.name === "select_to_add_lora");
            if (selectLoraWidget && wildcardTextWidget) {
                const origLoraCallback = selectLoraWidget.callback;
                selectLoraWidget.callback = function (value) {
                    if (origLoraCallback) origLoraCallback.apply(this, arguments);
                    if (value && value !== LORA_PLACEHOLDER && value !== NONE_OPTION) {
                        const stem = value.replace(/\.(safetensors|pt|ckpt|bin)$/i, "");
                        const tag = `<lora:${stem}:1.0:1.0>`;
                        const current = (wildcardTextWidget.value || "").trim();
                        setWidgetValueWithEvents(
                            wildcardTextWidget,
                            current ? `${current} ${tag}` : tag
                        );
                        setWidgetValueWithEvents(selectLoraWidget, LORA_PLACEHOLDER);
                    }
                };
            }

            return r;
        };
    },
});
