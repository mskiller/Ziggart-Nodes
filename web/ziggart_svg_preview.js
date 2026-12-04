import { app } from "../../scripts/app.js";

const BG_STYLES = {
    checkerboard:
        "repeating-conic-gradient(#d8dce2 0% 25%, #f5f7fa 0% 50%) 50% / 16px 16px",
    white: "#ffffff",
    dark: "#161920",
};

const BG_ORDER = ["checkerboard", "white", "dark"];
const COPY_BTN_LABEL = "Copy SVG";

function decodeBase64Utf8(b64) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return new TextDecoder("utf-8").decode(bytes);
}

function formatBytes(num) {
    const n = Number(num) || 0;
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function buildSvgPreviewWidget(node) {
    if (typeof node.addDOMWidget !== "function") {
        return {
            update() {},
            cleanup() {},
        };
    }

    const root = document.createElement("div");
    root.style.cssText =
        "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;box-sizing:border-box;padding:4px 0;font-family:system-ui,-apple-system,sans-serif;";

    const toolbar = document.createElement("div");
    toolbar.style.cssText =
        "display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;font-size:11px;color:var(--input-text, #cdd6f4);";

    const infoSpan = document.createElement("span");
    infoSpan.textContent = "Run workflow to preview SVG";
    infoSpan.style.cssText =
        "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;opacity:0.85;flex:1;min-width:100px;";

    const btnGroup = document.createElement("div");
    btnGroup.style.cssText = "display:flex;align-items:center;gap:4px;";

    const makeBtn = (label, title) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.title = title;
        b.style.cssText =
            "background:var(--comfy-input-bg, #2a2f3a);color:var(--fg-color, #e6edf3);border:1px solid var(--border-color, #444c5c);border-radius:4px;padding:2px 6px;font-size:11px;cursor:pointer;";
        return b;
    };

    const bgBtn = makeBtn("BG", "Cycle preview background (checkerboard / white / dark)");
    const copyBtn = makeBtn(COPY_BTN_LABEL, "Copy SVG markup to clipboard");
    const dlBtn = makeBtn("Download", "Download .svg file");
    copyBtn.disabled = true;
    dlBtn.disabled = true;

    btnGroup.append(bgBtn, copyBtn, dlBtn);
    toolbar.append(infoSpan, btnGroup);

    const stage = document.createElement("div");
    stage.style.cssText =
        "position:relative;flex:1;min-height:200px;max-height:420px;border:1px solid var(--border-color, #3b4252);border-radius:6px;overflow:hidden;display:flex;align-items:center;justify-content:center;padding:8px;box-sizing:border-box;";
    stage.style.background = BG_STYLES.checkerboard;

    const emptyLabel = document.createElement("div");
    emptyLabel.textContent = "SVG Preview";
    emptyLabel.style.cssText =
        "font-size:12px;color:var(--descrip-text, #6c7689);user-select:none;pointer-events:none;";

    // Use <img> with data:image/svg+xml;base64 to keep SVG completely sandboxed (no script execution).
    const img = document.createElement("img");
    img.alt = "Generated SVG preview";
    img.style.cssText =
        "max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;display:none;";

    stage.append(emptyLabel, img);
    root.append(toolbar, stage);

    const state = {
        bgMode: "checkerboard",
        svgB64: "",
        filename: "preview.svg",
        copyTimer: null,
        revokeTimer: null,
        activeBlobUrl: null,
    };

    const applyBg = (mode, syncWidget = false) => {
        state.bgMode = BG_STYLES[mode] ? mode : "checkerboard";
        stage.style.background = BG_STYLES[state.bgMode];
        if (syncWidget) {
            const w = node.widgets?.find((item) => item?.name === "preview_background");
            if (w && w.value !== state.bgMode) {
                w.value = state.bgMode;
                if (w.inputEl) {
                    w.inputEl.value = state.bgMode;
                    w.inputEl.dispatchEvent(new Event("change", { bubbles: true }));
                }
            }
        }
    };

    bgBtn.addEventListener("click", () => {
        const nextIdx = (BG_ORDER.indexOf(state.bgMode) + 1) % BG_ORDER.length;
        applyBg(BG_ORDER[nextIdx], true);
    });

    copyBtn.addEventListener("click", async () => {
        if (!state.svgB64) return;
        try {
            const svgText = decodeBase64Utf8(state.svgB64);
            await navigator.clipboard.writeText(svgText);
            if (state.copyTimer !== null) {
                clearTimeout(state.copyTimer);
            }
            copyBtn.textContent = "Copied!";
            state.copyTimer = setTimeout(() => {
                copyBtn.textContent = COPY_BTN_LABEL;
                state.copyTimer = null;
            }, 1200);
        } catch (err) {
            console.warn("[Ziggart SVGPreview] Clipboard copy failed:", err);
        }
    });

    dlBtn.addEventListener("click", () => {
        if (!state.svgB64) return;
        try {
            const svgText = decodeBase64Utf8(state.svgB64);
            const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
            if (state.activeBlobUrl) {
                URL.revokeObjectURL(state.activeBlobUrl);
            }
            if (state.revokeTimer !== null) {
                clearTimeout(state.revokeTimer);
            }
            const url = URL.createObjectURL(blob);
            state.activeBlobUrl = url;
            const a = document.createElement("a");
            a.href = url;
            a.download = state.filename || "ziggart_vector.svg";
            document.body.appendChild(a);
            a.click();
            a.remove();
            state.revokeTimer = setTimeout(() => {
                URL.revokeObjectURL(url);
                if (state.activeBlobUrl === url) state.activeBlobUrl = null;
                state.revokeTimer = null;
            }, 1000);
        } catch (err) {
            console.warn("[Ziggart SVGPreview] Download failed:", err);
        }
    });

    const widget = node.addDOMWidget("ziggart_svg_preview", "div", root, {
        serialize: false,
        hideOnZoom: false,
    });
    if (widget) {
        widget.serialize = false;
        widget.computeSize = (width) => [Math.max(260, width || 300), 260];
    }

    return {
        update(payload) {
            if (!payload || !payload.svg_b64) return;
            state.svgB64 = payload.svg_b64;
            state.filename = payload.filename || "preview.svg";
            if (payload.background) {
                applyBg(payload.background, false);
            }
            img.src = `data:image/svg+xml;base64,${payload.svg_b64}`;
            img.style.display = "block";
            emptyLabel.style.display = "none";
            copyBtn.disabled = false;
            dlBtn.disabled = false;

            const parts = [state.filename, formatBytes(payload.bytes)];
            if (payload.batch_size && payload.batch_size > 1) {
                parts.push(`batch ${payload.batch_size}`);
            }
            if (payload.viewBox) parts.push(`viewBox ${payload.viewBox}`);
            infoSpan.textContent = parts.join(" · ");
            infoSpan.title = infoSpan.textContent;
            app.graph?.setDirtyCanvas?.(true, true);
        },
        cleanup() {
            if (state.copyTimer !== null) {
                clearTimeout(state.copyTimer);
                state.copyTimer = null;
            }
            if (state.revokeTimer !== null) {
                clearTimeout(state.revokeTimer);
                state.revokeTimer = null;
            }
            if (state.activeBlobUrl) {
                URL.revokeObjectURL(state.activeBlobUrl);
                state.activeBlobUrl = null;
            }
        },
    };
}

app.registerExtension({
    name: "Ziggart.SVGPreview",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "ZiggartSVGSaverAndPreview") return;

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origOnNodeCreated?.apply(this, arguments);
            if (!this._ziggartSvgPreview) {
                this._ziggartSvgPreview = buildSvgPreviewWidget(this);
            }
            return res;
        };

        const origOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const res = origOnExecuted?.apply(this, arguments);
            const items = message?.ziggart_svg_preview;
            if (Array.isArray(items) && items.length > 0 && this._ziggartSvgPreview) {
                this._ziggartSvgPreview.update(items[0]);
            }
            return res;
        };

        const origOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this._ziggartSvgPreview?.cleanup?.();
            return origOnRemoved?.apply(this, arguments);
        };
    },
});
