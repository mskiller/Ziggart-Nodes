import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODE_NAME = "ZiggartMagnitudeMoELoader";
const CUSTOM_PRESET_LABEL = "[Custom / Local GGUF / HuggingFace Repo]";
const EMPTY_PICKER_OPTION = "(Click '🔍 Scan Folder for Local Models' above)";

function getWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function setWidgetValue(widget, value) {
    if (!widget) return;
    widget.value = value;
    if (widget.inputEl) {
        if ("checked" in widget.inputEl && widget.inputEl.type === "checkbox") {
            widget.inputEl.checked = Boolean(value);
        } else {
            widget.inputEl.value = value;
        }
        try {
            widget.inputEl.dispatchEvent(new Event("input", { bubbles: true }));
            widget.inputEl.dispatchEvent(new Event("change", { bubbles: true }));
        } catch (_err) {
            // Safe in non-DOM test environments
        }
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "Ziggart.MagnitudeLocalScanner",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== TARGET_NODE_NAME) return;

        const origNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origNodeCreated ? origNodeCreated.apply(this, arguments) : undefined;
            const node = this;

            const state = {
                seq: 0,
                controller: null,
                removed: false,
                debounceTimer: null,
                scannedFolder: "",
                modelsByLabel: new Map(),
            };

            const localDirWidget = getWidget(node, "local_gguf_dir");
            const ssdDirWidget = getWidget(node, "ssd_models_dir");
            if (localDirWidget?.inputEl) {
                localDirWidget.inputEl.placeholder = "e.g. C:\\LLM\\GGUF";
            }
            if (ssdDirWidget?.inputEl) {
                ssdDirWidget.inputEl.placeholder = "e.g. C:\\LLM\\GGUF (NVMe SSD path)";
            }

            let pickerWidget = null;
            let statusWidget = null;

            const setStatus = (msg) => {
                if (statusWidget) {
                    statusWidget.value = msg;
                    app.graph?.setDirtyCanvas?.(true, true);
                }
            };

            const applyPickedModel = (label) => {
                const entry = state.modelsByLabel.get(label);
                if (!entry) return;
                const presetWidget = getWidget(node, "model_preset");
                const customIdWidget = getWidget(node, "custom_model_id");
                const localWidget = getWidget(node, "local_gguf_dir");
                const pullWidget = getWidget(node, "auto_pull_model");
                const runtimeWidget = getWidget(node, "auto_download_runtime");

                setWidgetValue(presetWidget, CUSTOM_PRESET_LABEL);
                setWidgetValue(customIdWidget, entry.model_name);
                if (state.scannedFolder && localWidget && !(localWidget.value || "").trim()) {
                    setWidgetValue(localWidget, state.scannedFolder);
                }
                if (pullWidget && pullWidget.value === true) {
                    setWidgetValue(pullWidget, false);
                }
                const visionTag = entry.has_vision ? "Vision + Chat" : "Text Chat";
                const runtimeHint =
                    runtimeWidget && runtimeWidget.value === false
                        ? " | Tip: set auto_download_runtime=true if Magnitude isn't downloaded yet"
                        : "";
                setStatus(`✓ Selected: ${entry.model_name} (${visionTag})${runtimeHint}`);
            };

            const runScan = async (isManual = false) => {
                if (state.removed) return;
                if (state.controller) {
                    state.controller.abort();
                    state.controller = null;
                }

                const folderPath = (getWidget(node, "local_gguf_dir")?.value || "").trim();
                const ssdDir = (getWidget(node, "ssd_models_dir")?.value || "").trim();
                if (!folderPath && !ssdDir) {
                    if (isManual) {
                        setStatus("Enter a folder in local_gguf_dir or ssd_models_dir (e.g. C:\\LLM\\GGUF).");
                    }
                    return;
                }

                const mySeq = ++state.seq;
                const ac = typeof AbortController !== "undefined" ? new AbortController() : null;
                state.controller = ac;
                setStatus("Scanning folder for local .gguf models...");

                try {
                    const resp = await api.fetchApi("/ziggart/magnitude/scan_folder", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            folder_path: folderPath,
                            ssd_models_dir: ssdDir,
                        }),
                        ...(ac ? { signal: ac.signal } : {}),
                    });
                    let data = null;
                    try {
                        data = await resp.json();
                    } catch (_e) {
                        data = null;
                    }
                    if (state.removed || mySeq !== state.seq) return;

                    state.modelsByLabel.clear();
                    if (!resp.ok || !data?.ok) {
                        const errText = data?.status_text || data?.error || `Scan failed (HTTP ${resp.status})`;
                        if (pickerWidget) {
                            pickerWidget.options.values = [EMPTY_PICKER_OPTION];
                            pickerWidget.value = EMPTY_PICKER_OPTION;
                        }
                        setStatus(`⚠️ ${errText}`);
                        return;
                    }

                    const models = Array.isArray(data.models) ? data.models : [];
                    state.scannedFolder = data.scanned_folder || folderPath || ssdDir;

                    if (models.length === 0) {
                        if (pickerWidget) {
                            pickerWidget.options.values = ["(No .gguf models found in folder)"];
                            pickerWidget.value = "(No .gguf models found in folder)";
                        }
                        setStatus(data.status_text || `No .gguf models found in ${state.scannedFolder}`);
                        return;
                    }

                    const header = `— Pick local model (${models.length} found) —`;
                    const labels = [header];
                    const currentCustom = (getWidget(node, "custom_model_id")?.value || "").trim().toLowerCase();
                    let matchedLabel = header;

                    for (const item of models) {
                        const label = item.display_label || item.model_name;
                        state.modelsByLabel.set(label, item);
                        labels.push(label);
                        if (currentCustom && item.model_name.toLowerCase() === currentCustom) {
                            matchedLabel = label;
                        }
                    }

                    if (pickerWidget) {
                        pickerWidget.options.values = labels;
                        pickerWidget.value = matchedLabel;
                    }
                    setStatus(`✓ ${data.status_text} — choose one above`);
                    app.graph?.setDirtyCanvas?.(true, true);
                } catch (err) {
                    if (err?.name === "AbortError" || state.removed || mySeq !== state.seq) return;
                    setStatus(`⚠️ Scan error: ${err?.message || err}`);
                } finally {
                    if (state.controller === ac) {
                        state.controller = null;
                    }
                }
            };

            const scheduleScan = () => {
                if (state.removed) return;
                if (state.debounceTimer !== null) {
                    clearTimeout(state.debounceTimer);
                }
                state.debounceTimer = setTimeout(() => {
                    state.debounceTimer = null;
                    runScan(false);
                }, 350);
            };

            for (const wName of ["local_gguf_dir", "ssd_models_dir"]) {
                const w = getWidget(node, wName);
                if (!w) continue;
                const origCb = w.callback;
                w.callback = function () {
                    if (origCb) origCb.apply(this, arguments);
                    scheduleScan();
                };
            }

            if (typeof this.addWidget === "function") {
                const scanBtn = this.addWidget(
                    "button",
                    "🔍 Scan Folder for Local Models",
                    null,
                    async () => {
                        await runScan(true);
                    }
                );
                if (scanBtn) scanBtn.serialize = false;

                pickerWidget = this.addWidget(
                    "combo",
                    "📂 Pick Local Model",
                    EMPTY_PICKER_OPTION,
                    (selectedValue) => {
                        applyPickedModel(selectedValue);
                    },
                    { values: [EMPTY_PICKER_OPTION] }
                );
                if (pickerWidget) pickerWidget.serialize = false;

                statusWidget = this.addWidget(
                    "text",
                    "local_scan_status",
                    "Set local_gguf_dir or ssd_models_dir (e.g. C:\\LLM\\GGUF) and click Scan.",
                    () => {},
                    { multiline: false }
                );
                if (statusWidget) {
                    statusWidget.serialize = false;
                    statusWidget.disabled = true;
                }
            }

            const origConfigure = this.onConfigure;
            this.onConfigure = function () {
                const out = origConfigure ? origConfigure.apply(this, arguments) : undefined;
                scheduleScan();
                return out;
            };

            const origOnRemoved = this.onRemoved;
            this.onRemoved = function () {
                state.removed = true;
                if (state.controller) {
                    state.controller.abort();
                    state.controller = null;
                }
                if (state.debounceTimer !== null) {
                    clearTimeout(state.debounceTimer);
                    state.debounceTimer = null;
                }
                return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
            };

            return res;
        };
    },
});
