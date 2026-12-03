import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const FEEDBACK_NODES = new Set([
    "ZiggartFolderImageQueueLoader",
    "ZiggartVisionPromptTxtSaver",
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

function parseFiniteNumber(rawVal, fallback) {
    if (rawVal === undefined || rawVal === null || rawVal === "") return fallback;
    const num = Number(rawVal);
    return Number.isFinite(num) ? num : fallback;
}

function setWidgetValueWithEvents(widget, value) {
    if (!widget) return;
    widget.value = value;
    if (widget.inputEl) {
        widget.inputEl.value = value;
        widget.inputEl.dispatchEvent(new Event("input", { bubbles: true }));
        widget.inputEl.dispatchEvent(new Event("change", { bubbles: true }));
    }
}

api.addEventListener("ziggart-node-feedback", (event) => {
    const detail = event?.detail;
    if (!detail || detail.node_id === undefined) return;
    const node = findNodeByAnyId(app.graph, detail.node_id);
    if (!node || !FEEDBACK_NODES.has(node.comfyClass || node.type)) return;
    const w = node.widgets?.find((widget) => widget.name === detail.widget_name);
    if (w) {
        setWidgetValueWithEvents(w, detail.value);
        app.graph?.setDirtyCanvas?.(true, true);
    }
});

function getWidget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}

function setStatusWidgetValue(node, text) {
    const w = getWidget(node, "status_text");
    if (!w) return;
    setWidgetValueWithEvents(w, text);
    app.graph?.setDirtyCanvas?.(true, true);
}

function getScanState(node) {
    if (!node._ziggartScanState) {
        node._ziggartScanState = { seq: 0, controller: null, removed: false };
    }
    return node._ziggartScanState;
}

async function fetchFolderScan(node) {
    const scanState = getScanState(node);
    if (scanState.removed) return null;

    if (scanState.controller) {
        scanState.controller.abort();
        scanState.controller = null;
    }

    const folderPath = getWidget(node, "folder_path")?.value || "";
    if (!folderPath.trim()) {
        ++scanState.seq;
        setStatusWidgetValue(
            node,
            "Enter a folder_path and click '🔍 Scan Folder & Count Queues'."
        );
        return null;
    }

    const mySeq = ++scanState.seq;
    const ac = typeof AbortController !== "undefined" ? new AbortController() : null;
    scanState.controller = ac;

    const payload = {
        folder_path: folderPath,
        image_index: parseFiniteNumber(getWidget(node, "image_index")?.value, 0),
        sort_method: getWidget(node, "sort_method")?.value || "natural_alphabetical",
        include_subfolders: Boolean(getWidget(node, "include_subfolders")?.value),
        skip_existing_txt: Boolean(getWidget(node, "skip_existing_txt")?.value),
        loop_index: Boolean(getWidget(node, "loop_index")?.value),
        filename_filter: getWidget(node, "filename_filter")?.value || "",
        seed: parseFiniteNumber(getWidget(node, "seed")?.value, 42),
    };

    try {
        const res = await api.fetchApi("/ziggart/folder_queue/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
            ...(ac ? { signal: ac.signal } : {}),
        });
        let data = null;
        try {
            data = await res.json();
        } catch (_jsonErr) {
            data = null;
        }
        if (scanState.removed || mySeq !== scanState.seq) {
            return null;
        }
        if (!res.ok) {
            const errMsg =
                data?.status_text ||
                data?.error ||
                `⚠️ Folder scan failed (HTTP ${res.status})`;
            setStatusWidgetValue(node, errMsg);
            return data;
        }
        if (data?.status_text !== undefined) {
            setStatusWidgetValue(node, data.status_text);
        }
        return data;
    } catch (err) {
        if (err?.name === "AbortError" || scanState.removed || mySeq !== scanState.seq) {
            return null;
        }
        setStatusWidgetValue(node, `⚠️ Folder scan error: ${err?.message || err}`);
        return null;
    } finally {
        if (scanState.controller === ac) {
            scanState.controller = null;
        }
    }
}

app.registerExtension({
    name: "Ziggart.FolderImageQueue",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "ZiggartFolderImageQueueLoader") {
            return;
        }

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            this._ziggartConfigured = true;
            if (this._ziggartCtrlDefaultTimer !== undefined && this._ziggartCtrlDefaultTimer !== null) {
                clearTimeout(this._ziggartCtrlDefaultTimer);
                this._ziggartCtrlDefaultTimer = null;
            }
            return onConfigure ? onConfigure.apply(this, arguments) : undefined;
        };

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            const scanState = getScanState(node);
            scanState.removed = false;

            let isRemoved = false;
            let isBatchQueuing = false;
            let scanDebounceTimer = null;

            // Default control_after_generate on image_index to 'increment' for newly created nodes
            node._ziggartCtrlDefaultTimer = setTimeout(() => {
                node._ziggartCtrlDefaultTimer = null;
                if (isRemoved || node._ziggartConfigured) return;
                const ctrlWidget = getWidget(node, "control_after_generate");
                if (ctrlWidget && (!ctrlWidget.value || ctrlWidget.value === "randomize")) {
                    setWidgetValueWithEvents(ctrlWidget, "increment");
                }
            }, 0);

            const folderWidget = getWidget(node, "folder_path");
            if (folderWidget?.inputEl) {
                folderWidget.inputEl.placeholder =
                    "e.g. J:\\dataset\\images (supports jpg, png, webp, bmp, tiff, etc.)";
            }

            // Debounced auto-scan when folder settings change (250ms)
            const debouncedScanFolder = () => {
                if (isRemoved || isBatchQueuing) return;
                if (scanDebounceTimer !== null) {
                    clearTimeout(scanDebounceTimer);
                }
                scanDebounceTimer = setTimeout(() => {
                    scanDebounceTimer = null;
                    if (!isRemoved && !isBatchQueuing) {
                        fetchFolderScan(node);
                    }
                }, 250);
            };
            const origOnRemoved = this.onRemoved;
            this.onRemoved = function () {
                isRemoved = true;
                scanState.removed = true;
                if (scanState.controller) {
                    scanState.controller.abort();
                    scanState.controller = null;
                }
                if (node._ziggartCtrlDefaultTimer !== undefined && node._ziggartCtrlDefaultTimer !== null) {
                    clearTimeout(node._ziggartCtrlDefaultTimer);
                    node._ziggartCtrlDefaultTimer = null;
                }
                if (scanDebounceTimer !== null) {
                    clearTimeout(scanDebounceTimer);
                    scanDebounceTimer = null;
                }
                if (origOnRemoved) return origOnRemoved.apply(this, arguments);
            };

            const watchedNames = [
                "folder_path",
                "image_index",
                "sort_method",
                "include_subfolders",
                "skip_existing_txt",
                "loop_index",
                "filename_filter",
                "seed",
            ];
            for (const wName of watchedNames) {
                const w = getWidget(node, wName);
                if (!w) continue;
                const origCb = w.callback;
                w.callback = function () {
                    if (origCb) origCb.apply(this, arguments);
                    debouncedScanFolder();
                };
            }

            // Button 1: Scan Folder & Count Queues
            if (typeof this.addWidget === "function") {
                const scanBtn = this.addWidget(
                    "button",
                    "🔍 Scan Folder & Count Queues",
                    null,
                    async () => {
                        await fetchFolderScan(node);
                    }
                );
                if (scanBtn) scanBtn.serialize = false;

                // Button 2: Reset Index to 0
                const resetBtn = this.addWidget(
                    "button",
                    "🔄 Reset Index to 0",
                    null,
                    async () => {
                        const idxWidget = getWidget(node, "image_index");
                        if (idxWidget) {
                            setWidgetValueWithEvents(idxWidget, 0);
                        }
                        await fetchFolderScan(node);
                    }
                );
                if (resetBtn) resetBtn.serialize = false;

                // Button 3: Queue All Remaining Images (1-by-1)
                const queueBtn = this.addWidget(
                    "button",
                    "▶️ Queue All Remaining Images (1-by-1)",
                    null,
                    async () => {
                        if (isBatchQueuing || isRemoved) return;
                        if (scanDebounceTimer !== null) {
                            clearTimeout(scanDebounceTimer);
                            scanDebounceTimer = null;
                        }
                        isBatchQueuing = true;
                        try {
                            const scan = await fetchFolderScan(node);
                            if (isRemoved || !scan || !scan.ok) {
                                return;
                            }
                            const totalNeeded = Number(scan.queues_needed || 0);
                            if (totalNeeded <= 0) {
                                return;
                            }

                            const idxWidget = getWidget(node, "image_index");
                            const ctrlWidget = getWidget(node, "control_after_generate");
                            const prevCtrl = ctrlWidget ? ctrlWidget.value : undefined;
                            const skipExisting = Boolean(getWidget(node, "skip_existing_txt")?.value);

                            let startIdx = parseFiniteNumber(idxWidget?.value, 0);
                            if (startIdx < 0 || startIdx >= totalNeeded) {
                                startIdx = 0;
                            }

                            const runsToQueue = skipExisting ? totalNeeded : (totalNeeded - startIdx);
                            if (ctrlWidget) {
                                setWidgetValueWithEvents(ctrlWidget, "fixed");
                            }
                            let queueFailed = false;
                            try {
                                for (let step = 0; step < runsToQueue; step++) {
                                    if (isRemoved) break;
                                    const targetIdx = skipExisting ? 0 : (startIdx + step);
                                    if (idxWidget) {
                                        setWidgetValueWithEvents(idxWidget, targetIdx);
                                    }
                                    setStatusWidgetValue(
                                        node,
                                        `🚀 Enqueuing [${step + 1}/${runsToQueue}] (Index ${targetIdx})...`
                                    );
                                    try {
                                        await app.queuePrompt(0, 1);
                                    } catch (err) {
                                        queueFailed = true;
                                        if (!isRemoved) {
                                            setStatusWidgetValue(
                                                node,
                                                `⚠️ Failed to enqueue run ${step + 1}/${runsToQueue} (Index ${targetIdx}): ${err?.message || err}`
                                            );
                                        }
                                        break;
                                    }
                                }
                            } finally {
                                if (!isRemoved && ctrlWidget && prevCtrl !== undefined) {
                                    setWidgetValueWithEvents(ctrlWidget, prevCtrl);
                                }
                            }

                            if (!isRemoved && !queueFailed) {
                                setStatusWidgetValue(
                                    node,
                                    `✅ Queued ${runsToQueue} run(s)${skipExisting ? " (skip_existing_txt mode)" : ` (Index ${startIdx} → ${totalNeeded - 1})`} into ComfyUI!\n` +
                                        `📊 Total Images in Queue Batch: ${runsToQueue} / ${totalNeeded}`
                                );
                            }
                        } finally {
                            isBatchQueuing = false;
                        }
                    }
                );
                if (queueBtn) queueBtn.serialize = false;
            }

            return r;
        };
    },
});
