import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODE_NAME = "ZiggartGGUFVisionPromptTemplates";

let _templateCatalogPromise = null;

function fetchTemplateCatalog() {
    if (!_templateCatalogPromise) {
        _templateCatalogPromise = api
            .fetchApi("/ziggart/vlm_prompt_templates")
            .then(async (resp) => {
                if (!resp.ok) {
                    throw new Error(`HTTP ${resp.status}`);
                }
                return await resp.json();
            })
            .catch((err) => {
                _templateCatalogPromise = null;
                throw err;
            });
    }
    return _templateCatalogPromise;
}

const SAMPLING_WIDGET_NAMES = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "presence_penalty",
    "max_tokens",
    "context_size",
];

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
        } catch (_e) {
            // Ignore in non-DOM test environments
        }
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "Ziggart.VLMPromptTemplates",

    async setup() {
        try {
            await fetchTemplateCatalog();
        } catch (_err) {
            // Will retry lazily when a node selector changes
        }
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== TARGET_NODE_NAME) return;

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            this._ziggartConfiguring = true;
            try {
                return origConfigure ? origConfigure.apply(this, arguments) : undefined;
            } finally {
                this._ziggartConfiguring = false;
            }
        };

        const origNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origNodeCreated ? origNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            const getW = (name) => node.widgets?.find((w) => w.name === name);

            let applySeq = 0;

            const applySelectedTemplate = async (options = {}) => {
                const { preserveReasoningEffort = false } = options;
                const seq = ++applySeq;
                try {
                    const catalog = await fetchTemplateCatalog();
                    if (seq !== applySeq || !catalog || !catalog.models) return;

                    const modelWidget = getW("model_preset");
                    const thinkingWidget = getW("thinking_mode");
                    const detailWidget = getW("detail_level");
                    const systemWidget = getW("system_prompt");
                    const userWidget = getW("user_prompt");

                    const modelName = modelWidget?.value || catalog.default_model;
                    const entry =
                        catalog.models[modelName] ||
                        catalog.models["Generic VLM (Universal Fallback)"];
                    if (!entry) return;

                    const modeKey = thinkingWidget?.value ? "thinking" : "non_thinking";
                    const modePrompts = entry[modeKey] || entry.non_thinking;
                    if (!modePrompts) return;

                    const detailLevel = detailWidget?.value || "medium";
                    const guidance =
                        catalog.detail_guidance?.[detailLevel] ||
                        catalog.detail_guidance?.medium ||
                        "";

                    const nextSys = String(modePrompts.system || "").trim();
                    const baseUser = String(modePrompts.user || "").trim();
                    const nextUser = guidance ? `${baseUser}\n\n${guidance}` : baseUser;

                    setWidgetValue(systemWidget, nextSys);
                    setWidgetValue(userWidget, nextUser);

                    const sampling = modePrompts.sampling || {};
                    for (const key of SAMPLING_WIDGET_NAMES) {
                        if (sampling[key] !== undefined) {
                            setWidgetValue(getW(key), sampling[key]);
                        }
                    }

                    if (!preserveReasoningEffort) {
                        const effortWidget = getW("reasoning_effort");
                        if (effortWidget) {
                            setWidgetValue(effortWidget, modePrompts.default_reasoning_effort || "auto");
                        }
                    }

                    app.graph?.setDirtyCanvas?.(true, true);
                } catch (_err) {
                    // Keep existing widget contents if backend catalog fetch fails
                }
            };

            for (const triggerName of ["model_preset", "thinking_mode", "detail_level"]) {
                const w = getW(triggerName);
                if (!w) continue;
                const origCb = w.callback;
                w.callback = function () {
                    const cbRes = origCb ? origCb.apply(this, arguments) : undefined;
                    if (!node._ziggartConfiguring) {
                        applySelectedTemplate({
                            preserveReasoningEffort: triggerName === "detail_level",
                        });
                    }
                    return cbRes;
                };
            }

            const effortWidget = getW("reasoning_effort");
            if (effortWidget) {
                const origEffortCb = effortWidget.callback;
                effortWidget.callback = function () {
                    const cbRes = origEffortCb ? origEffortCb.apply(this, arguments) : undefined;
                    if (!node._ziggartConfiguring) {
                        const modelName = getW("model_preset")?.value || "";
                        const thinkingOn = Boolean(getW("thinking_mode")?.value);
                        const eff = String(effortWidget.value || "auto").trim().toLowerCase();
                        const sysW = getW("system_prompt");
                        const maxTokW = getW("max_tokens");

                        if (sysW && typeof sysW.value === "string") {
                            if (modelName === "Muse-Glimmer-1.5-30B" && /^Reasoning strength:\s*\S+/i.test(sysW.value)) {
                                const mg =
                                    eff === "low" || eff === "medium" || eff === "high" || eff === "xhigh"
                                        ? eff
                                        : eff === "max"
                                          ? "xhigh"
                                          : eff === "off"
                                            ? "low"
                                            : thinkingOn
                                              ? "high"
                                              : "low";
                                setWidgetValue(
                                    sysW,
                                    sysW.value.replace(/^Reasoning strength:\s*\S+/i, `Reasoning strength: ${mg}`)
                                );
                            } else if (
                                (modelName === "Inkling-2-Mini" || modelName === "Inkling-2-Small") &&
                                /^Thinking effort level:\s*\S+/i.test(sysW.value)
                            ) {
                                const ink =
                                    eff === "low" || eff === "medium" || eff === "high"
                                        ? eff
                                        : eff === "xhigh" || eff === "max"
                                          ? "high"
                                          : eff === "off"
                                            ? "minimal"
                                            : thinkingOn
                                              ? "low"
                                              : "minimal";
                                setWidgetValue(
                                    sysW,
                                    sysW.value.replace(
                                        /^Thinking effort level:\s*\S+/i,
                                        `Thinking effort level: ${ink}`
                                    )
                                );
                            }
                        }

                        if (maxTokW) {
                            const curMax = Number(maxTokW.value) || 0;
                            if ((eff === "high" || eff === "xhigh" || eff === "max") && curMax < 4096) {
                                setWidgetValue(maxTokW, 4096);
                            } else if (eff === "medium" && curMax < 3072) {
                                setWidgetValue(maxTokW, 3072);
                            }
                        }
                    }
                    return cbRes;
                };
            }

            if (typeof node.addWidget === "function") {
                const resetBtn = node.addWidget(
                    "button",
                    "🔄 Reset to Selected Template",
                    null,
                    () => {
                        applySelectedTemplate();
                    }
                );
                if (resetBtn) {
                    resetBtn.serialize = false;
                }
            }

            return r;
        };
    },
});
