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

function setTextWidgetValue(widget, text) {
    if (!widget) return;
    widget.value = text;
    if (widget.inputEl) {
        widget.inputEl.value = text;
    }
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

            const applySelectedTemplate = async () => {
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

                    setTextWidgetValue(systemWidget, nextSys);
                    setTextWidgetValue(userWidget, nextUser);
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
                        applySelectedTemplate();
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
