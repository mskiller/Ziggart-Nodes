import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from __init__ import NODE_CLASS_MAPPINGS
import glob
import json
import os
import pytest

def get_all_node_classes():
    return NODE_CLASS_MAPPINGS

def test_all_example_workflows():
    workflow_paths = sorted(glob.glob("example_workflows/*.json"))
    assert len(workflow_paths) == 26, f"Expected 26 workflow files, found {len(workflow_paths)}"
    
    node_classes = get_all_node_classes()

    for wf_path in workflow_paths:
        with open(wf_path, "r", encoding="utf-8") as f:
            wf = json.load(f)
        
        nodes_by_id = {node["id"]: node for node in wf.get("nodes", [])}
        for link in wf.get("links", []):
            lid, src_id, src_slot, dst_id, dst_slot, ltype = link
            assert src_id in nodes_by_id, f"Workflow {wf_path}: Link {lid} references missing source node {src_id}"
            assert dst_id in nodes_by_id, f"Workflow {wf_path}: Link {lid} references missing target node {dst_id}"
            src_node = nodes_by_id[src_id]
            dst_node = nodes_by_id[dst_id]
            src_outs = src_node.get("outputs", [])
            dst_ins = dst_node.get("inputs", [])
            assert 0 <= src_slot < len(src_outs), (
                f"Workflow {wf_path}: Link {lid} source slot {src_slot} out of range for {src_node.get('type')}"
            )
            assert 0 <= dst_slot < len(dst_ins), (
                f"Workflow {wf_path}: Link {lid} target slot {dst_slot} out of range for {dst_node.get('type')}"
            )
            src_type = src_outs[src_slot].get("type")
            dst_type = dst_ins[dst_slot].get("type")
            assert src_type == dst_type or src_type == "*" or dst_type == "*", (
                f"Workflow {wf_path}: Link {lid} type mismatch {src_node.get('type')}[{src_slot}] ({src_type}) "
                f"-> {dst_node.get('type')}[{dst_slot}] ({dst_type})"
            )

        for node in wf.get("nodes", []):
            node_type = node.get("type")
            # Skip standard ComfyUI utility nodes like Note, Reroute if any
            if node_type in ("Note", "Reroute"):
                continue
            
            # 1. Every Ziggart* node type exists in NODE_CLASS_MAPPINGS
            if not node_type.startswith("Ziggart"):
                continue
            assert node_type in node_classes, f"Workflow {wf_path}: Node type '{node_type}' not found in NODE_CLASS_MAPPINGS"
            
            cls = node_classes[node_type]
            if not hasattr(cls, "INPUT_TYPES"):
                continue
            
            input_types = cls.INPUT_TYPES()
            req = input_types.get("required", {})
            opt = input_types.get("optional", {})
            all_inputs = {**req, **opt}
            
            # 2. Every input pin name on every Ziggart* node exists in its INPUT_TYPES()
            for inp in node.get("inputs", []):
                inp_name = inp.get("name")
                assert inp_name in all_inputs, f"Workflow {wf_path}: Node {node['id']} ({node_type}) input pin '{inp_name}' not found in INPUT_TYPES()"
            
            # 3. Output count and types match RETURN_TYPES
            if hasattr(cls, "RETURN_TYPES"):
                return_types = cls.RETURN_TYPES
                outputs = node.get("outputs", [])
                assert len(outputs) == len(return_types), f"Workflow {wf_path}: Node {node['id']} ({node_type}) output count {len(outputs)} mismatch RETURN_TYPES count {len(return_types)}"
                for idx, out in enumerate(outputs):
                    expected_type = return_types[idx]
                    actual_type = out.get("type")
                    assert actual_type == expected_type, f"Workflow {wf_path}: Node {node['id']} ({node_type}) output {idx} type '{actual_type}' mismatch RETURN_TYPES '{expected_type}'"

            # 4. widgets_values count matches expected non-forceInput widget count
            expected_widgets = []
            for name, spec_tuple in list(req.items()) + list(opt.items()):
                if name == 'prompt_text' and isinstance(spec_tuple, tuple) and len(spec_tuple) > 1 and isinstance(spec_tuple[1], dict) and spec_tuple[1].get('forceInput'):
                    continue
                if spec_tuple and isinstance(spec_tuple, tuple) and len(spec_tuple) > 1 and isinstance(spec_tuple[1], dict) and spec_tuple[1].get('forceInput'):
                    continue
                val = spec_tuple[0] if isinstance(spec_tuple, tuple) else spec_tuple
                opts = spec_tuple[1] if isinstance(spec_tuple, tuple) and len(spec_tuple) > 1 and isinstance(spec_tuple[1], dict) else {}
                is_widget = isinstance(val, list) or val in ('INT', 'FLOAT', 'STRING', 'BOOLEAN')
                if is_widget:
                    expected_widgets.append(name)
                    if name in ('seed', 'noise_seed'):
                        expected_widgets.append('control_after_generate')
            
            widgets_vals = node.get("widgets_values", [])
            assert len(widgets_vals) == len(expected_widgets), f"Workflow {wf_path}: Node {node['id']} ({node_type}) widgets_values count {len(widgets_vals)} does not match expected widget count {len(expected_widgets)} (expected: {expected_widgets}, actual widgets_values: {widgets_vals})"

            # 5. If widgets_values_named is present, verify keys and values align with widgets_values
            if "widgets_values_named" in node:
                wvn = node["widgets_values_named"]
                expected_named = {
                    wname: widgets_vals[idx]
                    for idx, wname in enumerate(expected_widgets)
                    if wname != "control_after_generate"
                }
                assert wvn == expected_named, (
                    f"Workflow {wf_path}: Node {node['id']} ({node_type}) widgets_values_named mismatch"
                )


def test_comfy_manager_node_list_and_pyproject_metadata():
    import tomllib

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    node_list_path = os.path.join(root, "node_list.json")
    assert os.path.isfile(node_list_path), "node_list.json is missing at repository root"
    with open(node_list_path, "r", encoding="utf-8") as f:
        node_list = json.load(f)
    assert isinstance(node_list, dict)
    assert set(node_list.keys()) == set(NODE_CLASS_MAPPINGS.keys()), (
        "node_list.json keys must match NODE_CLASS_MAPPINGS exactly for ComfyUI-Manager discovery"
    )
    for key, desc in node_list.items():
        assert isinstance(desc, str) and desc.strip(), f"Empty description in node_list.json for {key}"

    pyproject_path = os.path.join(root, "pyproject.toml")
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)
    project = data.get("project", {})
    comfy = data.get("tool", {}).get("comfy", {})
    assert project.get("name") == "ziggart-nodes"
    assert project.get("version")
    assert project.get("urls", {}).get("Repository") == "https://github.com/mskiller/Ziggart-Nodes"
    assert comfy.get("PublisherId") == "mskiller"
    assert comfy.get("DisplayName") == "Ziggart Nodes"

