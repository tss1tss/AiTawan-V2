"""Node Builder: create / edit plugin boxes from templates (used by the UI dialog).

Pure Python + shared schemas (no Qt, no Engine): safe for the UI process to import.
"""

from AiTawan.nodebuilder.codegen import (
    BuilderError,
    builtin_export_problem,
    builtin_nodes_dir,
    check_user_code,
    normalized_ports,
    settings_variables,
    create_plugin,
    export_builtin,
    load_design,
    read_manifest,
    render_nodes_module,
    render_spec_module,
    set_plugin_enabled,
    update_plugin,
)
from AiTawan.nodebuilder.design import (
    MAX_INPUTS,
    MAX_OUTPUTS,
    PARAM_TYPES,
    TEMPLATES,
    OUTPUT_CONTENTS,
    NodeDesign,
    PortDesign,
    suggest_node_type,
    suggest_param_name,
    suggest_plugin_id,
    validate_design,
)

__all__ = [
    "MAX_INPUTS", "MAX_OUTPUTS", "PARAM_TYPES", "TEMPLATES", "BuilderError", "NodeDesign",
    "OUTPUT_CONTENTS", "PortDesign", "check_user_code", "normalized_ports", "settings_variables",
    "builtin_export_problem", "builtin_nodes_dir", "create_plugin", "export_builtin", "load_design", "read_manifest",
    "render_nodes_module", "render_spec_module", "set_plugin_enabled", "suggest_node_type",
    "suggest_param_name", "suggest_plugin_id", "update_plugin", "validate_design",
]
