"""Built-in nodes of AiTawan Platform (compiled into the program).

``BUILTIN_NODES`` is the ONLY list of built-in nodes: the Engine registers exactly these
classes and the UI's Node Library shows what the Engine reports (in this order).

Add a built-in node:    put ``<module>.py`` (and the icon ``<NodeType>.svg``) in this folder,
                        add one import line and one entry in ``BUILTIN_NODES`` below, rebuild.
                        The Node Builder's "Export as built-in node" does exactly this.
Remove a built-in node: delete its module (and icon), delete its import line and its entry
                        below, delete its tests, rebuild. Flows that still contain the node
                        show it as an unknown node.
"""

from AiTawan.builtin_nodes.ai_models import ClassificationModelNode, ObjectDetectionModelNode
from AiTawan.builtin_nodes.auto_trigger import AutoTriggerNode
from AiTawan.builtin_nodes.camera_input import CameraInputNode
from AiTawan.builtin_nodes.debug_node import DebugNode
from AiTawan.builtin_nodes.delay_node import DelayNode
from AiTawan.builtin_nodes.image_slide import ImageSlideNode
from AiTawan.builtin_nodes.python_script import PythonScriptNode
from AiTawan.builtin_nodes.trigger import TriggerNode

from AiTawan.builtin_nodes.gray import GrayNode
# (node builder: new built-in imports go above this line)

BUILTIN_NODES = [
    AutoTriggerNode,
    TriggerNode,
    DebugNode,
    DelayNode,
    PythonScriptNode,
    CameraInputNode,
    ImageSlideNode,
    ClassificationModelNode,
    ObjectDetectionModelNode,
    GrayNode,
    # (node builder: new built-in nodes go above this line)
]

__all__ = ["BUILTIN_NODES"] + [cls.__name__ for cls in BUILTIN_NODES]
