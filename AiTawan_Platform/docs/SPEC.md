# AiTawan-Platform — Specification

## 1. Concept
A Node-RED style visual programming environment customized for AI and computer vision. Users connect nodes to form continuous processing pipelines.

## 2. UI Layout & Node Anatomy
- **Left Panel (Library):** Displays available nodes categorized by tags (e.g., Core, Logic, AI Vision).
- **Top Panel:** Menu bar and global controls.
- **Center Canvas:** The workspace for dragging, dropping, and connecting nodes.
- **Node Anatomy:** Each node on the canvas displays:
  - Icon & Name
  - Status string (e.g., "1/8" or "Processing")
  - A Gear Icon (⚙)
- **Settings Dialog:** Clicking the gear icon opens a non-modal popup containing an auto-generated form based on the node's Pydantic parameters.

## 3. Data Model (The `msg` Object)
Nodes communicate via a single `NodeMessage` object containing:
- `payload`: A dictionary for standard variables and text data.
- `img`: A string representing the Shared Memory block name where the current image frame is stored.
CRITICAL: This is a Node-RED, CiRA Core, n8n style visual node platform, NOT a chatbot or LLM agent. You MUST NOT create chat-related schemas (e.g., TextMessage, CommandMessage). Strictly implement ONLY NodeMessage, NodeSpec, and ParamSpec.

## 4. Scripting & Customization
- **Python Script Node:** A built-in node where the settings popup provides a code editor. Users can write raw Python to modify `msg.payload` or `msg.img` directly.
- **Plugin System:** External plugins are loaded automatically from `C:\AiTawan-Plugins`. Users are provided with a `BaseNode` template to write custom logic without accessing or altering the core engine codebase.