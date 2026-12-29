# Plan — Flow Execution (Single-Wire, ZMQ, Auto-Yield)

## Goal / Acceptance
1. **Single-Wire Concept:** Replace the old separate Trigger/Data ports with a unified single-wire system. Nodes communicate using a single `NodeMessage` object.
2. **Auto-Yield Scheduler:** The engine must automatically prevent infinite loop crashes without requiring users to place manual "Delay" nodes.
3. **Shared Memory Integration:** The engine must safely pass image references instead of raw image data to maintain high FPS and low memory usage.

## Engine & Scheduler Design
### 1. The `NodeMessage` Object
When a node finishes processing, it emits a `NodeMessage` dictionary containing:
- `payload`: A generic dictionary for variables, states, and text data.
- `img`: A string representing the Shared Memory name (`shm_name`). If no image is present, this is `None`.

### 2. Execution Flow
- The Engine uses `asyncio.Queue` to manage nodes ready for execution.
- When Node A completes its `process(msg)` function, the Engine takes the returned `msg` and routes it to the input of Node B (based on the connected edges).
- **Triggering:** The arrival of the `msg` at Node B automatically triggers Node B's execution. 

### 3. Loop Protection (Auto-Yield)
- **CRITICAL:** To allow users to create cycles (e.g., Node 1 → Node 2 → Node 1) without freezing the Main process, the Engine Scheduler MUST inject an artificial delay.
- **Rule:** After EVERY node execution, the scheduler must call `await asyncio.sleep(0.001)` (1 ms yield) before putting the next node into the execution queue.

### 4. Authorization vs. Execution (ARCHITECTURE RULE)
- **Start Flow / Stop Flow are authorization toggles only.** Start Flow sets `is_running = True` (permission to run). It **never** starts the data flow. Stop Flow sets `is_running = False` and drains the queue.
- **Execution is started only by trigger-source nodes** (`BaseNode.is_trigger_source = True`):
  - **TriggerNode:** runs when its Play button is clicked (`InjectMessage`), and only while the flow is authorized.
  - **AutoTriggerNode:** fires **once per platform session** (when the platform is opened) through its own `on_flow_authorized` hook, as soon as it is part of an authorized flow. A Stop → Start within the same session does not fire it again. Its Play button can still fire it manually.
- `InjectMessage` is rejected, with an immediate error reply, if the target is not a Trigger/AutoTrigger node or the flow is not authorized.
- The Engine never picks nodes to start. It only offers each node the authorization hook.

### 5. Loops & Streaming (e.g. Webcam)
- **TriggerNode has one input port.** A message arriving on it fires the Trigger again and passes the payload and `msg.img` through unchanged.
- **CameraInputNode (1 input / 1 output):** each incoming message captures **one** frame. The frame goes into a shared-memory block for that node (reused every frame), and only its name is sent in `msg.img`.
- **Streaming:** `Trigger → Camera Input → Debug`, plus a wire from `Camera Input → Trigger`. One press of Play starts the loop. It runs at the camera's frame rate (with the 1 ms auto-yield) until **Stop Flow**, which empties the queue and releases the webcam.

### 6. Headless & ZMQ Command Handling
- The Engine runs a ZeroMQ (ZMQ) REP server listening for commands from the UI.
- Commands include: `ActivateFlow`, `DeactivateFlow`, `UpdateParams`, and `StopFlow`.
- The Engine runs a ZMQ PUB socket to broadcast real-time node status updates (e.g., "running", "error", current index) back to the UI.