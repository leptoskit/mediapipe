---
mediapipe_core: breaking
---

# Rename the Rust crate to mediapipe_core

Update Cargo dependencies and Rust imports to `mediapipe_core`. To keep existing
`mediapipe::` imports, add `package = "mediapipe_core"` to the dependency named
`mediapipe`. The LeptosKit runtime plugin name and wire protocol are unchanged.
