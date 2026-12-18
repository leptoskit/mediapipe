# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0](https://github.com/leptoskit/mediapipe/releases/tag/v0.3.0) (2026-12-18)

### Breaking Changes

#### Rename the Rust crate to mediapipe_core

_Owner:_ [@ifiokjr](https://github.com/ifiokjr) · _Review:_ [PR #14](https://github.com/leptoskit/mediapipe/pull/14)

Update Cargo dependencies and Rust imports to `mediapipe_core`. To keep existing
`mediapipe::` imports, add `package = "mediapipe_core"` to the dependency named
`mediapipe`. The LeptosKit runtime plugin name and wire protocol are unchanged.

## [0.2.1](https://github.com/leptoskit/mediapipe/releases/tag/v0.2.1) (2026-12-14)

### Fixes

- **Upgrade leptoskit_bridge to 0.4.0.**
  _Owner:_ [@ifiokjr](https://github.com/ifiokjr) · _Review:_ [PR #6](https://github.com/leptoskit/mediapipe/pull/6)
- **Fix native host registration and plugin APIs.**
  _Owner:_ [@ifiokjr](https://github.com/ifiokjr) · _Review:_ [PR #8](https://github.com/leptoskit/mediapipe/pull/8)
- **Upgrade leptoskit_bridge to 0.5.0.**
  _Owner:_ [@ifiokjr](https://github.com/ifiokjr) · _Review:_ [PR #11](https://github.com/leptoskit/mediapipe/pull/11)
- **Upgrade leptoskit_bridge to 0.5.1.**
  _Owner:_ [@ifiokjr](https://github.com/ifiokjr) · _Review:_ [PR #12](https://github.com/leptoskit/mediapipe/pull/12)
