//! The GPU of the Switch 2's T239: an NVIDIA Ampere GPU, shader model
//! 8.6 (public: switchbrew, "Switch 2: Tegra T239", a 1536-core Ampere
//! GPU).
//!
//! Nothing here runs yet: no device model, method classes or interpreter
//! exist for it. What there is: the shader module, which decodes the
//! instruction set of shader model 8.6 (Volta's 128-bit encoding, as
//! Turing and Ampere extend it) and disassembles it the way NVIDIA's
//! disassembler prints it, checked against a corpus of NVIDIA's own
//! disassembly.

pub mod shader;
