//! Pure-Rust scene, world document, asset metadata, narrative, water, weather,
//! scripting, and span profiler types shared by `aether-render` and `aether-core`.
//!
//! This crate intentionally has no audio, physics, navigation, or native system
//! library dependencies so `aether-render` can be embedded cleanly across platforms.

pub mod asset_meta;
pub mod narrative;
pub mod profiler;
pub mod scene;
pub mod scripting;
pub mod water;
pub mod weather;
pub mod world_doc;

pub use asset_meta::{
    AiProvenance, AssetId, AssetMeta, AssetRegistry, ASSET_META_EXT, ASSET_META_SCHEMA_VERSION,
};
pub use narrative::{
    DialogueChoiceSnapshot, DialogueRunner, DialogueStepSnapshot, ImportedStory, InkImporter,
    NarrativeEffect, NarrativeState, NarrativeValue, QuestGraph, QuestNode, QuestStatus,
    YarnImporter,
};
pub use scene::{
    apply_colorblind_filter, Anchor, ColorblindMode, CompareOp, DialogueChoiceSpec,
    DialogueNodeSpec, DialogueTree, DualSenseHaptics, EditorCommand, EntityNode, FocusDir,
    GamepadKind, HudDocument, HudWidgetKind, HudWidgetSpec, InputBinding, InputContext,
    InputSource, InputSystem, InventoryLayoutSpec, InventorySlotState, LocaleTable, LogicAction,
    LogicContext, LogicEdge, LogicGraph, LogicNode, LogicNodeKind, LogicTrigger, MathOpKind,
    MenuItemKind, MenuItemSpec, MenuScreenSpec, ObjectPool, PrefabDef, PrefabNodeSpec,
    PrefabOverride, SceneGraph, UiActivationResult, UiLayoutEngine, UiNode, UiNodeKind, UiQuad,
    UndoStack,
};
pub use water::{
    BuoyancyBody, BuoyancyPontoon, OceanConfig, OceanWaveBand, RiverControlPoint, RiverSpline,
    SeaStatePreset, WaterSample, WaterWorld,
};
pub use weather::{
    kelvin_to_rgb, LightningEvent, SolarState, TimeOfDay, WeatherPreset, WeatherProfile,
    WeatherSystem, WindField3D,
};
