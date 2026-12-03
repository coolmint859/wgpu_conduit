use std::sync::Arc;

use wgpu::rwh::{HasDisplayHandle, HasWindowHandle};

use crate::{CanvasBuilder, CanvasFrame, FrameBuffer, RenderAttachment, context::GpuContext};

/// Represents types that can be used as a rendering surface and target for `wgpu::Surface`.
/// 
/// This is used by the `Canvas` to allow it to be agnostic of the windowing system.
/// It also allows headless mode to be used without requiring a windowing system to be present.
/// 
/// Note that creating a `Canvas` requires a `SurfaceTarget` to be provided, which is then used to create a `wgpu::Surface` for rendering. 
/// 
/// You can use a `winit::Window` as a `SurfaceTarget` when the `winit` feature is enabled.
pub trait SurfaceTarget: HasDisplayHandle + HasWindowHandle {
    /// Returns the dimensions of the rendering surface in pixels
    fn dimensions(&self) -> SurfaceDimensions;
    /// Locks/Unlocks the cursor relative to the rendering surface.
    fn set_cursor_lock(&self, lock: bool);
    /// Request the rendering surface to emit a redraw event to the application.
    fn request_redraw(&self);
}

/// The width and height of the rendering surface in pixels.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct SurfaceDimensions {
    pub width: u32,
    pub height: u32
}

/// Represents the window and rendering surface
pub struct Canvas {
    pub(crate) surface_target: Arc<dyn SurfaceTarget>,
    pub frame_buffer: FrameBuffer,

    is_cursor_locked: bool,
    is_focused: bool,
    frame_number: u32,
}

impl Canvas {
    /// Create a new `Canvas` from a builder.
    pub fn builder() -> CanvasBuilder {
        CanvasBuilder::new()
    }

    /// Creates a new canvas given a winit `Window` and `FrameBuffer`
    pub(crate) fn new(surface_target: Arc<dyn SurfaceTarget>, frame_buffer: FrameBuffer) -> Self {
        Self {
            surface_target,
            frame_buffer,
            is_cursor_locked: false,
            is_focused: false,
            frame_number: 0,
        }
    }

    /// Resize the canvas to fit the window surface
    pub fn resize(&mut self, width: u32, height: u32, context: &GpuContext) {
        if width > 0 && height > 0 {
            self.frame_buffer.resize(width, height, context);
        }
    }

    /// Reset the canvas window to match the configuration width and height
    pub fn reset(&mut self, context: &mut GpuContext) {
        self.resize(self.frame_buffer.config.width, self.frame_buffer.config.height, context);
    }

    /// Set the window cursor lock status
    pub fn set_cursor_lock(&mut self, lock: bool) {
        self.surface_target.set_cursor_lock(lock);
        self.is_cursor_locked = lock;
    }

    /// Retrieve the next canvas frame. This increments the frame counter.
    pub fn next_frame<'a>(&'a mut self) -> Result<CanvasFrame<'a>, wgpu::SurfaceError> {
        let curr_frame = self.frame_number;
        self.frame_number += 1;

        Ok(CanvasFrame { 
            surface: self.frame_buffer.swap_surface()?,
            attachments: &self.frame_buffer.attachments,
            number: curr_frame,
            dimensions: self.dimensions()
        })
    }

    /// Returns a `wgpu::ColorTargetState` for the canvas surface attachment.
    /// 
    /// While all instances of `Canvas` are guarenteed to have a surface attachment, 
    /// this returns an `Option<>` to make it easier to add into pipelines.
    pub fn surface_state(
        &self,
        blend: Option<wgpu::BlendState>,
        write_mask: wgpu::ColorWrites,
    ) -> Option<wgpu::ColorTargetState> {
        self.frame_buffer.surface_state(blend, write_mask)
    }

    /// Returns a `wgpu::ColorTargetState` as defined by the provided `RenderAttachment` implementation and state configurations, if available.
    pub fn color_state(
        &self,
        atm: impl RenderAttachment,
        blend: Option<wgpu::BlendState>,
        write_mask: wgpu::ColorWrites,
    ) -> Option<wgpu::ColorTargetState> {
        self.frame_buffer.color_state(atm, blend, write_mask)
    }

    /// Returns a `wgpu::DepthStencilState` as defined by the provided `RenderAttachment` implementation and state configurations, if available.
    pub fn depth_state(
        &self, 
        atm: impl RenderAttachment, 
        compare: wgpu::CompareFunction, 
        write_enabled: bool
    ) -> Option<wgpu::DepthStencilState>{
        self.frame_buffer.depth_state(atm, compare, write_enabled)
    }

    /// Returns the current dimensions of the canvas in pixels
    pub fn dimensions(&self) -> SurfaceDimensions {
        self.frame_buffer.surface_dimensions()
    }

    /// Returns the current width of the canvas in pixels
    pub fn width(&self) -> u32 {
        self.dimensions().width
    }

    /// Returns the current height of the canvas in pixels
    pub fn height(&self) -> u32 {
        self.dimensions().height
    }

    /// Get the aspect ratio of the canvas
    pub fn aspect(&self) -> f32 {
        self.frame_buffer.surface_aspect()
    }

    /// Get the number of frames presented since application start
    pub fn frame_count(&self) -> u32 {
        self.frame_number
    }

    /// Check if the canvas has the pointer focused on it.
    pub fn is_focused(&self) -> bool {
        self.is_focused
    }

    /// Check if the cursor is locked to the canvas
    pub fn cursor_locked(&self) -> bool {
        self.is_cursor_locked
    }
    
    /// request the window to trigger a redraw event
    pub fn request_redraw(&self) {
        self.surface_target.request_redraw();
    }

    /// Set the canvas to be in the focused state
    pub fn set_focused(&mut self, focused: bool) {
        self.is_focused = focused;
    }
}