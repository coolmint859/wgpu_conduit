use core::panic;
use std::fmt::Debug;

use async_store::ResourceError;
use thiserror::Error;

use crate::{CanvasFrame, CommandTarget, RenderAttachment, context::{BindGroupId, GpuContext, PipelineId}, execution::DrawCall};

/// Errors that occur during command dependency resolution
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Error)]
pub enum ResolveError {
    /// A resource couldn't be resolved before command recording
    #[error("resolution failed due to resource error: {:?}", err)]
    Resource {
        /// The target resource id
        target: CommandTarget,
        /// The specific error that occurred when querying the resource
        err: ResourceError
    },
    /// The configured pipeline does not match the expected type for the command
    #[error("the pipeline provided for the command mismatches the expected type")]
    MismatchedPipeline(PipelineId)
}

/// Represents commands that can submitted and recorded by a `GpuExecutor` implementation.
pub trait GpuCommand: Debug {
    /// Resolve the resources of this `GpuCommand`.
    /// 
    /// An `Ok(())` signals all resources used by this command are ready and it's safe to call `record()`.
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), ResolveError>;

    /// Record this command using the provided encoder in the provided `GpuContext`
    /// 
    /// It's assumed that upon calling all command resources are ready, however for commands 
    /// that are unrelated but recorded with the same executor, this isn't strictly necessary.
    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, context: &GpuContext);
}

/// A color attachment for use in a `DrawCommand`.
#[derive(Debug, Clone)]
pub struct ColorAttachment {
    pub view: wgpu::TextureView,
    pub clear_color: Option<wgpu::Color>
}

impl ColorAttachment {
    /// Converts `self` into a `wgpu::RenderPassColorAttachment`
    pub fn into_desc<'a>(&'a self) -> wgpu::RenderPassColorAttachment<'a> {
        let load_op = match self.clear_color {
            Some(color) => wgpu::LoadOp::Clear(color),
            None => wgpu::LoadOp::Load,
        };
        
        wgpu::RenderPassColorAttachment {
            view: &self.view,
            ops: wgpu::Operations {
                load: load_op,
                store: wgpu::StoreOp::Store,
            },
            resolve_target: None,
            depth_slice: None
        }
    }
}

/// A depth attachment for use in a `DrawCommand`.
#[derive(Debug, Clone)]
pub struct DepthAttachment {
    pub view: wgpu::TextureView,
    pub op: DepthLoadOp
}

impl DepthAttachment {
    /// Converts `self` into a `wgpu::RenderPassDepthStencilAttachment`
    pub fn into_desc<'a>(&'a self) -> wgpu::RenderPassDepthStencilAttachment<'a> {
        let load_op = match self.op {
            DepthLoadOp::Clear(value) => Some(wgpu::LoadOp::Clear(value)),
            DepthLoadOp::Load => Some(wgpu::LoadOp::Load),
            DepthLoadOp::None => None,
        };

        let depth_ops = load_op.map(|op| {
            wgpu::Operations {
                load: op,
                store: wgpu::StoreOp::Store
            }
        });

        wgpu::RenderPassDepthStencilAttachment {
            view: &self.view,
            depth_ops,
            stencil_ops: None
        }
    }
}

/// The load operation for a depth attachment.
#[derive(Debug, Clone)]
pub enum DepthLoadOp {
    /// Clear the depth texture to the provided value (typically 1.0)
    Clear(f32),
    /// Load in the current contents of the depth texture
    Load,
    /// No depth operations.
    None,
}

/// Renders elements through `DrawCall` implementations using a `wgpu::RenderPass`
#[derive(Debug)]
pub struct DrawCommand {
    /// The set of draw calls to issue when recording the command.
    draw_calls: Vec<Box<dyn DrawCall>>,
    /// The set of color attachments
    color_attachments: Vec<ColorAttachment>,
    /// The depth/stencil attachment, if any
    depth_attachment: Option<DepthAttachment>,
}

impl DrawCommand {
    /// Create a new draw command
    pub fn new() -> Self {
        Self {
            draw_calls: Vec::new(),
            color_attachments: Vec::new(),
            depth_attachment: None
        }
    }

    /// Create a `DrawCommand` for a standard main pass (with surface color attachment and depth attachment)
    /// 
    /// ## PANICS 
    /// 
    /// If the `CanvasFrame` does not have a depth attachment matching the `RenderAttachment` implementation.
    pub fn standard(
        frame: &CanvasFrame<'_>, 
        clear_color: Option<wgpu::Color>,
        depth_atm: impl RenderAttachment,
        depth_op: DepthLoadOp,
    ) -> Self {
        let surface_atm = frame.surface_attachment(clear_color);
        let depth_atm = match frame.depth_attachment(depth_atm, depth_op) {
            Some(depth) => depth,
            None => { panic!("CanvasFrame does not have a depth attachment.");}
        };

        let draw_cmd = DrawCommand::new()
            .with_color_atm(surface_atm)
            .with_depth_atm(depth_atm);

        draw_cmd
    }

    /// Create a `DrawCommand` for a standard main pass (with just surface color attachment, no depth)
    pub fn standard_no_depth(frame: &CanvasFrame<'_>, clear_color: Option<wgpu::Color>) -> Self {
        let surface_atm = frame.surface_attachment(clear_color);
        let draw_cmd = DrawCommand::new()
            .with_color_atm(surface_atm);

        draw_cmd
    }

    /// Add a set of `DrawCall` implementations to the `DrawCommand`.
    /// 
    /// Calls are issued sequentially in insertion order.
    pub fn with_draws(mut self, draws: impl IntoIterator<Item = impl DrawCall + 'static>) -> Self {
        for draw in draws {
            self.draw_calls.push(Box::new(draw));
        }
        self
    }

    /// Add a `DrawCall` into the `DrawCommand`.
    /// 
    /// Calls are issued sequentially in insertion order.
    pub fn with_draw(mut self, draw: impl DrawCall + 'static) -> Self {
        self.add_draw(draw);
        self
    }

    /// Add a `DrawCall` into the `DrawCommand`.
    /// 
    /// Calls are issued sequentially in insertion order.
    pub fn add_draw(&mut self, draw: impl DrawCall + 'static) {
        self.draw_calls.push(Box::new(draw));
    }

    /// Returns `true` if at least one `DrawCall` was added to the `DrawCommand`, `false` otherwise
    pub fn has_draws(&self) -> bool {
        return !self.draw_calls.is_empty()
    }

    /// Add a `ColorAttachment` to the `DrawCommand`
    pub fn with_color_atm(mut self, color: ColorAttachment) -> Self {
        self.color_attachments.push(color);
        self
    }

    /// Add a `DepthAttachment` to the `DrawCommand`
    pub fn with_depth_atm(mut self, depth: DepthAttachment) -> Self {
        self.depth_attachment = Some(depth);
        self
    }
}

impl GpuCommand for DrawCommand {
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), ResolveError> {
        for draw_call in &mut self.draw_calls {
            draw_call.resolve(context)?
        }

        Ok(())
    }

    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, context: &GpuContext) {
        let mut color_attachments = Vec::new();
        for atm in &mut self.color_attachments {
            color_attachments.push(Some(atm.into_desc()))
        };

        let depth_stencil_attachment = self.depth_attachment
            .as_ref()
            .map(|atm| atm.into_desc());

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Render Pass"),
            color_attachments: &color_attachments,
            depth_stencil_attachment,
            ..Default::default()
        });

        for mut draw_call in std::mem::take(&mut self.draw_calls) {
            draw_call.invoke(&mut render_pass, context);
        }
    }
}

/// The resolved resource targets for a `ComputeCommand`. Created on call to `resolve()`, dopped on call to `record()`
#[derive(Debug, Clone)]
pub struct ComputeCommandTargets {
    /// the compute pipeline used by the `ComputeCommand`
    pipeline: wgpu::ComputePipeline,
    /// The bind groups used by the `ComputeCommand`
    bind_groups: Vec<wgpu::BindGroup>,
}

/// Dispatches a compute shader to the gpu
#[derive(Debug, Clone)]
pub struct ComputeCommand {
    pip_id: PipelineId,
    bind_groups: Vec<BindGroupId>,
    workgroups: (u32, u32, u32),

    resolved_targets: Option<ComputeCommandTargets>,
}

impl ComputeCommand {
    pub fn new(pip_id: PipelineId, workgroups: (u32, u32, u32)) -> Self {
        Self {
            pip_id,
            workgroups,
            bind_groups: Vec::new(),
            resolved_targets: None,
        }
    }

    /// Add a set of bind groups to the draw command
    pub fn with_bind_groups(mut self, bind_groups: &[BindGroupId]) -> Self {
        self.bind_groups.extend_from_slice(bind_groups);
        self
    }
}

impl GpuCommand for ComputeCommand {
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), ResolveError> {
        let pipeline = context
            .get_pipeline(&self.pip_id)
            .map_err(|err| 
                ResolveError::Resource { target: self.pip_id.into(), err }
            )?
            .to_compute()
            .ok_or(ResolveError::MismatchedPipeline(self.pip_id))?
            .clone();

        let mut bind_groups = Vec::new();
        for bg_id in &self.bind_groups {
            let bind_group = context.get_bind_group(bg_id)
                .map_err(|err| 
                    ResolveError::Resource { target: (*bg_id).into(), err }
                )?;
            bind_groups.push((*bind_group).clone())
        }

        self.resolved_targets = Some(ComputeCommandTargets {
            pipeline,
            bind_groups
        });

        Ok(())
    }

    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, _context: &GpuContext) {
        if let Some(targets) = self.resolved_targets.take() {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Compute Pass"),
                ..Default::default()
            });

            compute_pass.set_pipeline(&targets.pipeline);

            for (idx, bind_group) in targets.bind_groups.iter().enumerate() {
                compute_pass.set_bind_group(idx as u32, bind_group, &[]);
            }

            let (wx, wy, wz) = self.workgroups;
            compute_pass.dispatch_workgroups(wx, wy, wz);
        }
    }
}