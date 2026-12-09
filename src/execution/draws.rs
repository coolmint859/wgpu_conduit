use std::{fmt::Debug, ops::{Deref, Range}};

use crate::{ResolveError, context::{BindGroupId, BufferId, GpuContext, PipelineId}};

/// Represents the set of operations for rendering an element using a `DrawCommand`
pub trait DrawCall: Debug {
    /// Resolves the resources used by this `DrawCall`.
    /// 
    /// An `Ok(())` signals all required resources are ready and it's safe to call `invoke()`.
    fn resolve(&mut self, context: &GpuContext) ->  Result<(), ResolveError>;

    /// Issues this `DrawCall` on the provided `wgpu::RenderPass` within the provided `GpuContext`
    fn invoke(&mut self, pass: &mut wgpu::RenderPass, context: &GpuContext);
}

/// The resolved resource targets for a `IndexedDraw`. Created on call to `resolve()`, dopped on call to `invoke()`
#[derive(Debug, Clone)]
struct IndexedDrawTargets {
    /// The render pipeline of the `IndexedDraw` call.
    pipeline: wgpu::RenderPipeline,
    /// The bind groups of the `IndexedDraw` call.
    bind_groups: Vec<wgpu::BindGroup>,
    /// The vertex buffers of the `IndexedDraw` call.
    vertex_buffers: Vec<wgpu::Buffer>,
    /// The index buffer and format of the `IndexedDraw` call.
    /// 
    /// If set, `RenderPass::draw_indexed()` is called, otherwise `RenderPass::draw()` is called.
    index_state: Option<(wgpu::Buffer, wgpu::IndexFormat)>,
}

/// Renders elements with an indexed or non-indexed draw call
/// 
/// When `resolve()` is called, it temporarily stores the resolved resources in an `Option`. This technically makes it stateful.
/// However when `invoke()` is called, the targets are reset to `None`. This eliminates any potential data leaks from the `GpuContext`,
/// as well as discouraging storing draw calls, since there is no practical benefit of storing them.
/// 
/// When used in a `DrawCommand`, `resolve()` is always called first, and `invoke()` is only called if `resolve()` returns an `Ok(())`.
/// This ensures drawing elements is only done when it's guaranteed all resources for the draw call are ready.
#[derive(Debug, Clone)]
pub struct IndexedDraw {
    /// The id to the pipeline the draw call will use
    pip_id: PipelineId,
    /// The set of bind groups used in the pipeline's shader
    bind_groups: Vec<BindGroupId>,
    /// The set of vertex buffers used in the draw call
    vertex_buffers: Vec<BufferId>,
    /// Optional index buffer. When set, `element_range` must be proportional to the size of this buffer.
    index_buffer: Option<(BufferId, wgpu::IndexFormat)>,
    /// The range of elements (vertices/indices) to draw with the pipeline
    element_range: Range<u32>,
    /// The range of instances to draw with the pipeline.
    instance_range: Range<u32>,
    /// the targets of a indexed draw call. Set on call to `resolve()`, cleared on call to `invoke()`
    resolved_targets: Option<IndexedDrawTargets>
}

impl IndexedDraw {
    pub fn new(pip_id: PipelineId, element_range: Range<u32>) -> Self {
        Self {
            pip_id,
            element_range,
            bind_groups: Vec::new(),
            vertex_buffers: Vec::new(),
            index_buffer: None,
            instance_range: 0..1,
            resolved_targets: None,
        }
    }

    /// Add a set of vertex buffers to the draw call.
    pub fn with_vertex_buffers(mut self, buffers: &[BufferId]) -> Self {
        self.vertex_buffers.extend_from_slice(buffers);
        self
    }

    /// Add an index buffer to the draw call.
    pub fn with_index_buffer(mut self, buffer: BufferId, format: wgpu::IndexFormat) -> Self {
        self.index_buffer = Some((buffer, format));
        self
    }

    /// Add a set of bind groups to the draw call
    pub fn with_bind_groups(mut self, groups: &[BindGroupId]) -> Self {
        self.bind_groups.extend_from_slice(groups);
        self
    }

    /// Set the range of instances to draw. Must have a corresponding instance buffer that is at least as large as the maximum value in `range`.
    pub fn with_instances(mut self, range: Range<u32>) -> Self {
        self.instance_range = range;
        self
    }
}

impl DrawCall for IndexedDraw {
    fn resolve(&mut self, context: &GpuContext) ->  Result<(), ResolveError> {
        let pipeline = context
            .get_pipeline(&self.pip_id)
            .map_err(|err| 
                ResolveError::Resource { target: self.pip_id.into(), err }
            )?
            .to_render()
            .ok_or(ResolveError::MismatchedPipeline(self.pip_id))?
            .clone();

        let mut bind_groups = Vec::with_capacity(self.bind_groups.len());
        for bg_id in self.bind_groups.iter() {
            let bind_group = context.get_bind_group(bg_id)
                .map_err(|err| 
                    ResolveError::Resource { target: (*bg_id).into(), err }
                )?;
            bind_groups.push((&*bind_group).clone());
        }

        let mut vertex_buffers = Vec::with_capacity(self.vertex_buffers.len());
        for vtx_id in self.vertex_buffers.iter() {
            let vtx_buffer = context.get_buffer(vtx_id)
                .map_err(|err| 
                    ResolveError::Resource { target: (*vtx_id).into(), err }
                )?;
            vertex_buffers.push((vtx_buffer.deref()).clone());
        }

        let mut index_state = None;
        if let Some((idx_id, idx_fmt)) = self.index_buffer {
            let idx_buffer = context.get_buffer(&idx_id)
                .map_err(|err| 
                    ResolveError::Resource { target: idx_id.into(), err }
                )?;
            index_state = Some(((idx_buffer.deref()).clone(), idx_fmt));
        }

        self.resolved_targets = Some(IndexedDrawTargets {
            pipeline,
            bind_groups,
            vertex_buffers,
            index_state
        });

        Ok(())
    }

    fn invoke(&mut self, pass: &mut wgpu::RenderPass, _context: &GpuContext) {
        if let Some(targets) = self.resolved_targets.take() {
            pass.set_pipeline(&targets.pipeline);

            for (idx, bind_group) in targets.bind_groups.iter().enumerate() {
                pass.set_bind_group(idx as u32, bind_group, &[]);
            }

            for (idx, vtx_buffer) in targets.vertex_buffers.iter().enumerate() {
                pass.set_vertex_buffer(idx as u32, vtx_buffer.slice(..));
            }

            if let Some((idx_buffer, idx_fmt)) = &targets.index_state {
                pass.set_index_buffer(idx_buffer.slice(..), *idx_fmt);
                pass.draw_indexed(self.element_range.clone(), 0, self.instance_range.clone());
            } else {
                pass.draw(self.element_range.clone(), self.instance_range.clone());
            }
        }
    }
}