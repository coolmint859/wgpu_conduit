use std::ops::Range;

use crate::{CommandError, context::{BindGroupId, BufferId, GpuContext, PipelineId}};

/// Represents draw calls that can run in a `DrawCommand`
pub trait DrawCall {
    /// Issues this draw call on the provided render pass with the provided context
    fn invoke(&mut self, pass: &mut wgpu::RenderPass, context: &GpuContext) -> Result<(), CommandError>;
}

/// Draws an entity with an indexed or non-indexed draw call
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
    fn invoke(&mut self, pass: &mut wgpu::RenderPass, context: &GpuContext) -> Result<(), CommandError> {
        let pipeline = context
            .get_pipeline(&self.pip_id)?
            .to_render()
            .ok_or(CommandError::MismatchedPipeline)?;
        pass.set_pipeline(&pipeline);

        for (idx, bg_id) in self.bind_groups.iter().enumerate() {
            let bind_group = context.get_bind_group(bg_id)?;
            pass.set_bind_group(idx as u32, &*bind_group, &[]);
        }

        for (idx, vtx_id) in self.vertex_buffers.iter().enumerate() {
            let vtx_buffer = context.get_buffer(vtx_id)?;
            pass.set_vertex_buffer(idx as u32, vtx_buffer.slice(..));
        }

        if let Some((idx_id, idx_fmt)) = self.index_buffer {
            let idx_buffer = context.get_buffer(&idx_id)?;

            pass.set_index_buffer(idx_buffer.slice(..), idx_fmt);
            pass.draw_indexed(self.element_range.clone(), 0, self.instance_range.clone());
        } else {
            pass.draw(self.element_range.clone(), self.instance_range.clone());
        }

        Ok(())
    }
}