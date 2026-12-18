use std::ops::Range;

use crate::{BindGroupId, BufferId, CopyError, GpuContext, MapError, PipelineId, FrameExecError, TextureId, buffer_utils};

/// Returns the minimum row size in a buffer for a `CopyTextureToBufferCommand`, 
/// given the width and bytes per pixel of the texture.
pub(crate) fn aligned_bpr(width: u32, bpp: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;
    let padded_bpr = (width as u64 * bpp as u64).div_ceil(align) * align;

    padded_bpr as u32
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a pass command.
pub(crate) fn resolve_buffer(context: &GpuContext, buf_id: &BufferId) -> Result<wgpu::Buffer, FrameExecError> {
    context.get_buffer(buf_id)
        .map_err(|err|
            FrameExecError::Resource { target: (*buf_id).into(), err }
        )
        .map(|buf| (**buf).clone())
}

/// Returns a cloned `wgpu::RenderPipeline` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a pass command.
pub(crate) fn resolve_render_pipeline(context: &GpuContext, pip_id: &PipelineId) -> Result<wgpu::RenderPipeline, FrameExecError> {
    context.get_pipeline(pip_id)
        .map_err(|err| 
            FrameExecError::Resource { target: (*pip_id).into(), err }
        )?
        .to_render()
        .ok_or(FrameExecError::MismatchedPipeline(*pip_id))
        .cloned()
}

/// Returns a cloned `wgpu::RenderPipeline` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a pass command.
pub(crate) fn resolve_compute_pipeline(context: &GpuContext, pip_id: &PipelineId) -> Result<wgpu::ComputePipeline, FrameExecError> {
    context.get_pipeline(pip_id)
        .map_err(|err| 
            FrameExecError::Resource { target: (*pip_id).into(), err }
        )?
        .to_compute()
        .ok_or(FrameExecError::MismatchedPipeline(*pip_id))
        .cloned()
}

pub(crate) fn resolve_bind_group(context: &GpuContext, bg_id: &BindGroupId) -> Result<wgpu::BindGroup, FrameExecError> {
    context.get_bind_group(bg_id)
        .map_err(|err|
            FrameExecError::Resource { target: (*bg_id).into(), err }
        )
        .map(|bg| bg.clone_inner())
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a copy command.
pub(crate) fn resolve_copy_buffer(context: &GpuContext, buf_id: &BufferId) -> Result<wgpu::Buffer, CopyError> {
    context.get_buffer(buf_id)
        .map_err(|err|
            CopyError::UnresolvedBuffer { id: *buf_id, err }
        )
        .map(|buf| (**buf).clone())
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a buffer mapping.
pub(crate) fn resolve_map_buffer(context: &GpuContext, buf_id: &BufferId) -> Result<wgpu::Buffer, MapError> {
    context.get_buffer(buf_id)
        .map_err(|err|
            MapError::UnresolvedBuffer { id: *buf_id, err }
        )
        .map(|buf| (**buf).clone())
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a copy command
pub(crate) fn resolve_copy_texture(context: &GpuContext, tex_id: &TextureId) -> Result<wgpu::Texture, CopyError> {
    context.get_texture(tex_id)
        .map_err(|err|
            CopyError::UnresolvedTexture { id: *tex_id, err }
        )
        .map(|tex| tex.clone_inner())
}

/// Combines and pads `ranges` according to `wgpu::MAP_ALIGNMENT`. 
/// 
/// Returns an error if any range goes beyond `valid_range`.
pub(crate) fn pad_ranges<'a>(valid_range: Range<u64>, ranges: Vec<&Range<u64>>) -> Result<Range<u64>, MapError> {
    if ranges.is_empty() { 
        return Err(MapError::EmptyRequestQueue)
    }
    
    let mut start = valid_range.end;
    let mut end = valid_range.start;

    for range in ranges {
        if range.end > valid_range.end || range.end <= range.start {
            return Err(MapError::MalformedRange { 
                allowed: valid_range.clone(), 
                provided: range.clone(),
            });
        }

        let pad_start = buffer_utils::align_down(range.start, wgpu::MAP_ALIGNMENT);
        let pad_end = buffer_utils::align_up(range.end, 4);

        start = start.min(pad_start);
        end = end.max(pad_end);
    }

    Ok(Range { start, end })
}