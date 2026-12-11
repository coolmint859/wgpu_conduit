use crate::{BindGroupId, BufferId, CopyError, GpuContext, PipelineId, ResolveError, TextureId};

/// Returns the minimum row size in a buffer for a `CopyTextureToBufferCommand`, 
/// given the width and bytes per pixel of the texture.
pub fn aligned_bpr(width: u32, bpp: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;
    let padded_bpr = (width as u64 * bpp as u64).div_ceil(align) * align;

    padded_bpr as u32
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a pass command.
pub fn fetch_buffer(context: &GpuContext, buf_id: &BufferId) -> Result<wgpu::Buffer, ResolveError> {
    context.get_buffer(buf_id)
        .map_err(|err|
            ResolveError::Resource { target: (*buf_id).into(), err }
        )
        .map(|buf| (**buf).clone())
}

/// Returns a cloned `wgpu::Texture` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a copy command
pub fn fetch_texture(context: &GpuContext, tex_id: &TextureId) -> Result<wgpu::Texture, ResolveError> {
    context.get_texture(tex_id)
        .map_err(|err|
            ResolveError::Resource { target: (*tex_id).into(), err }
        )
        .map(|tex| tex.clone_inner())
}

/// Returns a cloned `wgpu::RenderPipeline` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a pass command.
pub fn fetch_render_pipeline(context: &GpuContext, pip_id: &PipelineId) -> Result<wgpu::RenderPipeline, ResolveError> {
    context.get_pipeline(pip_id)
        .map_err(|err| 
            ResolveError::Resource { target: (*pip_id).into(), err }
        )?
        .to_render()
        .ok_or(ResolveError::MismatchedPipeline(*pip_id))
        .cloned()
}

/// Returns a cloned `wgpu::RenderPipeline` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a pass command.
pub fn fetch_compute_pipeline(context: &GpuContext, pip_id: &PipelineId) -> Result<wgpu::ComputePipeline, ResolveError> {
    context.get_pipeline(pip_id)
        .map_err(|err| 
            ResolveError::Resource { target: (*pip_id).into(), err }
        )?
        .to_compute()
        .ok_or(ResolveError::MismatchedPipeline(*pip_id))
        .cloned()
}

pub fn fetch_bind_group(context: &GpuContext, bg_id: &BindGroupId) -> Result<wgpu::BindGroup, ResolveError> {
    context.get_bind_group(bg_id)
        .map_err(|err|
            ResolveError::Resource { target: (*bg_id).into(), err }
        )
        .map(|bg| bg.clone_inner())
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a copy command.
pub fn fetch_copy_buffer(context: &GpuContext, buf_id: &BufferId) -> Result<wgpu::Buffer, CopyError> {
    context.get_buffer(buf_id)
        .map_err(|err|
            CopyError::UnresolvedBuffer { id: *buf_id, err }
        )
        .map(|buf| (**buf).clone())
}

/// Returns a cloned `wgpu::Buffer` handle by retrieving it from a `GpuContext`.
/// 
/// For use in a copy command
pub fn fetch_copy_texture(context: &GpuContext, tex_id: &TextureId) -> Result<wgpu::Texture, CopyError> {
    context.get_texture(tex_id)
        .map_err(|err|
            CopyError::UnresolvedTexture { id: *tex_id, err }
        )
        .map(|tex| tex.clone_inner())
}