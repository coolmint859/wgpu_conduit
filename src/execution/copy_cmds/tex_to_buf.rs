use crate::{BufferId, CopyError, GpuCommand, GpuContext, FrameExecError, TextureDimensions, TextureId, cmd_utils, texture_utils};

#[derive(Debug)]
struct ResolvedTextureToBuffer {
    texture: wgpu::Texture,
    buffer: wgpu::Buffer,
    extent: wgpu::Extent3d,
    padded_bpr: u32,
}

/// Copies a `wgpu::Texture` into a `wgpu::Buffer`.
#[derive(Debug)]
pub struct CopyTextureToBufferCommand {
    tex_id: TextureId,
    buf_id: BufferId,
    dimensions: TextureDimensions,
    format: wgpu::TextureFormat,

    resolved: Option<ResolvedTextureToBuffer>,
}

impl CopyTextureToBufferCommand {
    pub fn new(
        src: TextureId, 
        dst: BufferId, 
        dims: TextureDimensions,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            tex_id: src,
            buf_id: dst,
            dimensions: dims,
            format,

            resolved: None,
        }
    }
}

impl GpuCommand for CopyTextureToBufferCommand {
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), FrameExecError> {
        self.resolved = None; // reset to None in case resolution fails.

        let texture = cmd_utils::resolve_copy_texture(context, &self.tex_id)?;
        let buffer = cmd_utils::resolve_copy_buffer(context, &self.buf_id)?;

        // ensure provided dimensions are correct size
        let dim_too_small = self.dimensions.width == 0 || self.dimensions.height == 0;
        let dim_too_big = self.dimensions.width > texture.width() || self.dimensions.height > texture.height();
        if dim_too_small || dim_too_big {
            return Err(CopyError::InvalidDimensions(self.dimensions).into());
        }

        // ensure buffer is large enough to support the copy operation
        let bpp = texture_utils::bytes_per_pixel(self.format)
            .map_err(|_| CopyError::UnsupportedFormat(self.format))?;

        let padded_bpr = cmd_utils::aligned_bpr(self.dimensions.width, bpp);
        let required_size = padded_bpr as u64 * self.dimensions.height as u64;

        if buffer.size() < required_size {
            return Err(CopyError::InvalidBufferSize { 
                required: required_size, 
                actual: buffer.size() 
            }.into())
        }

        self.resolved = Some(ResolvedTextureToBuffer {
            texture,
            buffer,
            extent: self.dimensions.as_extent(),
            padded_bpr
        });

        Ok(())
    }
    
    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, _context: &GpuContext) {
        if let Some(resolved) = self.resolved.take() {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &resolved.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All
                }, 
                wgpu::TexelCopyBufferInfo {
                    buffer: &resolved.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(resolved.padded_bpr),
                        rows_per_image: Some(resolved.extent.height)
                    }
                }, 
                resolved.extent,
            );
        }
    }
}