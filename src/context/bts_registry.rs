use async_store::{ResourceError, ResourceHandler};
use thiserror::Error;

use crate::{BindGroupId, BindGroupRegistry, BindingTarget, BufferId, BufferUpdate, GpuDependency, GpuHandle, SamplerId, TextureHandle, TextureId};

/// Errors that occur during a buffer update
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Error)]
pub enum BufferUpdateError {
    /// Buffer failed to be created
    #[error("buffer failed to be created")]
    Failed,

    /// Buffer is still pending creation
    #[error("buffer is still pending creation")]
    Pending,
    
    /// Provided id does not map to a known buffer
    #[error("provided id does not map to a known buffer")]
    Missing,

    /// Update size exceeds the buffer's capacity
    #[error("update size exceeds the buffer's capacity")]
    ExceedsCapacity,
}

impl From<ResourceError> for BufferUpdateError {
    fn from(e: ResourceError) -> Self {
        match e {
            ResourceError::Failed => BufferUpdateError::Failed,
            ResourceError::Pending => BufferUpdateError::Pending,
            ResourceError::Missing => BufferUpdateError::Missing,
        }
    }
}

/// Keeps track of and validates buffers, textures, and samplers
pub(crate) struct BtsRegistry {
    gpu: GpuHandle,
    pub(crate) buffers: ResourceHandler<BufferId, GpuDependency<wgpu::Buffer>, String>,
    pub(crate) textures: ResourceHandler<TextureId, GpuDependency<TextureHandle>, String>,
    pub(crate) samplers: ResourceHandler<SamplerId, GpuDependency<wgpu::Sampler>, String>
}

impl BtsRegistry {
    pub fn new(gpu: GpuHandle) -> Self {
        Self {
            gpu,
            buffers: ResourceHandler::new(),
            textures: ResourceHandler::new(),
            samplers: ResourceHandler::new()
        }
    }

    /// Add a bind group from the set of dependents tied to the `target` id
    pub fn add_dependent(&self, target: &BindingTarget, bg_id: &BindGroupId) {
        match target {
            BindingTarget::Buffer(id) => {
                if let Some(buf) = self.buffers.get(id) {
                    buf.add_dependent(bg_id.into());
                }
            }
            BindingTarget::Texture(id) => {
                if let Some(tex) = self.textures.get(id) {
                    tex.add_dependent(bg_id.into());
                }
            }
            BindingTarget::Sampler(id) => {
                if let Some(samp) = self.samplers.get(id) {
                    samp.add_dependent(bg_id.into());
                }
            }
        }
    }

    /// Removes a bind group from the set of dependents tied to the `target` id.
    pub fn remove_dependent(&self, target: &BindingTarget, bg_id: &BindGroupId) {
        match target {
            BindingTarget::Buffer(id) => {
                if let Some(buf) = self.buffers.get(id) {
                    buf.remove_dependent(&bg_id.into());
                }
            }
            BindingTarget::Texture(id) => {
                if let Some(tex) = self.textures.get(id) {
                    tex.remove_dependent(&bg_id.into());
                }
            }
            BindingTarget::Sampler(id) => {
                if let Some(samp) = self.samplers.get(id) {
                    samp.remove_dependent(&bg_id.into());
                }
            }
        }
    }

    /// Returns a buffer mapped to `buf_id`, else a `ResourceError`.
    pub fn get_buffer(&self, buf_id: &BufferId) -> Result<&GpuDependency<wgpu::Buffer>, ResourceError> {
        self.buffers.get_with_result(buf_id)
    }

    /// Returns a texture mapped to `tex_id`, else a `ResourceError`.
    pub fn get_texture(&self, tex_id: &TextureId) -> Result<&GpuDependency<TextureHandle>, ResourceError> {
        self.textures.get_with_result(tex_id)
    }

    /// Returns a texture view mapped to `tex_id`, else a `ResourceError`.
    pub fn get_texture_view(&self, tex_id: &TextureId) -> Result<&wgpu::TextureView, ResourceError> {
        self.textures.get_with_result(tex_id).map(|tex| &tex.view)
    }

    /// Returns a sampler mapped to `samp_id`, else a `ResourceError`.
    pub fn get_sampler(&self, samp_id: &SamplerId) -> Result<&GpuDependency<wgpu::Sampler>, ResourceError> {
        self.samplers.get_with_result(samp_id)
    }

    /// Remove a texture from the resource map. This also destroys the underlying wgpu texture and view.
    pub fn remove_texture(&mut self, id: &TextureId, bgs: &mut BindGroupRegistry) {
        if let Some(tex) = self.textures.get(id) {
            tex.drain_iter(|dep| {
                dep.as_bind_group().map(|bg_id| {
                    if let Some(targets) = bgs.get_bg_targets(bg_id) {
                        // remove this bind group from all of it's dependencies
                        for target in targets {
                            self.remove_dependent(target, bg_id);
                        }
                    }
                    bgs.remove_bg(bg_id);
                });
            });
            tex.inner.destroy();
        }
        self.textures.remove(id);
    }

    /// Remove a sampler from the resource map.
    pub fn remove_sampler(&mut self, id: &SamplerId, bgs: &mut BindGroupRegistry) {
        if let Some(samp) = self.samplers.get(id) {
            samp.drain_iter(|dep| {
                dep.as_bind_group().map(|bg_id| {
                    if let Some(targets) = bgs.get_bg_targets(bg_id) {
                        // remove this bind group from all of it's dependencies
                        for target in targets {
                            self.remove_dependent(target, bg_id);
                        }
                    }
                    bgs.remove_bg(bg_id);
                });
            });
        }
        self.samplers.remove(id);
    }

    /// Remove a buffer from the resource map. This also destroys the underlying wgpu buffer.
    pub fn remove_buffer(&mut self, id: &BufferId, bgs: &mut BindGroupRegistry) {
        if let Some(buf) = self.buffers.get(id) {
            buf.drain_iter(|dep| {
                dep.as_bind_group().map(|bg_id| {
                    if let Some(targets) = bgs.get_bg_targets(bg_id) {
                        // remove this bind group from all of it's dependencies
                        for target in targets {
                            self.remove_dependent(target, bg_id);
                        }
                    }
                    bgs.remove_bg(bg_id);
                });
            });
            buf.destroy();
        }
        self.buffers.remove(id);
    }

    /// Update a buffer mapped to the provided id.
    /// 
    /// Returns an error if the `update` data exceeds the buffer's capacity or the buffer could not be resolved.
    pub fn update_buffer<U: BufferUpdate>(&self, buf_id: &BufferId, update: U) -> Result<(), BufferUpdateError> {
        let buffer = self.get_buffer(buf_id)?;

        let data = update.bytes();
        let offset = update.offset();

        let update_size = offset + data.len() as u64;
        if update_size > buffer.size() {
            return Err(BufferUpdateError::ExceedsCapacity);
        }

        self.gpu.queue.write_buffer(buffer, offset, data);

        Ok(())
    }

    /// sync the internal handlers with the main thread
    pub fn sync(&mut self) {
        self.buffers.sync();
        self.textures.sync();
        self.samplers.sync();
    }
}