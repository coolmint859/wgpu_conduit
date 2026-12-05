use async_store::{ResourceError, ResourceHandler};

use crate::{BindGroupId, BindGroupRegistry, BindingTarget, BufferId, GpuDependency, GpuDependent, SamplerId, TextureHandle, TextureId};

/// Keeps track of and validates buffers, textures, and samplers
pub(crate) struct BtsRegistry {
    pub(crate) buffers: ResourceHandler<BufferId, GpuDependency<wgpu::Buffer>, String>,
    pub(crate) textures: ResourceHandler<TextureId, GpuDependency<TextureHandle>, String>,
    pub(crate) samplers: ResourceHandler<SamplerId, GpuDependency<wgpu::Sampler>, String>
}

impl BtsRegistry {
    pub fn new() -> Self {
        Self {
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
                    buf.add_dependent(GpuDependent::BindGroup(*bg_id));
                }
            }
            BindingTarget::Texture(id) => {
                if let Some(tex) = self.textures.get(id) {
                    tex.add_dependent(GpuDependent::BindGroup(*bg_id));
                }
            }
            BindingTarget::Sampler(id) => {
                if let Some(samp) = self.samplers.get(id) {
                    samp.add_dependent(GpuDependent::BindGroup(*bg_id));
                }
            }
        }
    }

    /// Removes a bind group from the set of dependents tied to the `target` id.
    pub fn remove_dependent(&self, target: &BindingTarget, bg_id: &BindGroupId) {
        match target {
            BindingTarget::Buffer(id) => {
                if let Some(buf) = self.buffers.get(id) {
                    buf.remove_dependent(&GpuDependent::BindGroup(*bg_id));
                }
            }
            BindingTarget::Texture(id) => {
                if let Some(tex) = self.textures.get(id) {
                    tex.remove_dependent(&GpuDependent::BindGroup(*bg_id));
                }
            }
            BindingTarget::Sampler(id) => {
                if let Some(samp) = self.samplers.get(id) {
                    samp.remove_dependent(&GpuDependent::BindGroup(*bg_id));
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

    /// sync the internal handlers with the main thread
    pub fn sync(&mut self) {
        self.buffers.sync();
        self.textures.sync();
        self.samplers.sync();
    }
}