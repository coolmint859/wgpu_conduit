use async_store::{ResourceHandler, Task, TaskConfig};

use crate::{gpu::GpuHandle, context::*, blueprints::*};

/// Represents types that can be identified as a gpu resource
pub trait GpuResource {
    /// The id type of the gpu resource
    type Id;

    /// Create a new id as the associated type `Self::Id`
    fn create_id(&self) -> Self::Id;
}

/// The low level gpu resources (Buffers, Textures and Samplers)
pub(crate) struct GpuResources {
    pub(crate) buffers: ResourceHandler<BufferId, GpuDependency<wgpu::Buffer>, String>,
    pub(crate) textures: ResourceHandler<TextureId, GpuDependency<TextureHandle>, String>,
    pub(crate) samplers: ResourceHandler<SamplerId, GpuDependency<wgpu::Sampler>, String>
}

impl GpuResources {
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

/// A container and lifecycle manager for gpu resources, providing means to create, modify, and remove them.
/// 
/// This handles lifecycles of gpu resources through internal, timer-based async handlers, where resources are removed 
/// automatically if they are not used, based on a hold policy. All resources are therefore created asynchronously, and kept alive for as long as they are used, unless specified otherwise.
/// Hold policies can be globally configured or specified per resource through their blueprints. All resources have an indefinite hold time by default (meaning they stay alive indefinitely unless manually removed)
/// 
/// Blueprints are builder-like descriptor structs that describe the purpose, usage, dependencies, and lifetimes of a wpgu resource.
/// They are meant to be lightweight and therefore can be cloned, copied, and used as keys in `HashMap`s.
/// Buffer and texture blueprints have associated source types that can be used to prepopulate them with initial data.
/// 
/// Resources that have dependencies (like bind groups and pipelines) are created as soon as the dependencies themselves are created at the next call to `sync()`.
/// This allows for runtime validation, eliminating many potential execution bugs that could arise due to failed resource creations.
/// 
/// Executors that use this context should (and only can) access raw wgpu handles through the validation system. This ensures that executing draw and compute commands
/// only happen if their depenenencies are ready. 
/// 
/// All resources are mapped to ids that are either universally unique (as is the case for buffers and textures), or content-addressable (as is the case for bind group layouts and pipelines).
/// These ids are lightweight and clonable, allowing any system using this `GpuContext` to easily send ids across threads or own directly.
/// 
/// This struct makes no assumptions about the data that lives within the resources, meaning that memory management is still up to the user.
pub struct GpuContext {
    pub(crate) gpu: GpuHandle,
    pub(crate) resources: GpuResources,
    pub(crate) bg_registry: BindGroupRegistry,
    pub(crate) pip_registry: PipelineRegistry,
    pub(crate) global_hp: GlobalHoldPolicy,
}

impl GpuContext {
    /// Create a new `GpuContext` from a builder. 
    /// 
    /// You typically only need to call this once per application.
    pub fn builder() -> ContextBuilder {
        ContextBuilder::new()
    }

    /// Create a new `GpuContext` from a `GpuHandle`.
    pub(crate) fn new(gpu: GpuHandle, global_hp: GlobalHoldPolicy) -> Self {
        Self {
            resources: GpuResources::new(),
            bg_registry: BindGroupRegistry::new(gpu.clone()),
            pip_registry: PipelineRegistry::new(gpu.clone()),
            global_hp,
            gpu
        }
    }

    /// Get a reference to the `GpuHandle` used by this `GpuContext`
    pub fn gpu_handle(&self) -> &GpuHandle {
        &self.gpu
    }

    /// Request a buffer to be created from the provided blueprint.
    /// 
    /// Returns a `BufferId` that is uniquely associated with the resultant `wgpu::Buffer`.
    pub fn request_buffer(&mut self, blueprint: BufferBlueprint, source: BufferSource) -> BufferId {
        let id = blueprint.create_id();

        let policy = blueprint.hold_policy.unwrap_or(self.global_hp.buffers);
        let task_config = TaskConfig::new(policy);

        let gpu = self.gpu.clone();
        let buffer_task = Task::io_bound( task_config, async move {
            gpu.create_buffer(blueprint, source)
        });

        self.resources.buffers.request(id, buffer_task);

        id
    }

    /// Ensures a buffer has been requested.
    /// 
    /// If `test_id` maps to an already requested buffer, it's returned back to the caller. Otherwise a new buffer is requested from `blueprint` and `source`, and a new `BufferId` is returned. 
    pub fn ensure_buffer(&mut self, test_id: BufferId, blueprint: BufferBlueprint, source: BufferSource) -> BufferId {
        if self.is_buffer_requested(&test_id) { return test_id };
        self.request_buffer(blueprint, source)
    }

    /// Request a texture to be created from the provided blueprint and source.
    /// 
    /// Returns a `TextureId` that is uniquely associated with the resultant `wgpu::Texture`.
    pub fn request_texture(&mut self, blueprint: TextureBlueprint, source: impl TextureSource) -> TextureId {
        let id = blueprint.create_id();

        let policy = blueprint.hold_policy.unwrap_or(self.global_hp.textures);
        let task_config = TaskConfig::new(policy);

        let gpu = self.gpu.clone();
        let texture_task = Task::io_bound(task_config, async move {
            gpu.create_texture(blueprint, source)
        });

        self.resources.textures.request(id, texture_task);

        id
    }

    /// Ensures a texture has been requested.
    /// 
    /// If `test_id` maps to an already requested texture, it's returned back to the caller. Otherwise a new texture is requested from `blueprint` and `source`, and a new `TextureId` is returned. 
    pub fn ensure_texture(&mut self, test_id: TextureId, blueprint: TextureBlueprint, source: impl TextureSource) -> TextureId {
        if self.is_texture_requested(&test_id) { return test_id };
        self.request_texture(blueprint, source)
    }

    /// Request a sampler to be created from the provided blueprint.
    /// 
    /// Returns a `SamplerId` that is content-addressable to the blueprint. (This ensures that identical sampler blueprints map to the same id)
    pub fn request_sampler<B>(&mut self, blueprint: B) -> SamplerId 
    where 
        B: SamplerType + GpuResource<Id = SamplerId>
    {
        let id = blueprint.create_id();
        if self.resources.samplers.contains(&id) { return id; }

        let policy = blueprint.hold_policy().unwrap_or(self.global_hp.samplers);
        let task_config = TaskConfig::new(policy);

        let gpu = self.gpu.clone();
        let sampler_task = Task::io_bound(task_config, async move {
            gpu.create_sampler(blueprint)
        });

        self.resources.samplers.request(id, sampler_task);

        id
    }

    /// Request a bind group to be created from the provided blueprint
    /// 
    /// Returns a `BindGroupIdPair`, which contains a unique `BindGroupId` and content-addressable `LayoutId`.
    pub fn request_bind_group(&mut self, blueprint: BindGroupBlueprint) -> BindGroupIdPair {
        return self.bg_registry.request_bg(blueprint, &self.resources, self.global_hp.bind_groups);
    }

    /// Ensures a bind group has been requested.
    /// 
    /// If `test_pair` maps to an already requested bind group, it's returned back to the caller. Otherwise a new bind group is requested from `blueprint`, and a new `BindGroupIdPair` is returned. 
    /// 
    /// Note: If the layout the bind group uses was already requested before, it's `LayoutId` will be the same regardless of whether the bind group is requested new.
    pub fn ensure_bind_group(&mut self, test_pair: BindGroupIdPair, blueprint: BindGroupBlueprint) -> BindGroupIdPair {
        if self.is_bindgroup_requested(&test_pair.id) { return test_pair};
        self.request_bind_group(blueprint)
    }

    /// Request a shader module to be created from the provided blueprint.
    /// 
    ///  Returns a `ShaderId` that is uniquely associated with the resultant `wgpu::ShaderModule`.
    pub fn request_shader(&mut self, shader: ShaderProgram) -> ShaderId {
        return self.pip_registry.request_shader(&shader)
    }

    /// Request a pipeline to be created from the provided blueprint.
    /// 
    /// Returns a `PipelineId` that is content-addressable to the blueprint. (This ensures that identical pipeline blueprints map to the same id)
    pub fn request_pipeline(&mut self, blueprint: impl Into<Pipeline>) -> PipelineId {
        return self.pip_registry.request_pip(blueprint.into(), &self.bg_registry, self.global_hp.pipelines);
    }

    /// Sync pending resources with the main thread. This should be called regularly.
    pub fn sync(&mut self) {
        self.resources.sync();
        self.bg_registry.sync(&self.resources, self.global_hp.bind_groups);
        self.pip_registry.sync(&self.bg_registry, self.global_hp.pipelines);
    }

    /// Update a buffer with the provided id, if found.
    /// 
    /// Returns an error if the `update` data exceeds the buffer's capacity.
    pub fn update_buffer(&mut self, id: &BufferId, update: impl BufferUpdate) -> Result<(), String>{
        if let Some(buffer) = self.resources.buffers.get(id) {
            let data = update.bytes();
            let offset = update.offset();

            let update_size = offset + data.len() as u64;
            if update_size > buffer.size() {
                return Err("Data payload exceeds the buffer size.".to_string());
            }

            self.gpu.queue.write_buffer(buffer, offset, data);
        }

        Ok(())
    }

    /// Remove a buffer from the context. 
    /// 
    /// This also invalidates and removes any dependent bind group.
    pub fn remove_buffer(&mut self, id: &BufferId) {
        self.resources.remove_buffer(id, &mut self.bg_registry);
    }

    /// Remove a texture from the context. 
    /// 
    /// This also invalidates and removes any dependent bind group.
    pub fn remove_texture(&mut self, id: &TextureId) {
        self.resources.remove_texture(id, &mut self.bg_registry);
    }

    /// Remove a sampler from the context. 
    /// 
    /// This also invalidates and removes any dependent bind group.
    pub fn remove_sampler(&mut self, id: &SamplerId) {
        self.resources.remove_sampler(id, &mut self.bg_registry);
    }

    /// Remove a shader from the context.
    /// 
    /// This also invalidates all pipelines that used the shader.
    pub fn remove_shader(&mut self, id: &ShaderId) {
        self.pip_registry.remove_shader(id, &mut self.bg_registry);
    }

    /// Remove a bind group from the context.
    /// 
    /// This decrements the associated bind group layout's reference count. If this was the last resource that used the layout,
    /// (i.e. no other pipeline or bind group references it), then the layout is also removed.
    pub fn remove_bind_group(&mut self, bg_id: &BindGroupId) {
        if let Some(targets) = self.bg_registry.get_bg_targets(bg_id) {
            for target in targets {
                self.resources.remove_dependent(target, bg_id);
            }
        }
        self.bg_registry.remove_bg(bg_id);
    }

    /// Remove a pipeline from the context.
    ///
    /// This decrements the associated bind group layout's reference count. If this was the last resource that used the layout,
    /// (i.e. no other pipeline or bind group references it), then the layout is also removed.
    /// 
    /// This decrements the associated shaders' reference counts. 
    /// If this was the last pipeline that used those shaders, then the shaders are also removed.
    pub fn remove_pipeline(&mut self, id: &PipelineId) {
        self.pip_registry.remove_pipeline(id, &mut self.bg_registry);
    }
    
    /// Returns the raw wgpu buffer associated with the provided id, if available.
    pub fn get_buffer(&self, buf_id: &BufferId) -> Option<&GpuDependency<wgpu::Buffer>> {
        self.resources.buffers.get(buf_id)
    }

    /// Returns the raw wgpu texture associated with the provided id, if available.
    pub fn get_texture(&self, tex_id: &TextureId) -> Option<&GpuDependency<TextureHandle>> {
        self.resources.textures.get(tex_id)
    }

    /// Returns the wgpu texture view associated with the provided id, if available.
    pub fn get_texture_view(&self, tex_id: &TextureId) -> Option<&wgpu::TextureView> {
        self.resources.textures.get(tex_id).map(|tex| &tex.view)
    }

    /// Returns the raw wgpu sampler associated with the provided id, if available.
    pub fn get_sampler(&self, samp_id: &SamplerId) -> Option<&GpuDependency<wgpu::Sampler>> {
        self.resources.samplers.get(samp_id)
    }

    /// Returns a validated bind group.
    /// 
    /// You can call this prior to rendering to speed up initial gameplay frames, but note that it will only work if
    /// the dependent resources are ready at the time of calling.
    pub fn get_bind_group(&self, bg_id: &BindGroupId) -> Option<BindGroupHandle> {
        self.bg_registry.get_bindgroup(bg_id, &self.resources)
    }

    /// Returns a validated pipeline.
    /// 
    /// You can call this prior to rendering to speed up initial gameplay frames, but note that it will only work if
    /// the dependent resources are ready at the time of calling.
    pub fn get_pipeline(&self, pip_id: &PipelineId) -> Option<&PipelineHandle> {
        self.pip_registry.get_pipeline(pip_id, &self.bg_registry)
    }

    /// Returns `true` if a buffer mapped to `buf_id` exists or is pending completion, `false` otherwise
    pub fn is_buffer_requested(&self, buf_id: &BufferId) -> bool {
        self.resources.buffers.mark_accessed(buf_id);
        self.resources.buffers.is_requested(buf_id)
    }

    /// Returns `true` if a texture mapped to `tex_id` exists or is pending completion, `false` otherwise
    pub fn is_texture_requested(&self, tex_id: &TextureId) -> bool {
        self.resources.textures.mark_accessed(tex_id);
        self.resources.textures.is_requested(tex_id)
    }

    /// Returns `true` if a sampler mapped to `samp_id` exists or is pending completion, `false` otherwise
    pub fn is_sampler_requested(&self, samp_id: &SamplerId) -> bool {
        self.resources.samplers.mark_accessed(samp_id);
        self.resources.samplers.is_requested(samp_id)
    }

    /// Returns `true` if a bind group mapped to `bg_id` exists or is pending completion, `false` otherwise
    pub fn is_bindgroup_requested(&self, bg_id: &BindGroupId) -> bool {
        self.bg_registry.mark_bg_accessed(bg_id, &self.resources);
        self.bg_registry.is_bg_requested(bg_id)
    }

    /// Returns `true` if a pipeline mapped to `pip_id` exists or is pending completion, `false` otherwise
    pub fn is_pipeline_requested(&self, pip_id: &PipelineId) -> bool {
        self.pip_registry.mark_pipeline_accessed(pip_id);
        self.pip_registry.is_pipeline_requested(pip_id)
    }

    /// Returns `true` if a buffer mapped to `id` exists and is ready for use, `false` otherwise.
    pub fn is_buffer_ready(&self, id: &BufferId) -> bool {
        self.resources.buffers.is_ready(id)
    }

    /// Returns `true` if a texture mapped to `id` exists and is ready for use, `false` otherwise.
    pub fn is_texture_ready(&self, id: &TextureId) -> bool {
        self.resources.textures.is_ready(id)
    }

    /// Returns `true` if a sampler mapped to `id` exists and is ready for use, `false` otherwise.
    pub fn is_sampler_ready(&self, id: &SamplerId) -> bool {
        self.resources.samplers.is_ready(id)
    }

    /// Returns `true` if a bind group mapped to `d` exists and is ready for use, `false` otherwise.
    pub fn is_bindgroup_ready(&self, id: &BindGroupId) -> bool {
        self.bg_registry.get_bindgroup(id, &self.resources).is_some()
    }

    /// Returns `true` if a shader mapped to `id` exists and is ready for use, `false' otherwise.
    pub fn is_shader_ready(&self, id: &ShaderId) -> bool {
        self.pip_registry.is_shader_ready(id)
    }

    /// Returns `true` if a pipeline mapped to `id` exists and is ready for use, `false` otherwise.
    pub fn is_pipeline_ready(&self, id: &PipelineId) -> bool {
        self.pip_registry.get_pipeline(id, &self.bg_registry).is_some()
    }
}
