use std::{cell::RefCell, collections::{HashMap, HashSet}};
use async_store::{HoldPolicy, ResourceHandler, Task, TaskConfig};

use crate::{context::*, blueprints::*};

/// Keeps track of and validates requests for render/compute pipelines
pub(crate) struct PipelineRegistry {
    gpu: GpuHandle,
    pip_handles: ResourceHandler<PipelineId, PipelineHandle, String>,
    shader_handles: ResourceHandler<ShaderId, ShaderHandle, String>,
    pip_bps: HashMap<PipelineId, Pipeline>,
    deferred: HashMap<PipelineId, Pipeline>,
    valid_pips: RefCell<HashSet<PipelineId>>
}

impl PipelineRegistry {
    pub fn new(gpu: GpuHandle) -> Self {
        Self {
            gpu,
            pip_handles: ResourceHandler::new(),
            shader_handles: ResourceHandler::new(),
            pip_bps: HashMap::new(),
            deferred: HashMap::new(),
            valid_pips: RefCell::new(HashSet::new())
        }
    }

    /// Request a new pipeline
    pub fn request_pip(&mut self, blueprint: Pipeline, bgs: &BindGroupRegistry, global_hp: HoldPolicy) -> PipelineId {
        let id = blueprint.create_id();

        // pipeline ids are content-addressable, so its possible the same blueprint was used
        if self.pip_handles.contains(&id) { return id };

        self.try_request(&id, blueprint, bgs, global_hp);

        id
    }

    /// Request a new shader module
    pub fn request_shader(&mut self, shader: &ShaderProgram) -> ShaderId {
        let id = shader.create_id();
        let config = TaskConfig::default();

        let gpu = self.gpu.clone();
        let shader_program = shader.clone();

        self.shader_handles.request(id.clone(), Task::io_bound(config, async move {
            gpu.create_shader_module(&shader_program)
                .map(|module| ShaderHandle { 
                    inner: module, 
                    dependents: RefCell::new(HashSet::new()),
                })
        }));

        id
    }

    /// Sync the registry and process deferred groups
    pub fn sync(&mut self, bgs: &BindGroupRegistry, global_hp: HoldPolicy) {
        self.pip_handles.sync();
        self.shader_handles.sync();

        let pending_bgs = std::mem::take(&mut self.deferred);
        for (id, blueprint) in pending_bgs {
            self.try_request(&id, blueprint, bgs, global_hp);
        }
    }

    /// Remove a pipeline from the registry.
    /// 
    /// This also decrements the reference count of any shaders used by the pipeline, and removes them if their reference count reaches zero.
    pub fn remove_pipeline(&mut self, pip_id: &PipelineId, bgs: &mut BindGroupRegistry) {
        if let Some(blueprint) = self.pip_bps.remove(pip_id) {
            for layout_id in blueprint.bg_layouts().iter() {
                bgs.check_dec_bgl(layout_id);
            }

            match blueprint {
                Pipeline::Render(render_bp) => {
                    let v_shader = &render_bp.ty.vertex_shader;
                    self.remove_shader_with_dependent(&v_shader.id, &pip_id);

                    if let Some(f_shader) = &render_bp.ty.fragment_shader {
                        self.remove_shader_with_dependent(&f_shader.id, &pip_id);
                    }
                }
                Pipeline::Compute(compute_bp) => {
                    self.remove_shader_with_dependent(&compute_bp.ty.shader.id, &pip_id);
                }
            }
        }

        self.pip_handles.remove(pip_id);
        self.deferred.remove(pip_id);
        self.valid_pips.borrow_mut().remove(pip_id);
    }

    /// Remove a shader from the pipeline registry.
    /// 
    /// This also invalidates and removes all pipelines that used the shader.
    pub fn remove_shader(&mut self, shader_id: &ShaderId, bgs: &mut BindGroupRegistry) {
        if let Some(shader_handle) = self.shader_handles.remove(shader_id) {
            for pip_id in shader_handle.dependents.into_inner() {
                self.remove_pipeline(&pip_id, bgs);
            }
        }
    }

    /// Returns `true` if the shader mapped to `id` is ready, `false` otherwise.
    pub fn is_shader_ready(&self, id: &ShaderId) -> bool {
        self.shader_handles.get(id).is_some()
    }

    /// Validates and returns a pipeline handle corresponding to the id if it passes
    pub fn get_pipeline(&self, pip_id: &PipelineId, bgs: &BindGroupRegistry) -> Option<&PipelineHandle> {
        if self.valid_pips.borrow().contains(pip_id) {
            return self.pip_handles.get(pip_id);
        }

        match self.pip_bps.get(pip_id)? {
            Pipeline::Render(render_bp) => {
                self.resolve_render_deps(pip_id, render_bp, bgs)?;
            }
            Pipeline::Compute(compute_bp) => {
                self.resolve_compute_deps(pip_id, compute_bp, bgs)?;
            }
        }

        self.valid_pips.borrow_mut().insert(*pip_id);
        self.pip_handles.get(pip_id)
    }

    /// Marks the pipeline corresponding to the provided id as accessed.
    pub fn mark_pipeline_accessed(&self, pip_id: &PipelineId) {
        self.pip_handles.mark_accessed(pip_id);
    }

    /// Returns true if the pipeline corresponding to the provided id has been requested.
    pub fn is_pipeline_requested(&self, pip_id: &PipelineId) -> bool {
        self.pip_handles.is_requested(pip_id)
    }

    /// Try requesting a new pipeline tied to the provided id.
    fn try_request(
        &mut self,
        pip_id: &PipelineId,
        blueprint: Pipeline, 
        bgs: &BindGroupRegistry,
        global_hp: HoldPolicy
    ) {
        match &blueprint {
            Pipeline::Render(render_bp) => {
                if let Some(deps) = self.resolve_render_deps(pip_id, render_bp, bgs) {
                    self.pip_bps.insert(*pip_id, blueprint.clone());
                    for layout_id in render_bp.bg_layouts.iter() {
                        bgs.check_inc_bgl(layout_id);
                    }
                    
                    let gpu = self.gpu.clone();
                    let pip_bp = render_bp.clone();
                    let policy = render_bp.hold_policy.unwrap_or(global_hp);
                    let task_config = TaskConfig::new(policy);

                    let render_task = Task::io_bound(task_config, async move {
                        gpu.create_render_pipeline(pip_bp, deps)
                    });

                    self.pip_handles.request(*pip_id, render_task);
                } else {
                    self.deferred.insert(*pip_id, blueprint.clone());
                }
            }
            Pipeline::Compute(compute_bp) => {
                if let Some(deps) = self.resolve_compute_deps(pip_id, compute_bp, bgs) {
                    self.pip_bps.insert(*pip_id, blueprint.clone());
                    for layout_id in compute_bp.bg_layouts.iter() {
                        bgs.check_inc_bgl(layout_id);
                    }

                    let gpu = self.gpu.clone();
                    let pip_bp = compute_bp.clone();
                    let policy = compute_bp.hold_policy.unwrap_or(global_hp);
                    let task_config = TaskConfig::new(policy);

                    let render_task = Task::io_bound(task_config, async move {
                        gpu.create_compute_pipeline(pip_bp, deps)
                    });

                    self.pip_handles.request(*pip_id, render_task);
                } else {
                    self.deferred.insert(*pip_id, blueprint);
                }
            }
        }
    }

    /// Removes the pipeline as a dependent of a shader.
    /// 
    /// If the dependent count reaches zero, the shader is removed from the registry.
    fn remove_shader_with_dependent(&mut self, shader_id: &ShaderId, pip_id: &PipelineId) {
        if let Some(shader_handle) = self.shader_handles.get(shader_id) {
            shader_handle.dependents.borrow_mut().remove(pip_id);
            if shader_handle.dependents.borrow().is_empty() {
                self.shader_handles.remove(shader_id);
            }
        }
    }

    /// Adds a pipeline to the dependent set of a shader, then returns a clone of the shader handle.
    fn clone_shader_handle(&self, shader_id: &ShaderId, pip_id: &PipelineId) -> Option<ShaderHandle> {
        self.shader_handles.get(shader_id).map(|handle| {
            handle.dependents.borrow_mut().insert(*pip_id);
            handle.clone()
        })
    }

    /// Resolves the dependencies of a render pipeline given it's `blueprint` and a `BindGroupRegistry`
    ///
    /// Returns `None` if at least one dependency doesn't resolve.
    fn resolve_render_deps(&self, pip_id: &PipelineId, blueprint: &PipelineBlueprint<Render>, bgs: &BindGroupRegistry) -> Option<RenderPipelineDependencies> {        
        let layouts = self.resolve_layouts(&blueprint.bg_layouts, bgs)?;

        let v_shader = &blueprint.ty.vertex_shader;
        let v_handle = self.clone_shader_handle(&v_shader.id, pip_id)?;

        let vertex_shader = ResolvedShaderProgram {
            handle: v_handle,
            entry: v_shader.entry.clone()
        };

        let fragment_shader = blueprint.ty.fragment_shader
            .as_ref()
            .map_or(None, |f_shader| {
                self.clone_shader_handle(&f_shader.id, pip_id)
                    .map(|frag_handle| ResolvedShaderProgram {
                        handle: frag_handle,
                        entry: f_shader.entry.clone()
                    })
            });

        Some(RenderPipelineDependencies {
            layouts,
            vertex_shader,
            fragment_shader
        })
    }

    /// Resolves the dependencies of a compute pipeline given it's `blueprint` and a `BindGroupRegistry`.
    /// 
    /// Returns `None` if at least one dependency doesn't resolve.
    fn resolve_compute_deps(&self, pip_id: &PipelineId,blueprint: &PipelineBlueprint<Compute>, bgs: &BindGroupRegistry) -> Option<ComputePipelineDependencies> {
        let layouts = self.resolve_layouts(&blueprint.bg_layouts, bgs)?;

        let compute_shader = &blueprint.ty.shader;
        let shader_handle = self.clone_shader_handle(&compute_shader.id, pip_id)?;
        let shader = ResolvedShaderProgram {
            handle: shader_handle,
            entry: compute_shader.entry.clone()
        };

        Some(ComputePipelineDependencies { layouts, shader })
    }

    /// Returns the resolved `wgpu::BindGroupLayout`s that map to the provided set of `LayoutId`s, and `None` if at least one layout doesn't resolve.
    fn resolve_layouts(&self, layouts: &Vec<LayoutId>, bgs: &BindGroupRegistry) -> Option<Vec<wgpu::BindGroupLayout>> {
        let resolved: Vec<_> = layouts
            .iter()
            .map_while(|id| {
                Some(bgs.get_layout(id)?.clone())
            })
            .collect();

        Some(resolved)
    }
}