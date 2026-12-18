use std::{borrow::Cow, ops::Deref, println};

use wgpu::util::DeviceExt;

use crate::{GpuDependency, blueprints::*};

/// The dependencies of a bind group
pub struct BindGroupDependencies {
    pub layout: GpuDependency<wgpu::BindGroupLayout>,
    pub entries: Vec<ResolvedEntry>,
}

/// The resolved entry in a bind group
pub struct ResolvedEntry {
    pub target: ResolvedTarget,
    pub slot: u32
}

/// The raw binding target for use in a `wgpu::BindGroup`
pub enum ResolvedTarget {
    Buffer(GpuDependency<wgpu::Buffer>),
    Texture(GpuDependency<TextureHandle>),
    Sampler(GpuDependency<wgpu::Sampler>),
}

impl ResolvedTarget {
    /// Converts `self` into a `wgpu::BindingResource`
    pub fn to_wgpu_binding(&self) -> wgpu::BindingResource<'_> {
        match self {
            ResolvedTarget::Buffer(buf) => buf.as_entire_binding(),
            ResolvedTarget::Texture(tex) => wgpu::BindingResource::TextureView(&tex.view),
            ResolvedTarget::Sampler(samp) => wgpu::BindingResource::Sampler(samp)
        }
    }
}

/// The dependencies for a render pipeline
pub struct RenderPipelineDependencies {
    pub layouts: Vec<GpuDependency<wgpu::BindGroupLayout>>,
    pub vertex_shader: ResolvedShaderProgram,
    pub fragment_shader: Option<ResolvedShaderProgram>
}

/// The dependencies for a compute pipeline
pub struct ComputePipelineDependencies {
    pub layouts: Vec<GpuDependency<wgpu::BindGroupLayout>>,
    pub shader: ResolvedShaderProgram
}

/// Handle to a resolved shader program (module and entry point)
pub struct ResolvedShaderProgram {
    /// Handle to a shader module
    pub handle: GpuDependency<wgpu::ShaderModule>,
    /// Entry function in the shader code
    pub entry: String,
}

/// A lightweight handle to core wgpu primitives, including the instance, adapter, device and queue.
/// 
/// This is the core struct used by the `GpuContext` to create resources.
/// 
/// While it's possible to use this to create resources directly, it's not recommended as the execution layer relies heavily
/// on the `GpuContext` and id system. Bind group and pipeline blueprints also rely heavily on the id system. All blueprints are capable of producing ids to their corresponding resources,
/// so creating the ids directly is feasible, but it's not the intended usage. You would need to handle the mapping of the ids to the resources yourself.
/// 
/// All in all, only use this directly to create resources if you're planning on handling the resource storage and execution layer yourself.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct GpuHandle {
    pub(crate) instance: wgpu::Instance,
    pub(crate) adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

impl GpuHandle {
    pub fn new(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue
    ) -> Self {
        Self { instance, adapter, device, queue }
    }

    pub fn limits(&self) -> wgpu::Limits {
        self.adapter.limits()
    }

    /// Create a buffer from the given configuration builder
    pub fn create_buffer(&self, blueprint: BufferBlueprint, source: BufferSource) -> Result<GpuDependency<wgpu::Buffer>, String> {
        let alignment = blueprint.alignment.unwrap_or(4);
        let capacity = buffer_utils::align_up(source.capacity, alignment);

        let buffer = if let Some(data) = source.data {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&blueprint.label),
                contents: &buffer_utils::extend_bytes(data, capacity as usize),
                usage: blueprint.usage
            })
        } else {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&blueprint.label),
                size: source.capacity,
                usage: blueprint.usage,
                mapped_at_creation: false
            })
        };

        println!("[GpuContext] Created new buffer with label '{}'", blueprint.label);

        Ok(GpuDependency::new(buffer))
    }

    /// Create a new texture from the given configuration builder
    pub fn create_texture(&self, blueprint: TextureBlueprint, source: impl TextureSource) -> Result<GpuDependency<TextureHandle>, String> {
        let tex_info = match source.into_info() {
            Ok(data) => data,
            Err(e) => {
                println!("An error occurred when getting texture data: {e}");
                return Err(e);
            }
        };

        let extent = tex_info.dim.as_extent();

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&blueprint.label),
            dimension: tex_info.dim.wgpu_dim,
            size: extent,
            mip_level_count: blueprint.mip_levels,
            sample_count: 1,
            format: tex_info.format,
            usage: blueprint.usage,
            view_formats: &[],
        });

        if let Some(data) = &tex_info.init_data {
            let pix_bytes = texture_utils::bytes_per_pixel(tex_info.format)?;

            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                }, 
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pix_bytes * tex_info.dim.width),
                    rows_per_image: Some(tex_info.dim.height)
                },
                extent,
            );
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        println!("[GpuContext] Created new texture with label '{}'", blueprint.label);

        Ok(GpuDependency::new(TextureHandle { 
            inner: texture, 
            view, 
            extent, 
        }))
    }

    /// Create a new sampler from the given configuration builder
    pub fn create_sampler(&self, blueprint: impl SamplerType) -> Result<GpuDependency<wgpu::Sampler>, String> {
        let payload = blueprint.into_payload()?;
        let sampler = self.device.create_sampler(&payload.desc);

        println!("[GpuContext] Created new sampler with label '{:?}'", payload.desc.label);

        Ok(GpuDependency::new(sampler))
    }

    pub fn create_bg_layout(&self, blueprint: BindGroupBlueprint) -> Result<GpuDependency<wgpu::BindGroupLayout>, String> {
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor{
            label: Some(&format!("Layout: {}", blueprint.label)),
            entries: &blueprint.layout.entries
        });

        println!("[GpuContext] Created new bind group layout with label '{}'", blueprint.label);

        Ok(GpuDependency::new(layout))
    }

    /// Create a new bind group from the given configuration builder and resource map
    pub fn create_bind_group(&self, blueprint: BindGroupBlueprint, deps: BindGroupDependencies) -> Result<wgpu::BindGroup, String> {
        let entries: Vec<_> = deps.entries
            .iter()
            .map(|entry| {
                wgpu::BindGroupEntry {
                    binding: entry.slot,
                    resource: entry.target.to_wgpu_binding()
                }
            })
            .collect(); 

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&blueprint.label),
            layout: &deps.layout,
            entries: &entries,
        });

        println!("[GpuContext] Created new bind group with label '{}'", blueprint.label);

        Ok(bind_group)
    }

    /// Create a new shader module from the given `ShaderBlueprint`
    pub fn create_shader_module(&self, shader: &ShaderProgram) -> Result<GpuDependency<wgpu::ShaderModule>, String> {
        let shader_source = match &shader.source {
            ShaderSource::OnDisk(path) => {
                match std::fs::read_to_string(path) {
                    Ok(source) => source,
                    Err(e) => {
                        println!("[GpuHandle] Failed to read shader file '{}': {e}", path);
                        return Err(format!("[GpuHandle] Failed to read shader file '{}': {e}", path));
                    }
                }
            },
            ShaderSource::Embedded(source) => source.to_string()
        };

        let shader_module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&shader.label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(&shader_source))
        });

        println!("[GpuContext] Created new shader module with label '{}'", shader.label);

        Ok(GpuDependency::new(shader_module))
    }

    /// Create a new render pipeline from the given configuration builder
    pub fn create_render_pipeline(&self, blueprint: PipelineBlueprint<Render>, deps: RenderPipelineDependencies) -> Result<PipelineHandle, String> {
        let bg_layouts: Vec<&wgpu::BindGroupLayout> = deps.layouts
            .iter()
            .map(|handle| handle.deref())
            .collect();

        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{}_layout", blueprint.label)),
            bind_group_layouts: &bg_layouts,
            immediate_size: 0,
        });

        let vertex_layouts: Vec<_> = blueprint.ty.vertex_layouts
            .iter()
            .map(|l| l.as_wgpu_layout())
            .collect();

        let fragment_state = match &deps.fragment_shader {
            Some(shader) => {
                Some(wgpu::FragmentState {
                    module: &shader.handle,
                    entry_point: Some(&shader.entry),
                    compilation_options: Default::default(),
                    targets: &blueprint.ty.color_targets
                })
            },
            None => None
        };

        let pipeline = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&blueprint.label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &deps.vertex_shader.handle,
                entry_point: Some(&deps.vertex_shader.entry),
                compilation_options: Default::default(),
                buffers: &vertex_layouts,
            },
            fragment: fragment_state,
            primitive: blueprint.ty.primitive_state,
            depth_stencil: blueprint.ty.depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        println!("[GpuContext] Created new render pipeline with label '{}'", blueprint.label);

        Ok(PipelineHandle::Render(pipeline))
    }

    pub fn create_compute_pipeline(&self, blueprint: PipelineBlueprint<Compute>, deps: ComputePipelineDependencies) -> Result<PipelineHandle, String> {
        let bg_layouts: Vec<&wgpu::BindGroupLayout> = deps.layouts
            .iter()
            .map(|handle| handle.deref())
            .collect();

        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{} Layout", blueprint.label)),
            bind_group_layouts: &bg_layouts,
            immediate_size: 0,
        });

        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&blueprint.label),
            layout: Some(&layout),
            module: &deps.shader.handle,
            entry_point: Some(&deps.shader.entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None
        });

        println!("[GpuContext] Created new compute pipeline with label '{}'", blueprint.label);

        Ok(PipelineHandle::Compute(pipeline))
    }
}