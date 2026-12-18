use crate::{BindGroupId, GpuCommand, GpuContext, PipelineId, FrameExecError, cmd_utils};

/// The resolved resource targets for a `ComputeCommand`. Created on call to `resolve()`, dopped on call to `record()`
#[derive(Debug, Clone)]
pub struct ResolvedComputeCommand {
    /// the compute pipeline used by the `ComputeCommand`
    pipeline: wgpu::ComputePipeline,
    /// The bind groups used by the `ComputeCommand`
    bind_groups: Vec<wgpu::BindGroup>,
}

/// Dispatches a compute shader to the gpu
#[derive(Debug, Clone)]
pub struct ComputeCommand {
    pip_id: PipelineId,
    bind_groups: Vec<BindGroupId>,
    workgroups: (u32, u32, u32),

    resolved: Option<ResolvedComputeCommand>,
}

impl ComputeCommand {
    pub fn new(pip_id: PipelineId, workgroups: (u32, u32, u32)) -> Self {
        Self {
            pip_id,
            workgroups,
            bind_groups: Vec::new(),
            resolved: None,
        }
    }

    /// Add a set of bind groups to the draw command
    pub fn with_bind_groups(mut self, bind_groups: &[BindGroupId]) -> Self {
        self.bind_groups.extend_from_slice(bind_groups);
        self
    }
}

impl GpuCommand for ComputeCommand {
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), FrameExecError> {
        self.resolved = None; // reset to None in case resolution fails.

        let pipeline = cmd_utils::resolve_compute_pipeline(context, &self.pip_id)?;

        let mut bind_groups = Vec::new();
        for bg_id in &self.bind_groups {
            bind_groups.push(cmd_utils::resolve_bind_group(context, bg_id)?)
        }

        self.resolved = Some(ResolvedComputeCommand {
            pipeline,
            bind_groups
        });

        Ok(())
    }

    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, _context: &GpuContext) {
        if let Some(targets) = self.resolved.take() {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Compute Pass"),
                ..Default::default()
            });

            compute_pass.set_pipeline(&targets.pipeline);

            for (idx, bind_group) in targets.bind_groups.iter().enumerate() {
                compute_pass.set_bind_group(idx as u32, bind_group, &[]);
            }

            let (wx, wy, wz) = self.workgroups;
            compute_pass.dispatch_workgroups(wx, wy, wz);
        }
    }
}