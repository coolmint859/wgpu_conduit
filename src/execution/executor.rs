use std::time::Duration;

use async_store::ResourceError;
use thiserror::Error;

use crate::{ResolveError, ComputeCommand, DrawCommand, PipelineId, CommandTarget, context::GpuContext, execution::GpuCommand};

/// Represents errors that occur when running a `GateExecutor`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Error)]
pub enum GateError {
    /// A resource dependency failed to complete.
    #[error("the command resource with the provided id failed to complete")]
    FailedResource(CommandTarget),
    /// A resource dependency does not exist.
    #[error("the command resource with the provided id could not be found")]
    MissingResource(CommandTarget),
    /// The configured pipeline does not match the expected type for the command
    #[error("the pipeline provided for the command mismatches the expected type")]
    MismatchedPipeline(PipelineId)
}

/// State for a command recording operation run by a `GateExecutor`
pub enum GateRecordState {
    /// An error occurred during command recording.
    GateError(GateError),
    /// A resource required by the command is still pending.
    Pending,
    /// Command recording finished.
    Finished,
}

impl From<Result<(), ResolveError>> for GateRecordState {
    fn from(record_result: Result<(), ResolveError>) -> Self {
        match record_result {
            Err(err) => {
                match err {
                    ResolveError::Resource { target, err } => {
                        match err {
                            ResourceError::Pending => GateRecordState::Pending,
                            ResourceError::Failed => GateRecordState::GateError(GateError::FailedResource(target)),
                            ResourceError::Missing => GateRecordState::GateError(GateError::MissingResource(target))
                        }
                    },
                    ResolveError::MismatchedPipeline(pip_id) => {
                        GateRecordState::GateError(GateError::MismatchedPipeline(pip_id))
                    }
                }
            },
            Ok(()) => GateRecordState::Finished
        }
    }
}

/// Determines how a `GpuExecutor` handles the control flow when an error occurs during command recording.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ErrorPolicy {
    /// Stop recording on the first error encountered.
    StopOnError,
    /// Skip recording a failed command, but otherwise record any remaining commands. 
    ContinueOnError
}

/// Represents the execution phase of gpu operations.
pub trait GpuExecutor {
    type Error; 

    /// Record and run all known gpu commands
    fn run(&mut self, context: &mut GpuContext) -> Result<(), Self::Error>;
}

/// Records and executes gpu commands.
/// 
/// The default `ErrorPolicy` is `StopOnError`.
/// 
/// This is best used for applications/programs that are driven by a main loop, such as games.
pub struct FrameExecutor {
    commands: Vec<Box<dyn GpuCommand>>,
    policy: ErrorPolicy,
}

impl FrameExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            policy: ErrorPolicy::StopOnError,
        }
    }

    /// Add a command to the executor.
    /// 
    /// Commands are executed in the order they are added. This is identical to how render and compute passes are executed in a `wgpu::CommandBuffer` when passed into `Queue::submit()`.
    pub fn with_command(mut self, cmd: impl GpuCommand + 'static) -> Self {
        self.add_command(cmd);
        self
    }

    /// Add a command to the executor.
    /// 
    /// Commands are executed in the order they are added. This is identical to how render and compute passes are executed in a `wgpu::CommandBuffer` when passed into `Queue::submit()`.
    fn add_command(&mut self, cmd: impl GpuCommand + 'static) {
        self.commands.push(Box::new(cmd));
    }

    /// Creates a `FrameExecutor` and runs a single draw command with it.
    pub fn render(draw_cmd: DrawCommand, context: &mut GpuContext) {
        let mut executor = FrameExecutor::new();
        executor.add_command(draw_cmd);
        let _ = executor.run(context);
    }

    /// Creates a `FrameExecutor` and runs a single compute command with it.
    pub fn dispatch(compute_cmd: ComputeCommand, context: &mut GpuContext) {
        let mut executor = FrameExecutor::new();
        executor.add_command(compute_cmd);
        let _ = executor.run(context);
    }
}

impl GpuExecutor for FrameExecutor {
    type Error = ResolveError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), ResolveError> {
        if self.commands.is_empty() { return Ok(()) }

        let mut resolved_cmds = Vec::with_capacity(self.commands.len());
        for mut cmd in std::mem::take(&mut self.commands) {
            match cmd.resolve(context) {
                Err(e) => match self.policy {
                    ErrorPolicy::StopOnError => return Err(e),
                    ErrorPolicy::ContinueOnError => {}
                },
                Ok(_) => resolved_cmds.push(cmd)
            }
        }

        let mut encoder = context.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for mut cmd in std::mem::take(&mut resolved_cmds) {
            cmd.record(&mut encoder, context);
        }
        context.submit_recording(encoder.finish());

        Ok(())
    }
}

/// Records and submits gpu commands.
/// 
/// If a command dependency is still pending, this waits a small amount of time, calls `sync()` on the context, and tries again.
/// 
/// This is best used for applications/programs that aren't driven by a main loop.
pub struct GateExecutor {
    commands: Vec<Box<dyn GpuCommand>>,
    pending_wait: Duration,
}

impl GateExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            pending_wait: Duration::from_millis(30),
        }
    }

    /// Set the  wait time duration between calls to `sync()` on the `GpuContext` after any command reports a resource is still `Pending`.
    pub fn with_pending_wait(mut self, timer: Duration) -> Self {
        self.set_pending_wait(timer);
        self
    }

    /// Set the wait time duration between calls to `sync()` on the `GpuContext` after any command reports a resource is still `Pending`.
    pub fn set_pending_wait(&mut self, timer: Duration) {
        self.pending_wait = timer;
    }

    /// Add a command to the executor. 
    /// 
    /// Commands are executed in the order they are added. This is identical to how `wgpu::CommandBuffer`s are handled when passed into `Queue::submit()`.
    pub fn with_command(mut self, cmd: impl GpuCommand + 'static) -> Self {
        self.add_command(cmd);
        self
    }

    /// Add a command to the executor.
    /// 
    /// Commands are executed in the order they are added. This is identical to how `wgpu::CommandBuffer`s are handled when passed into `Queue::submit()`.
    fn add_command(&mut self, cmd: impl GpuCommand + 'static) {
        self.commands.push(Box::new(cmd));
    }
}

impl GpuExecutor for GateExecutor {
    type Error = GateError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), GateError> {
        if self.commands.is_empty() { return Ok(()) }

        let mut resolved_cmds = Vec::with_capacity(self.commands.len());
        resolved_cmds.resize_with(self.commands.len(), || None);
        
        let mut pending_cmds: Vec<Option<_>> = std::mem::take(&mut self.commands)
            .into_iter()
            .map(Some)
            .collect();

        while resolved_cmds.iter().any(Option::is_none) {
            let mut any_pending = false;
            for (i, cmd_opt) in pending_cmds.iter_mut().enumerate() {
                let Some(mut cmd) = cmd_opt.take() else {
                    continue;
                };

                match cmd.resolve(context).into() {
                    GateRecordState::GateError(e) => return Err(e),
                    GateRecordState::Finished => {
                        resolved_cmds[i] = Some(cmd);
                    },
                    GateRecordState::Pending => {
                        *cmd_opt = Some(cmd);
                        any_pending = true;
                    }
                }
            }

            if any_pending {
                std::thread::sleep(self.pending_wait);
                context.sync();
            }
        }
        
        let mut encoder = context.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for cmd in resolved_cmds {
            if let Some(mut cmd) = cmd {
                cmd.record(&mut encoder, context);
            }
        }
        
        context.submit_recording(encoder.finish());

        Ok(())
    }
}
